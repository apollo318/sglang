"""Least-Stale expert weight cache with Super Expert pinning.

Implements the staleness-based eviction policy described in SpecMD
(arxiv 2602.03921). Staleness is defined as elapsed time since last
access divided by the expert's typical access interval (EMA). This
avoids the access-pattern blindness of LRU and the frequency bias of
LFU, both of which perform poorly on MoE routing distributions.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch


@dataclass
class ExpertCacheEntry:
    """A single resident expert in the cache.

    Attributes:
        expert_id: Expert index within its layer.
        layer_idx: Transformer layer that owns this expert.
        weight: Resident weight tensor on the cache device.
        last_access_time: Monotonic timestamp of the most recent access.
        access_count: Total number of times this entry has been accessed.
        avg_interval: Exponential moving average of inter-access intervals
            (seconds). Initialised to 0.0; updated on every access after
            the first.
        pinned: When True the entry is treated as a super-expert and is
            excluded from eviction consideration.
    """

    expert_id: int
    layer_idx: int
    weight: torch.Tensor
    last_access_time: float = field(default_factory=time.monotonic)
    access_count: int = 0
    avg_interval: float = 0.0
    pinned: bool = False

    # EMA smoothing factor for the inter-access interval estimate.
    _ALPHA: float = field(default=0.3, init=False, repr=False)

    @property
    def staleness(self) -> float:
        """Ratio of elapsed time to expected access interval.

        - Pinned entries return -inf so they are never chosen for eviction.
        - Entries that have never been accessed via get() (access_count == 0)
          return +inf — they have contributed no work and are the best
          eviction candidates.
        - Entries accessed exactly once have no interval estimate yet
          (avg_interval == 0.0). They return elapsed time since last
          access as a plain second-count, which is always finite and
          smaller than +inf, so they are preferred over never-accessed
          entries but can still be displaced by frequently-accessed ones
          with a small elapsed/avg_interval ratio.
        - For all other entries: staleness = elapsed / avg_interval.
          A value > 1 means the expert is overdue; < 1 means it was
          accessed more recently than its typical interval.
        """
        if self.pinned:
            return -math.inf
        elapsed = time.monotonic() - self.last_access_time
        if self.access_count == 0:
            # Never accessed — maximally stale.
            return math.inf
        if self.avg_interval == 0.0:
            # Accessed exactly once — no interval estimate yet.
            # Return raw elapsed seconds as a finite staleness proxy.
            return elapsed
        return elapsed / self.avg_interval

    def record_access(self) -> None:
        """Update access statistics. Called by the cache on every cache hit."""
        now = time.monotonic()
        if self.access_count > 0:
            interval = now - self.last_access_time
            if self.avg_interval == 0.0:
                # First measured interval: seed the EMA directly.
                self.avg_interval = interval
            else:
                self.avg_interval = (
                    self._ALPHA * interval + (1.0 - self._ALPHA) * self.avg_interval
                )
        self.last_access_time = now
        self.access_count += 1


class LeastStaleExpertCache:
    """Fixed-capacity expert weight cache with Least-Stale eviction.

    Keys are (layer_idx, expert_id) pairs. On capacity overflow the
    non-pinned entry with the highest staleness score is evicted.

    Args:
        capacity: Maximum number of entries the cache can hold.
        expert_size_bytes: Size of a single expert's weights in bytes
            (informational; stored for introspection, not enforced here).
        device: PyTorch device string for resident tensors.
    """

    def __init__(self, capacity: int, expert_size_bytes: int, device: str) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = capacity
        self.expert_size_bytes = expert_size_bytes
        self.device = device

        self._store: Dict[Tuple[int, int], ExpertCacheEntry] = {}
        self._hits: int = 0
        self._total: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(
        self, expert_id: int, layer_idx: int
    ) -> Tuple[bool, Optional[torch.Tensor]]:
        """Look up an expert weight.

        Args:
            expert_id: Expert index within the layer.
            layer_idx: Layer that owns the expert.

        Returns:
            (hit, weight): hit is True if the expert is resident; weight
            is the cached tensor on hit, None on miss.
        """
        self._total += 1
        key = (layer_idx, expert_id)
        entry = self._store.get(key)
        if entry is None:
            return False, None
        entry.record_access()
        self._hits += 1
        return True, entry.weight

    def put(self, expert_id: int, layer_idx: int, weight: torch.Tensor) -> None:
        """Insert or replace an expert weight in the cache.

        If the cache is at capacity, the most-stale non-pinned entry is
        evicted first. If weight is already present the entry is updated
        in place (tensor replaced, access stats preserved).

        Args:
            expert_id: Expert index within the layer.
            layer_idx: Layer that owns the expert.
            weight: Weight tensor to store (moved to cache device if needed).
        """
        key = (layer_idx, expert_id)
        if key in self._store:
            # Refresh the weight; keep existing access statistics.
            self._store[key].weight = weight.to(self.device)
            return

        if len(self._store) >= self.capacity:
            self._evict()

        self._store[key] = ExpertCacheEntry(
            expert_id=expert_id,
            layer_idx=layer_idx,
            weight=weight.to(self.device),
        )

    def pin(self, expert_id: int, layer_idx: int, weight: torch.Tensor) -> None:
        """Insert an expert and mark it as pinned (super-expert).

        Pinned entries are never considered for eviction. If the entry is
        already in the cache it is upgraded to pinned status; if the cache
        is full, a non-pinned entry is evicted to make room.

        Args:
            expert_id: Expert index within the layer.
            layer_idx: Layer that owns the expert.
            weight: Weight tensor to store.
        """
        key = (layer_idx, expert_id)
        if key in self._store:
            entry = self._store[key]
            entry.weight = weight.to(self.device)
            entry.pinned = True
            return

        if len(self._store) >= self.capacity:
            self._evict()

        entry = ExpertCacheEntry(
            expert_id=expert_id,
            layer_idx=layer_idx,
            weight=weight.to(self.device),
            pinned=True,
        )
        self._store[key] = entry

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def hit_rate(self) -> float:
        """Fraction of get() calls that were cache hits. Returns 0.0 if no
        queries have been issued yet."""
        if self._total == 0:
            return 0.0
        return self._hits / self._total

    @property
    def size(self) -> int:
        """Current number of entries in the cache."""
        return len(self._store)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _evict(self) -> None:
        """Remove the non-pinned entry with the highest staleness.

        Raises RuntimeError if all entries are pinned and there is no
        eviction candidate (this would indicate the caller over-pinned
        relative to the declared capacity).
        """
        best_key: Optional[Tuple[int, int]] = None
        best_staleness = -math.inf

        for key, entry in self._store.items():
            s = entry.staleness
            if s > best_staleness:
                best_staleness = s
                best_key = key

        if best_key is None or best_staleness == -math.inf:
            raise RuntimeError(
                "Cannot evict: all cached experts are pinned. "
                "Increase capacity or reduce the number of pinned experts."
            )

        del self._store[best_key]

    def __repr__(self) -> str:
        return (
            f"LeastStaleExpertCache("
            f"capacity={self.capacity}, "
            f"size={self.size}, "
            f"hit_rate={self.hit_rate:.3f}, "
            f"device={self.device!r})"
        )
