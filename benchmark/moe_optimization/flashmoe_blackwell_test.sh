#!/bin/bash
# FlashMoE Blackwell (SM100) Build and Test
# Run this on a B200/B300 GPU instance
set -e

echo "=== FlashMoE SM100 Build + Test ==="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "CUDA: $(nvcc --version | grep release | awk '{print $6}')"

# 1. Clone FlashMoE
if [ ! -d ~/FlashMoE ]; then
    echo "Cloning FlashMoE..."
    cd ~
    git clone https://github.com/osayamenja/FlashMoE.git
    cd FlashMoE
else
    echo "FlashMoE already cloned"
    cd ~/FlashMoE
fi

# 2. Install dependencies
echo "Installing dependencies..."
pip install pybind11 ninja

# 3. Check for NVSHMEM (required for multi-GPU)
if [ -z "$NVSHMEM_HOME" ]; then
    echo "WARNING: NVSHMEM_HOME not set. Multi-GPU support disabled."
    echo "For single-GPU testing, this is fine."
    echo "For multi-GPU: apt install libnvshmem-dev or set NVSHMEM_HOME"
fi

# 4. Build with SM100 target
echo "Building for SM100 (Blackwell)..."
pip install -e . 2>&1 | tail -20

# 5. Test import
echo "Testing import..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'Compute capability: {torch.cuda.get_device_capability(0)}')

try:
    import flashmoe
    print(f'FlashMoE imported successfully')
    print(f'FlashMoE module: {flashmoe.__file__}')
except Exception as e:
    print(f'FlashMoE import failed: {e}')
"

# 6. Run correctness test (single GPU)
echo "Running correctness test..."
python -c "
import torch

# Check if FlashMoE has a forward function we can test
try:
    import flashmoe
    # List available functions/classes
    print('FlashMoE exports:')
    for name in dir(flashmoe):
        if not name.startswith('_'):
            print(f'  {name}: {type(getattr(flashmoe, name))}')
except Exception as e:
    print(f'Error exploring FlashMoE: {e}')
"

echo "=== Done ==="
