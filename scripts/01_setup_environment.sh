#!/bin/bash
# =============================================================================
# 01_setup_environment.sh
# Sets up the complete conda environment for wake word training on Jetson Orin
# JetPack 6.2 / Ubuntu 22.04 aarch64
# =============================================================================

set -e

CONDA_ENV="wakeword"
PYTHON_VERSION="3.10"
TORCH_URL="https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl"

echo "============================================"
echo " Wake Word Training Environment Setup"
echo " Jetson Orin NX / JetPack 6.2"
echo "============================================"

# -----------------------------------------------------------------------
# Step 1: System dependencies
# -----------------------------------------------------------------------
echo "[1/8] Installing system dependencies..."
sudo apt update -qq
sudo apt install -y \
    cmake build-essential ninja-build \
    ffmpeg libavformat-dev libavcodec-dev \
    libavutil-dev libavdevice-dev libavfilter-dev \
    libopenblas-dev pkg-config sox git curl \
    tmux

# -----------------------------------------------------------------------
# Step 2: Add swap space (prevents OOM during training)
# -----------------------------------------------------------------------
echo "[2/8] Setting up swap space..."
if [ ! -f /swapfile ]; then
    sudo fallocate -l 8G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo swapon /swapfile
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
    echo "Swap created: 8GB"
else
    echo "Swap already exists, skipping."
fi

# -----------------------------------------------------------------------
# Step 3: Install Miniforge3 (conda for ARM64)
# -----------------------------------------------------------------------
echo "[3/8] Installing Miniforge3..."
if [ ! -d "$HOME/miniforge3" ]; then
    wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh -O /tmp/miniforge.sh
    bash /tmp/miniforge.sh -b
    "$HOME/miniforge3/bin/conda" init bash
    source "$HOME/.bashrc"
    echo "Miniforge3 installed."
else
    echo "Miniforge3 already installed, skipping."
fi

CONDA_PIP="$HOME/miniforge3/envs/$CONDA_ENV/bin/pip"
CONDA_PYTHON="$HOME/miniforge3/envs/$CONDA_ENV/bin/python3"

# -----------------------------------------------------------------------
# Step 4: Create conda environment
# -----------------------------------------------------------------------
echo "[4/8] Creating conda environment '$CONDA_ENV'..."
if ! "$HOME/miniforge3/bin/conda" env list | grep -q "^$CONDA_ENV "; then
    "$HOME/miniforge3/bin/conda" create -n "$CONDA_ENV" python="$PYTHON_VERSION" -y
    echo "Environment created."
else
    echo "Environment already exists, skipping."
fi

# -----------------------------------------------------------------------
# Step 5: Install Jetson-specific PyTorch
# -----------------------------------------------------------------------
echo "[5/8] Installing Jetson PyTorch (this takes a few minutes)..."
if ! $CONDA_PYTHON -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    $CONDA_PIP install --no-cache "$TORCH_URL"
    echo "PyTorch installed."
else
    echo "PyTorch with CUDA already installed, skipping."
fi

# Verify CUDA
echo "Verifying CUDA..."
$CONDA_PYTHON -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if not torch.cuda.is_available():
    print('  WARNING: CUDA not available!')
    exit(1)
"

# -----------------------------------------------------------------------
# Step 6: Install cuSPARSELt (required for PyTorch 2.5 on JetPack 6)
# -----------------------------------------------------------------------
echo "[6/8] Installing cuSPARSELt..."
if [ ! -f /usr/local/cuda/lib64/libcusparseLt.so.0 ]; then
    CUSPARSELT_URL="https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-aarch64"
    CUSPARSELT_VERSION="0.7.1.0"
    CUSPARSELT_NAME="libcusparse_lt-linux-aarch64-${CUSPARSELT_VERSION}-archive"
    mkdir -p /tmp/cusparselt && cd /tmp/cusparselt
    curl --retry 3 -OLs "${CUSPARSELT_URL}/${CUSPARSELT_NAME}.tar.xz"
    tar xf "${CUSPARSELT_NAME}.tar.xz"
    sudo cp -a "${CUSPARSELT_NAME}/include/"* /usr/local/cuda/include/
    sudo cp -a "${CUSPARSELT_NAME}/lib/"* /usr/local/cuda/lib64/
    sudo ldconfig
    cd ~ && rm -rf /tmp/cusparselt
    echo "cuSPARSELt installed."
else
    echo "cuSPARSELt already installed, skipping."
fi

# -----------------------------------------------------------------------
# Step 7: Install Python packages
# -----------------------------------------------------------------------
echo "[7/8] Installing Python packages..."
$CONDA_PIP install \
    "setuptools<67" \
    "numpy<2" \
    pronouncing \
    librosa \
    audiomentations \
    torch_audiomentations \
    torchmetrics \
    torchinfo \
    speechbrain \
    tqdm \
    pyyaml \
    scipy \
    scikit-learn \
    espeak_phonemizer \
    piper-tts \
    openwakeword==0.6.0 \
    onnx

# -----------------------------------------------------------------------
# Step 8: Download openWakeWord model files
# -----------------------------------------------------------------------
echo "[8/8] Downloading openWakeWord model files..."
MODELS_DIR=$($CONDA_PYTHON -c "import openwakeword, os; print(os.path.join(os.path.dirname(openwakeword.__file__), 'resources/models'))")
mkdir -p "$MODELS_DIR"

for MODEL in melspectrogram.onnx embedding_model.onnx melspectrogram.tflite embedding_model.tflite; do
    if [ ! -f "$MODELS_DIR/$MODEL" ]; then
        echo "  Downloading $MODEL..."
        curl -L -o "$MODELS_DIR/$MODEL" \
            "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/$MODEL"
    else
        echo "  $MODEL already exists, skipping."
    fi
done

# -----------------------------------------------------------------------
# Patch train.py to use num_workers=0 (prevents OOM on Jetson)
# -----------------------------------------------------------------------
echo "Patching openWakeWord train.py for memory optimization..."
TRAIN_PY=$($CONDA_PYTHON -c "import openwakeword, os; print(os.path.join(os.path.dirname(openwakeword.__file__), 'train.py'))")
sed -i 's/num_workers=n_cpus/num_workers=0/' "$TRAIN_PY"
sed -i 's/prefetch_factor=16/prefetch_factor=2/' "$TRAIN_PY" 2>/dev/null || true
echo "Patched."

echo ""
echo "============================================"
echo " Setup Complete!"
echo "============================================"
echo ""
echo "Next step: bash scripts/02_record_samples.sh"
echo "  or if recording on Mac: see docs/mac_recording.md"
