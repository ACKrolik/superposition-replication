#!/bin/bash
# ============================================================
# Setup script for "Adversarial Examples Are Superposition"
# replication on M1 MacBook Air
# ============================================================
# Run: chmod +x setup.sh && ./setup.sh

set -e

echo "=========================================="
echo "  Setting up replication environment"
echo "=========================================="

# ---- 1. Check for conda (miniforge preferred on M1) --------
if ! command -v conda &> /dev/null; then
    echo ""
    echo "❌ conda not found. Installing miniforge (ARM-native)..."
    echo "   Run this first, then re-run setup.sh:"
    echo ""
    echo "   brew install miniforge"
    echo "   conda init zsh"
    echo "   # restart your terminal, then re-run this script"
    echo ""
    exit 1
fi

echo "✅ conda found: $(conda --version)"

# ---- 2. Create clean environment ---------------------------
ENV_NAME="superposition"

if conda env list | grep -q "$ENV_NAME"; then
    echo "⚠️  Environment '$ENV_NAME' already exists."
    echo "   To recreate: conda env remove -n $ENV_NAME"
    echo "   Then re-run this script."
    echo ""
    echo "   Or just activate it: conda activate $ENV_NAME"
    exit 0
fi

echo ""
echo "Creating conda environment: $ENV_NAME (Python 3.11)..."
conda create -n $ENV_NAME python=3.11 -y

echo ""
echo "Activating environment..."
eval "$(conda shell.bash hook)"
conda activate $ENV_NAME

# ---- 3. Install PyTorch (M1 MPS-accelerated) ---------------
echo ""
echo "Installing PyTorch (with MPS backend for M1)..."
pip install torch torchvision torchaudio

# ---- 4. Install experiment dependencies --------------------
echo ""
echo "Installing experiment dependencies..."
pip install \
    matplotlib \
    numpy \
    scipy \
    tqdm \
    jupyter \
    ipykernel \
    einops \
    torchattacks

# ---- 5. Install overcomplete (vision SAE library) ----------
echo ""
echo "Installing overcomplete (vision SAEs)..."
pip install overcomplete

# ---- 6. Clone Anthropic's toy models repo ------------------
echo ""
REPO_DIR="toy-models-of-superposition"
if [ ! -d "$REPO_DIR" ]; then
    echo "Cloning Anthropic's toy models repo..."
    git clone https://github.com/anthropics/toy-models-of-superposition.git
else
    echo "Toy models repo already cloned."
fi

# ---- 7. Register Jupyter kernel ----------------------------
echo ""
echo "Registering Jupyter kernel..."
python -m ipykernel install --user --name $ENV_NAME --display-name "Python (superposition)"

# ---- 8. Create project structure ---------------------------
echo ""
echo "Creating project directories..."
mkdir -p results/toy_models
mkdir -p results/vision
mkdir -p cached_activations
mkdir -p figures

# ---- 9. Verify everything works ----------------------------
echo ""
echo "Verifying installation..."
python -c "
import torch
print(f'  PyTorch:  {torch.__version__}')
print(f'  MPS available: {torch.backends.mps.is_available()}')
print(f'  Device: {\"mps\" if torch.backends.mps.is_available() else \"cpu\"}')
import torchvision
print(f'  torchvision: {torchvision.__version__}')
import torchattacks
print(f'  torchattacks: {torchattacks.__version__}')
import matplotlib
print(f'  matplotlib: {matplotlib.__version__}')
# Quick MPS smoke test
if torch.backends.mps.is_available():
    x = torch.randn(3, 3, device='mps')
    y = x @ x.T
    print(f'  MPS smoke test: ✅')
print()
print('All good! 🎉')
"

echo ""
echo "=========================================="
echo "  ✅ Setup complete!"
echo "=========================================="
echo ""
echo "  To get started:"
echo "    conda activate $ENV_NAME"
echo "    python 01_toy_models.py"
echo ""
echo "  Project structure:"
echo "    01_toy_models.py      — Toy model experiments (start here)"
echo "    02_vision_sae.py      — ResNet18 + SAE experiments"
echo "    results/              — Saved plots and data"
echo "    cached_activations/   — Cached ResNet18 activations"
echo ""
