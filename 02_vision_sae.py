"""
02_vision_sae.py — SAE experiments on robust vs standard models
(Section 4 of the paper, adapted for CIFAR-10 on a laptop)

Uses RobustBench pretrained models instead of ImageNet — validated shortcut,
the paper itself confirms findings hold on CIFAR.

Run: python 02_vision_sae.py

Estimated time: ~30–60 min on M1 MacBook Air
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

# ---- Config ------------------------------------------------
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print(f"Using device: {DEVICE}")

RESULTS_DIR = Path("results/vision")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("cached_activations")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
torch.manual_seed(SEED)


# ============================================================
# 1. LOAD MODELS (RobustBench — one line each)
# ============================================================
def load_models() -> dict:
    """
    Load standard and adversarially robust CIFAR-10 models from RobustBench.
    These are WideResNet-28-10 models at different robustness levels.
    """
    try:
        from robustbench.utils import load_model
    except ImportError:
        print("Installing robustbench...")
        import subprocess
        subprocess.check_call(["pip", "install", "robustbench"])
        from robustbench.utils import load_model

    models = {}

    # Standard (non-robust) model
    print("Loading standard model...")
    models["standard"] = load_model(
        model_name="Standard",
        dataset="cifar10",
        threat_model="Linf",
    ).eval().to(DEVICE)

    # Adversarially trained models at increasing robustness
    robust_models = [
        ("Carmon2019Unlabeled", "Linf"),   # moderate robustness
        ("Wang2023Better_WRN-28-10", "Linf"),  # strong robustness
    ]

    for name, threat in robust_models:
        print(f"Loading {name}...")
        try:
            models[name] = load_model(
                model_name=name,
                dataset="cifar10",
                threat_model=threat,
            ).eval().to(DEVICE)
        except Exception as e:
            print(f"  ⚠️  Couldn't load {name}: {e}")
            print(f"  Skipping — will work with available models.")

    print(f"\nLoaded {len(models)} models: {list(models.keys())}")
    return models


# ============================================================
# 2. EXTRACT ACTIVATIONS
# ============================================================
def get_cifar10_loader(batch_size: int = 256):
    """Load CIFAR-10 test set (we don't need training data for this)."""
    import torchvision
    import torchvision.transforms as transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform,
    )
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
    )


def extract_activations(
    model: nn.Module,
    loader,
    layer_name: str = "layer3",  # penultimate block
    max_batches: int = None,
) -> torch.Tensor:
    """
    Extract activations from a specific layer using forward hooks.
    Returns: (N, D) tensor of globally-average-pooled activations.
    """
    activations = []

    def hook_fn(module, input, output):
        # Global average pool spatial dims → (batch, channels)
        if output.dim() == 4:
            pooled = output.mean(dim=[2, 3])
        else:
            pooled = output
        activations.append(pooled.detach().cpu())

    # Find the layer
    target_layer = None
    for name, module in model.named_modules():
        if layer_name in name:
            target_layer = module
            break

    if target_layer is None:
        # Fallback: try to get second-to-last layer
        layers = list(model.named_modules())
        # For WideResNet, try 'block3' or similar
        for name, module in layers:
            if "block3" in name or "layer3" in name or "group3" in name:
                target_layer = module
                break

    if target_layer is None:
        print("⚠️  Couldn't find target layer, using second-to-last module")
        children = list(model.children())
        target_layer = children[-3] if len(children) >= 3 else children[-2]

    handle = target_layer.register_forward_hook(hook_fn)

    with torch.no_grad():
        for i, (images, _) in enumerate(tqdm(loader, desc=f"Extracting activations")):
            if max_batches and i >= max_batches:
                break
            images = images.to(DEVICE)
            _ = model(images)

    handle.remove()

    all_acts = torch.cat(activations, dim=0)
    print(f"  Extracted activations shape: {all_acts.shape}")
    return all_acts


# ============================================================
# 3. SIMPLE TopK SAE (self-contained, no external dependency)
# ============================================================
class TopKSAE(nn.Module):
    """
    TopK Sparse Autoencoder (Gao et al., 2024).
    Keeps only top-k activations in the latent space.
    """
    def __init__(self, d_input: int, d_hidden: int, k: int):
        super().__init__()
        self.k = k
        self.encoder = nn.Linear(d_input, d_hidden, bias=True)
        self.decoder = nn.Linear(d_hidden, d_input, bias=True)

        # Initialize decoder columns to unit norm
        with torch.no_grad():
            self.decoder.weight.data = nn.functional.normalize(
                self.decoder.weight.data, dim=0
            )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        # Keep only top-k activations
        topk_vals, topk_idx = torch.topk(z, self.k, dim=-1)
        z_sparse = torch.zeros_like(z)
        z_sparse.scatter_(-1, topk_idx, torch.relu(topk_vals))
        return z_sparse

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        x_recon = self.decoder(z)
        return x_recon, z

    def get_l0(self, x: torch.Tensor) -> float:
        """Average number of active (nonzero) latents."""
        z = self.encode(x)
        return (z > 0).float().sum(dim=-1).mean().item()


def train_sae(
    activations: torch.Tensor,
    d_hidden: int,
    k: int,
    n_epochs: int = 3,
    batch_size: int = 2048,
    lr: float = 5e-4,
    device: str = "cpu",
) -> TopKSAE:
    """Train a TopK SAE on cached activations."""
    d_input = activations.shape[1]

    # Standardize activations (paper does this)
    mean = activations.mean(dim=0)
    std = activations.std(dim=0).clamp(min=1e-6)
    acts_normed = (activations - mean) / std

    sae = TopKSAE(d_input, d_hidden, k).to(device)
    optimizer = optim.Adam(sae.parameters(), lr=lr)

    dataset = torch.utils.data.TensorDataset(acts_normed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
    )

    losses = []
    for epoch in range(n_epochs):
        epoch_loss = 0
        n_batches = 0
        for (batch,) in loader:
            batch = batch.to(device)
            x_recon, z = sae(batch)
            loss = ((x_recon - batch) ** 2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Normalize decoder columns after each step
            with torch.no_grad():
                sae.decoder.weight.data = nn.functional.normalize(
                    sae.decoder.weight.data, dim=0
                )

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)
        print(f"  Epoch {epoch+1}/{n_epochs}: MSE = {avg_loss:.4f}")

    sae.stats = {"mean": mean, "std": std, "losses": losses}
    return sae


# ============================================================
# 4. EXPERIMENTS
# ============================================================
def experiment_sae_reconstruction(models: dict, loader):
    """
    Paper's Figure 5: robust models achieve better SAE reconstruction
    at the same sparsity level (k).
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: SAE reconstruction loss vs robustness")
    print("=" * 60)

    k_values = [4, 8, 16, 32]
    expansion = 4  # 4x expansion factor (paper uses 8x but 4x is faster)

    results = defaultdict(dict)

    for model_name, model in models.items():
        print(f"\n--- {model_name} ---")

        # Extract activations
        cache_path = CACHE_DIR / f"acts_{model_name.replace('/', '_')}.pt"
        if cache_path.exists():
            print(f"  Loading cached activations from {cache_path}")
            activations = torch.load(cache_path, weights_only=True)
        else:
            activations = extract_activations(model, loader, max_batches=100)
            torch.save(activations, cache_path)
            print(f"  Cached activations to {cache_path}")

        d_input = activations.shape[1]
        d_hidden = d_input * expansion

        for k in k_values:
            print(f"\n  Training SAE with k={k}, expansion={expansion}x...")
            sae = train_sae(
                activations, d_hidden, k,
                n_epochs=3, device=DEVICE,
            )
            results[model_name][k] = sae.stats["losses"][-1]

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name, k_losses in results.items():
        ks = sorted(k_losses.keys())
        losses = [k_losses[k] for k in ks]
        marker = "o" if "Standard" in model_name or "standard" in model_name else "s"
        ax.plot(ks, losses, f"{marker}-", label=model_name, markersize=8)

    ax.set_xlabel("k (TopK sparsity)")
    ax.set_ylabel("SAE Reconstruction MSE")
    ax.set_title("SAE Reconstruction: Robust vs Standard Models\n(Paper predicts: robust models → lower MSE)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = RESULTS_DIR / "sae_reconstruction_vs_robustness.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\n✅ Saved: {path}")
    plt.show()

    return results


def experiment_adversarial_l0(models: dict, loader):
    """
    Paper's Figure 6: adversarial examples activate more SAE features
    than clean inputs (higher L0).
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: L0 comparison (clean vs adversarial)")
    print("=" * 60)

    import torchattacks

    k = 16
    expansion = 4

    for model_name, model in models.items():
        print(f"\n--- {model_name} ---")

        # Load cached activations
        cache_path = CACHE_DIR / f"acts_{model_name.replace('/', '_')}.pt"
        if cache_path.exists():
            activations = torch.load(cache_path, weights_only=True)
        else:
            activations = extract_activations(model, loader, max_batches=100)
            torch.save(activations, cache_path)

        d_input = activations.shape[1]
        d_hidden = d_input * expansion

        # Train SAE
        print(f"  Training SAE (k={k})...")
        sae = train_sae(activations, d_hidden, k, n_epochs=3, device=DEVICE)

        # Now get L0 for clean vs adversarial inputs
        # We need to run the model on actual images for this
        mean, std = sae.stats["mean"].to(DEVICE), sae.stats["std"].to(DEVICE)

        clean_l0s = []
        adv_l0s = []

        # FGSM attack
        atk = torchattacks.FGSM(model, eps=8/255)

        act_store = []
        def hook_fn(module, input, output):
            if output.dim() == 4:
                act_store.append(output.mean(dim=[2, 3]).detach())
            else:
                act_store.append(output.detach())

        # Find hook point (same layer as activation extraction)
        target_layer = None
        for name, module in model.named_modules():
            if "layer3" in name or "block3" in name or "group3" in name:
                target_layer = module
                break
        if target_layer is None:
            children = list(model.children())
            target_layer = children[-3] if len(children) >= 3 else children[-2]

        handle = target_layer.register_forward_hook(hook_fn)

        n_eval_batches = 20
        for i, (images, labels) in enumerate(loader):
            if i >= n_eval_batches:
                break

            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # Clean forward pass
            act_store.clear()
            with torch.no_grad():
                _ = model(images)
            if act_store:
                clean_acts = (act_store[0] - mean) / std
                clean_l0 = sae.get_l0(clean_acts)
                clean_l0s.append(clean_l0)

            # Adversarial forward pass
            model.train()  # needed for torchattacks gradient
            adv_images = atk(images, labels)
            model.eval()

            act_store.clear()
            with torch.no_grad():
                _ = model(adv_images)
            if act_store:
                adv_acts = (act_store[0] - mean) / std
                adv_l0 = sae.get_l0(adv_acts)
                adv_l0s.append(adv_l0)

        handle.remove()

        if clean_l0s and adv_l0s:
            avg_clean = np.mean(clean_l0s)
            avg_adv = np.mean(adv_l0s)
            ratio = avg_adv / max(avg_clean, 1e-8)
            print(f"  Clean L0: {avg_clean:.1f}")
            print(f"  Adversarial L0: {avg_adv:.1f}")
            print(f"  Ratio (adv/clean): {ratio:.2f}x")
            print(f"  → {'CONFIRMS' if ratio > 1.05 else 'DOES NOT CONFIRM'} paper prediction (ratio > 1)")


# ============================================================
# 5. RUN
# ============================================================
if __name__ == "__main__":
    print(f"\n{'='*60}")
    print("  Vision SAE Experiments (CIFAR-10)")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}\n")

    models = load_models()
    loader = get_cifar10_loader(batch_size=128)

    # Experiment 1: SAE reconstruction loss
    recon_results = experiment_sae_reconstruction(models, loader)

    # Experiment 2: L0 comparison
    experiment_adversarial_l0(models, loader)

    print("\n" + "=" * 60)
    print("  ✅ All vision experiments complete!")
    print("  Check results/vision/ for plots.")
    print("=" * 60)
