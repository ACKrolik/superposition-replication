"""
01_toy_models.py — Replicating the toy model experiments from
"Adversarial Examples Are Not Bugs, They Are Superposition" (Gorton & Lewis, 2025)

This replicates Sections 3.2 and 3.3:
  - Sparsity → superposition → adversarial vulnerability
  - Adversarial training → reduced superposition

Run: python 01_toy_models.py

Estimated time: ~5–10 min on M1 MacBook Air (MPS or CPU both fine)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

# ---- Config ------------------------------------------------
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print(f"Using device: {DEVICE}")

N_FEATURES = 100       # number of ground-truth features
N_HIDDEN = 20          # bottleneck dimension (forces superposition)
N_SPARSITY_LEVELS = 30 # sweep resolution
TRAIN_STEPS = 50_000   # paper uses 150k for adv training; 50k is fine for clean
ADV_TRAIN_STEPS = 100_000
BATCH_SIZE = 1024
LR = 1e-3
ADV_EPSILON_FRAC = 0.1 # epsilon = 10% of avg input norm
ADV_ALPHA = 0.5        # mix ratio for adversarial training
EVAL_SAMPLES = 10_000
SEED = 42

RESULTS_DIR = Path("results/toy_models")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)


# ============================================================
# 1. TOY MODEL DEFINITION
# ============================================================
class ToyModel(nn.Module):
    """
    Elhage et al. (2022) toy model of superposition.
    Projects n features into m < n hidden dims, then reconstructs.
    x -> W @ x -> ReLU(W^T @ h + b) -> x'
    """
    def __init__(self, n_features: int, n_hidden: int):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_hidden, n_features) * 0.01)
        self.b = nn.Parameter(torch.zeros(n_features))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W.T  # (batch, n_hidden)

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return torch.relu(h @ self.W + self.b)  # (batch, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


# ============================================================
# 2. DATA GENERATION
# ============================================================
def generate_sparse_data(
    batch_size: int,
    n_features: int,
    feature_density: float,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Generate sparse feature vectors.
    Each feature is active (uniform [0,1]) with probability `feature_density`,
    otherwise 0.
    """
    mask = (torch.rand(batch_size, n_features, device=device) < feature_density).float()
    values = torch.rand(batch_size, n_features, device=device)
    return mask * values


# ============================================================
# 3. MEASURING SUPERPOSITION
# ============================================================
def features_per_dimension(model: ToyModel) -> float:
    """
    ||W||_F^2 / n_hidden — how many features the model tries to
    represent per available dimension. >1 means superposition.
    (Paper Eq. 1)
    """
    W = model.W.detach()
    return (W.norm() ** 2 / W.shape[0]).item()


def interference_matrix(model: ToyModel) -> torch.Tensor:
    """W^T @ W — the gram matrix. Off-diagonal = feature interference."""
    W = model.W.detach()
    return W.T @ W


# ============================================================
# 4. ADVERSARIAL ATTACKS
# ============================================================
def gradient_l2_attack(
    model: ToyModel,
    x: torch.Tensor,
    epsilon: float,
    noise_scale: float = 1e-4,
) -> torch.Tensor:
    """
    One-step gradient L2 attack on reconstruction loss.
    Adds small noise first to avoid ReLU gradient masking (per paper §3.1.3).
    """
    x_noisy = x + torch.randn_like(x) * noise_scale
    x_noisy.requires_grad_(True)

    x_recon = model(x_noisy)
    loss = ((x_recon - x_noisy) ** 2).sum()
    loss.backward()

    grad = x_noisy.grad.detach()
    grad_norm = grad.norm(dim=1, keepdim=True).clamp(min=1e-8)
    delta = epsilon * grad / grad_norm

    return (x + delta).detach()


def measure_adversarial_vulnerability(
    model: ToyModel,
    feature_density: float,
    n_samples: int = EVAL_SAMPLES,
    device: str = "cpu",
) -> float:
    """
    Compute ratio: MSE(adversarial) / MSE(clean).
    Higher = more vulnerable.
    """
    model.eval()
    x = generate_sparse_data(n_samples, N_FEATURES, feature_density, device)

    # Clean loss
    with torch.no_grad():
        x_recon = model(x)
        clean_mse = ((x_recon - x) ** 2).mean().item()

    # Adversarial loss
    avg_norm = x.norm(dim=1).mean().item()
    eps = ADV_EPSILON_FRAC * avg_norm
    x_adv = gradient_l2_attack(model, x, eps)

    with torch.no_grad():
        x_adv_recon = model(x_adv)
        adv_mse = ((x_adv_recon - x_adv) ** 2).mean().item()

    if clean_mse < 1e-10:
        return 1.0
    return adv_mse / clean_mse


# ============================================================
# 5. TRAINING
# ============================================================
def train_model(
    feature_density: float,
    adversarial: bool = False,
    steps: int = TRAIN_STEPS,
    device: str = "cpu",
) -> ToyModel:
    """Train a toy model at a given sparsity level."""
    model = ToyModel(N_FEATURES, N_HIDDEN).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    n_steps = ADV_TRAIN_STEPS if adversarial else steps

    for step in range(n_steps):
        x = generate_sparse_data(BATCH_SIZE, N_FEATURES, feature_density, device)

        # Clean loss
        x_recon = model(x)
        clean_loss = ((x_recon - x) ** 2).mean()

        if adversarial:
            # Adversarial training: 50/50 mix (Eq. 3 in paper)
            avg_norm = x.norm(dim=1).mean().item()
            eps = ADV_EPSILON_FRAC * avg_norm
            x_adv = gradient_l2_attack(model, x, eps)
            x_adv_recon = model(x_adv)
            adv_loss = ((x_adv_recon - x_adv) ** 2).mean()
            loss = ADV_ALPHA * clean_loss + (1 - ADV_ALPHA) * adv_loss
        else:
            loss = clean_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model


# ============================================================
# 6. MAIN EXPERIMENT: SPARSITY SWEEP
# ============================================================
def run_sparsity_sweep():
    """
    Replicate Figure 2 from the paper.
    Sweep feature density from 1.0 to ~0.1, train clean and robust models,
    measure superposition and adversarial vulnerability.
    """
    # Logarithmic sweep of feature density (paper: 1.0 to 0.1)
    densities = np.logspace(0, -1, N_SPARSITY_LEVELS)

    results = {
        "density": [],
        "clean_fpd": [],          # features per dimension (clean)
        "clean_vuln": [],         # adversarial vulnerability (clean)
        "robust_fpd": [],         # features per dimension (robust)
        "robust_vuln": [],        # adversarial vulnerability (robust)
    }

    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Sparsity sweep (clean models)")
    print("=" * 60)

    clean_models = []
    for i, density in enumerate(tqdm(densities, desc="Training clean models")):
        model = train_model(density, adversarial=False, device=DEVICE)
        fpd = features_per_dimension(model)
        vuln = measure_adversarial_vulnerability(model, density, device=DEVICE)
        results["density"].append(density)
        results["clean_fpd"].append(fpd)
        results["clean_vuln"].append(vuln)
        clean_models.append(model)

    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Adversarial training (this takes longer)")
    print("=" * 60)

    for i, density in enumerate(tqdm(densities, desc="Training robust models")):
        model = train_model(density, adversarial=True, device=DEVICE)
        fpd = features_per_dimension(model)
        vuln = measure_adversarial_vulnerability(model, density, device=DEVICE)
        results["robust_fpd"].append(fpd)
        results["robust_vuln"].append(vuln)

    return results, clean_models


# ============================================================
# 7. PLOTTING
# ============================================================
def plot_results(results: dict):
    """Replicate the key plots from the paper."""

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        "Replication: Adversarial Examples Are Not Bugs, They Are Superposition",
        fontsize=13, fontweight="bold",
    )

    densities = np.array(results["density"])
    inv_density = 1.0 / densities  # x-axis: 1/(1-S) ≈ 1/density for display

    # ---- Panel A: Sparsity → Superposition (Fig 2A) --------
    ax = axes[0, 0]
    ax.plot(inv_density, results["clean_fpd"], "o-", color="tab:blue",
            label="Clean", markersize=4, linewidth=1.5)
    ax.plot(inv_density, results["robust_fpd"], "o-", color="tab:orange",
            label="Adversarial training", markersize=4, linewidth=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("1 / feature density (→ sparser)")
    ax.set_ylabel("Features per dimension")
    ax.set_title("A: Superposition vs. sparsity")
    ax.legend()
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="No superposition")
    ax.grid(True, alpha=0.3)

    # ---- Panel B: Superposition → Vulnerability (Fig 2B left)
    ax = axes[0, 1]
    ax.plot(results["clean_fpd"], results["clean_vuln"], "o", color="tab:blue",
            label="Clean", markersize=5, alpha=0.7)
    ax.plot(results["robust_fpd"], results["robust_vuln"], "o", color="tab:orange",
            label="Adversarial training", markersize=5, alpha=0.7)
    ax.set_xlabel("Features per dimension")
    ax.set_ylabel("Adversarial vulnerability (ratio)")
    ax.set_title("B: Vulnerability vs. superposition")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ---- Panel C: Sparsity → Vulnerability (Fig 2B right) ---
    ax = axes[1, 0]
    ax.plot(inv_density, results["clean_vuln"], "o-", color="tab:blue",
            label="Clean", markersize=4, linewidth=1.5)
    ax.plot(inv_density, results["robust_vuln"], "o-", color="tab:orange",
            label="Adversarial training", markersize=4, linewidth=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("1 / feature density (→ sparser)")
    ax.set_ylabel("Adversarial vulnerability (ratio)")
    ax.set_title("C: Vulnerability vs. sparsity")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ---- Panel D: Interference heatmap comparison -----------
    ax = axes[1, 1]
    ax.text(0.5, 0.5,
        "See interference heatmaps\nin separate figure\n(plot_interference_heatmaps)",
        ha="center", va="center", fontsize=11, color="gray",
        transform=ax.transAxes)
    ax.set_title("D: Interference analysis")
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    path = RESULTS_DIR / "figure2_replication.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\n✅ Saved: {path}")
    plt.show()


def plot_interference_heatmaps(clean_models: list, densities: np.ndarray):
    """
    Replicate Figure 3B: compare W^T @ W interference between
    a sparse (high superposition) and dense (low superposition) model.
    """
    # Pick a high-superposition and low-superposition model
    idx_sparse = len(densities) - 1   # most sparse
    idx_dense = 0                      # most dense

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Feature Interference (W^T W) — Clean Models", fontsize=13)

    for ax, idx, label in [
        (axes[0], idx_dense, f"Dense (density={densities[idx_dense]:.2f})"),
        (axes[1], idx_sparse, f"Sparse (density={densities[idx_sparse]:.2f})"),
    ]:
        G = interference_matrix(clean_models[idx]).cpu().numpy()
        # Zero diagonal to see off-diagonal interference
        np.fill_diagonal(G, 0)
        im = ax.imshow(G, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        ax.set_title(label)
        ax.set_xlabel("Feature j")
        ax.set_ylabel("Feature i")
        plt.colorbar(im, ax=ax, shrink=0.8)

        # Report mean off-diagonal interference
        mask = ~np.eye(G.shape[0], dtype=bool)
        mean_interf = np.abs(G[mask]).mean()
        ax.text(0.02, 0.98, f"Mean |interference|: {mean_interf:.4f}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    plt.tight_layout()
    path = RESULTS_DIR / "interference_heatmaps.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"✅ Saved: {path}")
    plt.show()


# ============================================================
# 8. EXTENSION: Correlated features (your original contribution)
# ============================================================
def generate_correlated_sparse_data(
    batch_size: int,
    n_features: int,
    feature_density: float,
    n_blocks: int = 10,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Generate sparse features with BLOCK correlations.
    Features within the same block co-activate — more realistic than
    independent sparsity, and a key stress test of the paper's claims.
    """
    features_per_block = n_features // n_blocks
    x = torch.zeros(batch_size, n_features, device=device)

    for b in range(n_blocks):
        start = b * features_per_block
        end = start + features_per_block
        # Block is active with probability proportional to density
        block_active = (torch.rand(batch_size, 1, device=device) < feature_density).float()
        values = torch.rand(batch_size, features_per_block, device=device)
        # Within an active block, each feature is also independently gated
        inner_mask = (torch.rand(batch_size, features_per_block, device=device) < 0.7).float()
        x[:, start:end] = block_active * inner_mask * values

    return x


def run_correlated_extension():
    """
    YOUR EXTENSION: test whether the superposition-vulnerability link
    holds when features are block-correlated instead of independent.
    """
    print("\n" + "=" * 60)
    print("EXTENSION: Block-correlated features")
    print("=" * 60)

    densities = np.logspace(0, -1, 15)  # fewer points, faster

    indep_vuln = []
    corr_vuln = []
    indep_fpd = []
    corr_fpd = []

    for density in tqdm(densities, desc="Comparing independent vs correlated"):
        # Train on independent features (standard)
        model_indep = train_model(density, adversarial=False, steps=30_000, device=DEVICE)
        indep_fpd.append(features_per_dimension(model_indep))
        indep_vuln.append(
            measure_adversarial_vulnerability(model_indep, density, device=DEVICE)
        )

        # Train on correlated features
        model_corr = ToyModel(N_FEATURES, N_HIDDEN).to(DEVICE)
        optimizer = optim.Adam(model_corr.parameters(), lr=LR)
        for _ in range(30_000):
            x = generate_correlated_sparse_data(BATCH_SIZE, N_FEATURES, density, device=DEVICE)
            x_recon = model_corr(x)
            loss = ((x_recon - x) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        corr_fpd.append(features_per_dimension(model_corr))
        # Evaluate correlated model on correlated data
        x_eval = generate_correlated_sparse_data(EVAL_SAMPLES, N_FEATURES, density, device=DEVICE)
        with torch.no_grad():
            clean_mse = ((model_corr(x_eval) - x_eval) ** 2).mean().item()
        avg_norm = x_eval.norm(dim=1).mean().item()
        eps = ADV_EPSILON_FRAC * avg_norm
        x_adv = gradient_l2_attack(model_corr, x_eval, eps)
        with torch.no_grad():
            adv_mse = ((model_corr(x_adv) - x_adv) ** 2).mean().item()
        corr_vuln.append(adv_mse / max(clean_mse, 1e-10))

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Extension: Independent vs Block-Correlated Features", fontsize=13)

    ax = axes[0]
    ax.plot(1/densities, indep_fpd, "o-", label="Independent", markersize=4)
    ax.plot(1/densities, corr_fpd, "s-", label="Block-correlated", markersize=4)
    ax.set_xscale("log")
    ax.set_xlabel("1 / feature density")
    ax.set_ylabel("Features per dimension")
    ax.set_title("Superposition level")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(indep_fpd, indep_vuln, "o", label="Independent", markersize=5, alpha=0.7)
    ax.plot(corr_fpd, corr_vuln, "s", label="Block-correlated", markersize=5, alpha=0.7)
    ax.set_xlabel("Features per dimension")
    ax.set_ylabel("Adversarial vulnerability")
    ax.set_title("Vulnerability vs superposition")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = RESULTS_DIR / "extension_correlated_features.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\n✅ Saved: {path}")
    plt.show()


# ============================================================
# 9. RUN EVERYTHING
# ============================================================
if __name__ == "__main__":
    print(f"\n{'='*60}")
    print("  Toy Model Replication")
    print(f"  {N_FEATURES} features → {N_HIDDEN} hidden dims")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}\n")

    # Core replication (paper Figures 2-3)
    results, clean_models = run_sparsity_sweep()
    densities = np.array(results["density"])
    plot_results(results)
    plot_interference_heatmaps(clean_models, densities)

    # Save raw data
    import json
    save_results = {k: [float(v) for v in vals] for k, vals in results.items()}
    with open(RESULTS_DIR / "sweep_results.json", "w") as f:
        json.dump(save_results, f, indent=2)
    print(f"✅ Saved raw data: {RESULTS_DIR / 'sweep_results.json'}")

    # Your extension
    run_correlated_extension()

    print("\n" + "=" * 60)
    print("  ✅ All toy model experiments complete!")
    print("  Check results/toy_models/ for plots and data.")
    print("=" * 60)
