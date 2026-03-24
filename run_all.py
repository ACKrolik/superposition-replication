"""
run_all.py — Complete toy model replication + all plots
Generates:
  results/toy_models/figure2_replication.png   (3-panel, no placeholder)
  results/toy_models/interference_heatmaps.png (W^T W comparison)
  results/toy_models/extension_correlated.png  (your original extension)
  results/toy_models/sweep_results.json        (raw data)

Run: conda activate superposition && python run_all.py
Time: ~10-15 min on M1 MacBook Air
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no GUI needed
import matplotlib.pyplot as plt
import json
from pathlib import Path
from tqdm import tqdm

# ---- Config ------------------------------------------------
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
N_FEATURES = 100
N_HIDDEN = 20
BATCH_SIZE = 1024
LR = 1e-3
SEED = 42
torch.manual_seed(SEED)

OUT = Path("results/toy_models")
OUT.mkdir(parents=True, exist_ok=True)

print(f"Device: {DEVICE}")
print(f"Output: {OUT}/")
print()


# ============================================================
# MODEL + DATA
# ============================================================
class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Parameter(torch.randn(N_HIDDEN, N_FEATURES) * 0.01)
        self.b = nn.Parameter(torch.zeros(N_FEATURES))

    def forward(self, x):
        h = x @ self.W.T
        return torch.relu(h @ self.W + self.b)


def make_data(batch, density, device):
    mask = (torch.rand(batch, N_FEATURES, device=device) < density).float()
    return mask * torch.rand(batch, N_FEATURES, device=device)


# ============================================================
# ATTACK
# ============================================================
def gradient_attack(model, x, eps):
    x_in = (x + torch.randn_like(x) * 1e-4).requires_grad_(True)
    loss = ((model(x_in) - x_in) ** 2).sum()
    loss.backward()
    g = x_in.grad
    delta = eps * g / g.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return (x + delta).detach()


# ============================================================
# TRAINING
# ============================================================
def train_model(density, steps, adversarial=False):
    model = ToyModel().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)
    for _ in range(steps):
        x = make_data(BATCH_SIZE, density, DEVICE)
        clean_loss = ((model(x) - x) ** 2).mean()
        if adversarial:
            eps = 0.1 * x.norm(dim=1).mean().item()
            xa = gradient_attack(model, x, eps)
            adv_loss = ((model(xa) - xa) ** 2).mean()
            loss = 0.5 * clean_loss + 0.5 * adv_loss
        else:
            loss = clean_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


# ============================================================
# MEASUREMENT
# ============================================================
def features_per_dim(model):
    W = model.W.detach()
    return (W.norm() ** 2 / N_HIDDEN).item()


def measure_vulnerability(model, density, n=10000):
    model.eval()
    x = make_data(n, density, DEVICE)
    with torch.no_grad():
        clean_mse = ((model(x) - x) ** 2).mean().item()
    eps = 0.1 * x.norm(dim=1).mean().item()
    xa = gradient_attack(model, x, eps)
    with torch.no_grad():
        adv_mse = ((model(xa) - xa) ** 2).mean().item()
    return adv_mse / max(clean_mse, 1e-10)


# ============================================================
# EXPERIMENT 1: SPARSITY SWEEP
# ============================================================
print("=" * 55)
print("  EXPERIMENT 1: Sparsity sweep (30 clean + 30 robust)")
print("=" * 55)

densities = np.logspace(0, -1, 30)

clean_fpd, clean_vuln = [], []
robust_fpd, robust_vuln = [], []
clean_models = []

for i, d in enumerate(tqdm(densities, desc="Clean models   ")):
    m = train_model(d, steps=50_000, adversarial=False)
    clean_models.append(m)
    clean_fpd.append(features_per_dim(m))
    clean_vuln.append(measure_vulnerability(m, d))

for i, d in enumerate(tqdm(densities, desc="Robust models  ")):
    m = train_model(d, steps=100_000, adversarial=True)
    robust_fpd.append(features_per_dim(m))
    robust_vuln.append(measure_vulnerability(m, d))

# Save raw data
data = {
    "density": densities.tolist(),
    "clean_fpd": clean_fpd,
    "clean_vuln": clean_vuln,
    "robust_fpd": robust_fpd,
    "robust_vuln": robust_vuln,
}
with open(OUT / "sweep_results.json", "w") as f:
    json.dump(data, f, indent=2)
print(f"✅ Saved {OUT / 'sweep_results.json'}")


# ============================================================
# PLOT 1: 3-PANEL FIGURE (Paper Figure 2)
# ============================================================
inv = 1.0 / densities

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(
    "Replication: Adversarial Examples Are Not Bugs, They Are Superposition",
    fontsize=13, fontweight="bold",
)

ax = axes[0]
ax.plot(inv, clean_fpd, "o-", color="tab:blue", label="Clean", markersize=4)
ax.plot(inv, robust_fpd, "o-", color="tab:orange", label="Adversarial training", markersize=4)
ax.set_xscale("log")
ax.set_xlabel("1 / feature density (→ sparser)")
ax.set_ylabel("Features per dimension")
ax.set_title("A: Superposition vs. sparsity")
ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.plot(clean_fpd, clean_vuln, "o", color="tab:blue", label="Clean", markersize=5, alpha=0.7)
ax.plot(robust_fpd, robust_vuln, "o", color="tab:orange", label="Adversarial training", markersize=5, alpha=0.7)
ax.set_xlabel("Features per dimension")
ax.set_ylabel("Adversarial vulnerability (ratio)")
ax.set_title("B: Vulnerability vs. superposition")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[2]
ax.plot(inv, clean_vuln, "o-", color="tab:blue", label="Clean", markersize=4)
ax.plot(inv, robust_vuln, "o-", color="tab:orange", label="Adversarial training", markersize=4)
ax.set_xscale("log")
ax.set_xlabel("1 / feature density (→ sparser)")
ax.set_ylabel("Adversarial vulnerability (ratio)")
ax.set_title("C: Vulnerability vs. sparsity")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT / "figure2_replication.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"✅ Saved {OUT / 'figure2_replication.png'}")


# ============================================================
# PLOT 2: INTERFERENCE HEATMAPS (Paper Figure 3B)
# ============================================================
print()
print("Generating interference heatmaps...")

idx_dense = 0                    # density = 1.0
idx_sparse = len(densities) - 1  # density = 0.1

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Feature Interference (W⊤W) — Clean Models", fontsize=13)

for ax, idx, label in [
    (axes[0], idx_dense, f"Dense (density={densities[idx_dense]:.2f})"),
    (axes[1], idx_sparse, f"Sparse (density={densities[idx_sparse]:.2f})"),
]:
    G = (clean_models[idx].W.detach().cpu().T @ clean_models[idx].W.detach().cpu()).numpy()
    np.fill_diagonal(G, 0)
    im = ax.imshow(G, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax.set_title(label)
    ax.set_xlabel("Feature j")
    ax.set_ylabel("Feature i")
    plt.colorbar(im, ax=ax, shrink=0.8)
    mask = ~np.eye(G.shape[0], dtype=bool)
    mean_interf = np.abs(G[mask]).mean()
    ax.text(
        0.02, 0.98, f"Mean |interference|: {mean_interf:.4f}",
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", alpha=0.8),
    )

plt.tight_layout()
fig.savefig(OUT / "interference_heatmaps.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"✅ Saved {OUT / 'interference_heatmaps.png'}")


# ============================================================
# EXPERIMENT 2: CORRELATED FEATURES EXTENSION
# ============================================================
print()
print("=" * 55)
print("  EXPERIMENT 2: Block-correlated features extension")
print("=" * 55)

def make_correlated_data(batch, density, device, n_blocks=10):
    fpb = N_FEATURES // n_blocks
    x = torch.zeros(batch, N_FEATURES, device=device)
    for b in range(n_blocks):
        s, e = b * fpb, (b + 1) * fpb
        active = (torch.rand(batch, 1, device=device) < density).float()
        inner = (torch.rand(batch, fpb, device=device) < 0.7).float()
        x[:, s:e] = active * inner * torch.rand(batch, fpb, device=device)
    return x


ext_densities = np.logspace(0, -1, 15)
indep_fpd, indep_vuln = [], []
corr_fpd, corr_vuln = [], []

for i, d in enumerate(tqdm(ext_densities, desc="Extension sweep")):
    # Independent
    m = train_model(d, steps=30_000, adversarial=False)
    indep_fpd.append(features_per_dim(m))
    indep_vuln.append(measure_vulnerability(m, d))

    # Correlated
    mc = ToyModel().to(DEVICE)
    opt = optim.Adam(mc.parameters(), lr=LR)
    for _ in range(30_000):
        x = make_correlated_data(BATCH_SIZE, d, DEVICE)
        loss = ((mc(x) - x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    corr_fpd.append(features_per_dim(mc))
    x_eval = make_correlated_data(10000, d, DEVICE)
    with torch.no_grad():
        cmse = ((mc(x_eval) - x_eval) ** 2).mean().item()
    eps = 0.1 * x_eval.norm(dim=1).mean().item()
    xa = gradient_attack(mc, x_eval, eps)
    with torch.no_grad():
        amse = ((mc(xa) - xa) ** 2).mean().item()
    corr_vuln.append(amse / max(cmse, 1e-10))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Extension: Independent vs Block-Correlated Features", fontsize=13)

ax = axes[0]
ax.plot(1 / ext_densities, indep_fpd, "o-", label="Independent", markersize=4)
ax.plot(1 / ext_densities, corr_fpd, "s-", label="Block-correlated", markersize=4)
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
fig.savefig(OUT / "extension_correlated.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"✅ Saved {OUT / 'extension_correlated.png'}")


# ============================================================
# DONE
# ============================================================
print()
print("=" * 55)
print("  ✅ ALL DONE — files in results/toy_models/:")
for f in sorted(OUT.iterdir()):
    print(f"     {f.name}  ({f.stat().st_size // 1024} KB)")
print("=" * 55)
