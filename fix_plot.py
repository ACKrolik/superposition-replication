import json
import numpy as np
import matplotlib.pyplot as plt

with open("results/toy_models/sweep_results.json") as f:
    results = json.load(f)

densities = np.array(results["density"])
inv = 1.0 / densities

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Replication: Adversarial Examples Are Not Bugs, They Are Superposition",
             fontsize=13, fontweight="bold")

ax = axes[0]
ax.plot(inv, results["clean_fpd"], "o-", color="tab:blue", label="Clean", markersize=4)
ax.plot(inv, results["robust_fpd"], "o-", color="tab:orange", label="Adversarial training", markersize=4)
ax.set_xscale("log"); ax.set_xlabel("1 / feature density (→ sparser)")
ax.set_ylabel("Features per dimension"); ax.set_title("A: Superposition vs. sparsity")
ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5); ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[1]
ax.plot(results["clean_fpd"], results["clean_vuln"], "o", color="tab:blue", label="Clean", markersize=5, alpha=0.7)
ax.plot(results["robust_fpd"], results["robust_vuln"], "o", color="tab:orange", label="Adversarial training", markersize=5, alpha=0.7)
ax.set_xlabel("Features per dimension"); ax.set_ylabel("Adversarial vulnerability (ratio)")
ax.set_title("B: Vulnerability vs. superposition"); ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[2]
ax.plot(inv, results["clean_vuln"], "o-", color="tab:blue", label="Clean", markersize=4)
ax.plot(inv, results["robust_vuln"], "o-", color="tab:orange", label="Adversarial training", markersize=4)
ax.set_xscale("log"); ax.set_xlabel("1 / feature density (→ sparser)")
ax.set_ylabel("Adversarial vulnerability (ratio)"); ax.set_title("C: Vulnerability vs. sparsity")
ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/toy_models/figure2_replication.png", dpi=150, bbox_inches="tight")
print("Overwrote results/toy_models/figure2_replication.png")
