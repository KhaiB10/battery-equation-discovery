"""
Phase 10 — The Lab-Invariant Hunt
==================================
Given that labs leave a fingerprint (Phase 8), is there any RATIO or
NORMALIZED quantity that travels across labs?

Strategy: stop comparing absolute α between labs. Instead compare:
  - Temperature SENSITIVITY of α (how much hotter cells age faster, in ratio)
  - Within-lab z-scores
  - Within-lab ranks vs temperature ranks
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import os

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("phase8_unified_cells.csv")
print("Unified dataset:")
print(df.groupby("lab").size())

# --- Test 1: Temperature sensitivity ratio ---
# For each lab, compute mean α at low T and mean α at high T, then ratio
print(f"\n{'='*60}")
print("TEST 1: Temperature sensitivity — does α grow with T in BOTH labs?")
print(f"{'='*60}")

for lab in df["lab"].unique():
    sub = df[df["lab"] == lab].copy()
    t_low, t_high = sub["T_K"].min(), sub["T_K"].max()
    if t_high - t_low < 5:
        continue
    median_t = sub["T_K"].median()
    lower = sub[sub["T_K"] <= median_t]["alpha"]
    upper = sub[sub["T_K"] > median_t]["alpha"]
    if len(lower) == 0 or len(upper) == 0:
        continue
    ratio = upper.mean() / lower.mean()
    print(f"\n{lab}: T range {t_low:.0f}–{t_high:.0f} K")
    print(f"  α (cold half, T≤{median_t:.0f}K): mean={lower.mean():.3f} (n={len(lower)})")
    print(f"  α (warm half, T>{median_t:.0f}K): mean={upper.mean():.3f} (n={len(upper)})")
    print(f"  Ratio α_warm/α_cold: {ratio:.3f}")

# --- Test 2: Spearman correlation of α vs T within each lab ---
print(f"\n{'='*60}")
print("TEST 2: Rank correlation α↔T within each lab (lab-invariant test)")
print(f"{'='*60}")
print("If hot cells reliably age faster, Spearman should be POSITIVE in both labs.")

correlations = {}
for lab in df["lab"].unique():
    sub = df[df["lab"] == lab]
    if len(sub) < 5:
        continue
    rho, p = spearmanr(sub["T_K"], sub["alpha"])
    correlations[lab] = (rho, p, len(sub))
    print(f"\n{lab} (n={len(sub)}):")
    print(f"  Spearman ρ(T, α) = {rho:+.3f}  (p={p:.3f})")

# --- Test 3: Z-score normalization, then test if Z(α) correlates with Z(T) across labs ---
print(f"\n{'='*60}")
print("TEST 3: Within-lab z-scored α vs within-lab z-scored T (universal?)")
print(f"{'='*60}")

df_z = df.copy()
for col in ["alpha", "T_K", "k"]:
    df_z[f"z_{col}"] = df_z.groupby("lab")[col].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))

rho_all, p_all = spearmanr(df_z["z_T_K"], df_z["z_alpha"])
print(f"Spearman ρ(z_T, z_α) across BOTH labs: {rho_all:+.3f}  (p={p_all:.4f})")
print("(if labs share the same INTERNAL law, this should be strongly positive)")

# Also test per-chemistry within Sandia (different chemistries = different sub-labs?)
print(f"\nWithin Sandia by chemistry:")
sandia_full = pd.read_csv("phase7_alpha_fits.csv")
for chem in sandia_full["chem"].unique():
    sub = sandia_full[sandia_full["chem"] == chem]
    if len(sub) < 5:
        continue
    rho, p = spearmanr(sub["T_K_nominal"], sub["alpha"])
    print(f"  {chem} (n={len(sub)}): Spearman ρ(T, α) = {rho:+.3f}  (p={p:.3f})")

# --- Visualize ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Plot 1: raw α vs T by lab
ax = axes[0]
for lab, color, marker in [("NASA", "#1f77b4", "o"), ("Sandia", "#ff7f0e", "^")]:
    sub = df[df["lab"] == lab]
    ax.scatter(sub["T_K"], sub["alpha"], c=color, marker=marker, s=80,
               alpha=0.7, edgecolors="black", linewidths=0.5, label=lab)
    # fit line
    if len(sub) >= 3:
        p = np.polyfit(sub["T_K"], sub["alpha"], 1)
        xs = np.linspace(sub["T_K"].min(), sub["T_K"].max(), 30)
        ax.plot(xs, np.polyval(p, xs), "--", color=color, alpha=0.6)
ax.set_xlabel("Temperature (K)", fontsize=11)
ax.set_ylabel("α (aging exponent)", fontsize=11)
ax.set_title("Raw α vs T — different slopes per lab", fontsize=12, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: z-scored — does this collapse?
ax = axes[1]
for lab, color, marker in [("NASA", "#1f77b4", "o"), ("Sandia", "#ff7f0e", "^")]:
    sub = df_z[df_z["lab"] == lab]
    ax.scatter(sub["z_T_K"], sub["z_alpha"], c=color, marker=marker, s=80,
               alpha=0.7, edgecolors="black", linewidths=0.5, label=lab)
ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
ax.axvline(0, color="gray", linestyle=":", alpha=0.5)
# combined fit
if len(df_z) >= 5:
    p = np.polyfit(df_z["z_T_K"], df_z["z_alpha"], 1)
    xs = np.linspace(df_z["z_T_K"].min(), df_z["z_T_K"].max(), 30)
    ax.plot(xs, np.polyval(p, xs), "k--", alpha=0.7, label=f"joint slope: {p[0]:+.2f}")
ax.set_xlabel("z-score of T within lab", fontsize=11)
ax.set_ylabel("z-score of α within lab", fontsize=11)
ax.set_title(f"After lab-normalization: ρ = {rho_all:+.2f}", fontsize=12, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: per-chemistry within Sandia
ax = axes[2]
chems = sandia_full["chem"].unique()
colors_c = {"LFP": "#2ca02c", "NCA": "#d62728", "NMC": "#9467bd"}
for chem in chems:
    sub = sandia_full[sandia_full["chem"] == chem]
    rho, p = spearmanr(sub["T_K_nominal"], sub["alpha"])
    ax.scatter(sub["T_K_nominal"], sub["alpha"], c=colors_c.get(chem, "gray"), s=80,
               alpha=0.7, edgecolors="black", linewidths=0.5,
               label=f"{chem} (ρ={rho:+.2f})")
ax.set_xlabel("Temperature (K)", fontsize=11)
ax.set_ylabel("α (aging exponent)", fontsize=11)
ax.set_title("Within Sandia: do chemistries agree?", fontsize=12, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle("Phase 10 — Hunting a Lab-Invariant", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("figures/phase10_lab_invariant.png", dpi=120, bbox_inches="tight")
print("\nSaved figures/phase10_lab_invariant.png")

# --- Final verdict ---
print(f"\n{'='*60}")
print("PHASE 10 VERDICT")
print(f"{'='*60}")
nasa_rho = correlations.get("NASA", (np.nan,))[0]
sandia_rho = correlations.get("Sandia", (np.nan,))[0]
print(f"Within-lab Spearman ρ(T, α):")
print(f"  NASA:   {nasa_rho:+.3f}")
print(f"  Sandia: {sandia_rho:+.3f}")
print(f"  Cross-lab z-score correlation: {rho_all:+.3f}")

if nasa_rho > 0.3 and sandia_rho > 0.3:
    print("\n>>> LAB-INVARIANT DIRECTION FOUND <<<")
    print("Within every lab, hotter cells age faster. The DIRECTION is universal,")
    print("even though the magnitude is lab-specific.")
elif np.sign(nasa_rho) != np.sign(sandia_rho):
    print("\n>>> EVEN THE DIRECTION FLIPS <<<")
    print("Different labs disagree even on whether heat speeds or slows aging.")
    print("This is a stronger negative result than Phase 7.")
else:
    print("\n>>> WEAK / NO INVARIANT FOUND <<<")
