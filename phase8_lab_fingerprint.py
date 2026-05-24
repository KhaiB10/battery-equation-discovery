"""
Phase 8 — The Lab Fingerprint Hypothesis
=========================================
Can we identify which lab a battery cell came from using ONLY its fade curve?

If yes: every lab leaves an invisible fingerprint on its cells that dominates
any chemistry effect. This would explain why our equations don't generalize.

If no: cells from different labs are statistically indistinguishable, and
our Phase 7 failure must come from something else.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

os.makedirs("figures", exist_ok=True)

# --- Load both datasets ---
nasa = pd.read_csv("phase6_aging_per_cell.csv")
sandia = pd.read_csv("phase7_alpha_fits.csv")

print("NASA cells:", len(nasa))
print("Sandia cells:", len(sandia))

# --- Unify schemas ---
# NASA columns: cell_id, source, alpha, k, r2, n_points, max_fade, mean_C_rate, mean_T_K
# Sandia: name, alpha, k, r2, n_points, max_fade, T_K, chem, T_C_nominal, disC_nominal, T_K_nominal

nasa_features = pd.DataFrame({
    "lab": "NASA",
    "alpha": nasa["alpha"],
    "k": nasa["k"],
    "r2": nasa["r2"],
    "max_fade": nasa["max_fade"],
    "n_points": nasa["n_points"],
    "T_K": nasa["mean_T_K"],
})

sandia_features = pd.DataFrame({
    "lab": "Sandia",
    "alpha": sandia["alpha"],
    "k": sandia["k"],
    "r2": sandia["r2"],
    "max_fade": sandia["max_fade"],
    "n_points": sandia["n_points"],
    "T_K": sandia["T_K_nominal"],
})

df = pd.concat([nasa_features, sandia_features], ignore_index=True)
print(f"\nTotal cells: {len(df)}")
print(df.groupby("lab").size())

# --- THE FAIR TEST ---
# We must NOT include features that trivially identify the lab.
# n_points is unfair (Sandia ran way longer tests).
# max_fade is unfair (Sandia's were stopped at lower fade).
# So we use only the SHAPE parameters: alpha, k, r2, and T_K.
# These are properties of the fade curve, not the test protocol.

feature_cols = ["alpha", "k", "r2", "T_K"]
X = df[feature_cols].values
y = df["lab"].values

print(f"\nUsing features: {feature_cols}")
print("(deliberately excluding n_points and max_fade — those would be cheating)")

# --- Classifier: Leave-One-Out cross-validation ---
clf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=4)
scores = cross_val_score(clf, X, y, cv=LeaveOneOut(), scoring="accuracy")
accuracy = scores.mean()
baseline = max((y == "NASA").mean(), (y == "Sandia").mean())

print(f"\n{'='*60}")
print(f"LAB FINGERPRINT CLASSIFIER (Leave-One-Out CV)")
print(f"{'='*60}")
print(f"Accuracy: {accuracy:.1%}  (n={len(y)} cells)")
print(f"Baseline (predict majority class): {baseline:.1%}")
print(f"Lift over baseline: +{(accuracy - baseline)*100:.1f} percentage points")

# --- Feature importance: WHAT gives the lab away? ---
clf_full = RandomForestClassifier(n_estimators=500, random_state=42, max_depth=4)
clf_full.fit(X, y)
importances = pd.Series(clf_full.feature_importances_, index=feature_cols).sort_values(ascending=False)
print(f"\nFeature importance (what reveals the lab):")
for feat, imp in importances.items():
    print(f"  {feat}: {imp:.3f}")

# --- The harder test: can we tell labs apart WITHIN the same temperature? ---
# Both labs have 25°C-ish cells. If lab fingerprint is real, we should be able
# to tell them apart even when temperature is matched.
print(f"\n{'='*60}")
print(f"HARDER TEST: Match temperature, can we still tell?")
print(f"{'='*60}")

# NASA 24°C cells (297.15K) vs Sandia 25°C cells (298.15K)
nasa_25 = df[(df["lab"] == "NASA") & (df["T_K"].between(295, 300))]
sandia_25 = df[(df["lab"] == "Sandia") & (df["T_K"].between(295, 300))]
print(f"NASA cells near 25°C: {len(nasa_25)}")
print(f"Sandia cells near 25°C: {len(sandia_25)}")

matched = pd.concat([nasa_25, sandia_25])
X_m = matched[["alpha", "k", "r2"]].values  # drop T_K since it's matched
y_m = matched["lab"].values

if len(matched) >= 4 and len(set(y_m)) == 2:
    clf_m = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=3)
    scores_m = cross_val_score(clf_m, X_m, y_m, cv=LeaveOneOut(), scoring="accuracy")
    matched_acc = scores_m.mean()
    matched_baseline = max((y_m == "NASA").mean(), (y_m == "Sandia").mean())
    print(f"\nTemperature-matched accuracy: {matched_acc:.1%}")
    print(f"Baseline: {matched_baseline:.1%}")
    print(f"Lift: +{(matched_acc - matched_baseline)*100:.1f} pp")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Plot 1: α vs k, colored by lab
ax = axes[0]
for lab, color, marker in [("NASA", "#1f77b4", "o"), ("Sandia", "#ff7f0e", "^")]:
    sub = df[df["lab"] == lab]
    ax.scatter(sub["alpha"], sub["k"], c=color, marker=marker, s=80,
               alpha=0.7, edgecolors="black", linewidths=0.5, label=lab)
ax.set_xlabel("α (aging exponent)", fontsize=11)
ax.set_ylabel("k (aging coefficient)", fontsize=11)
ax.set_yscale("log")
ax.set_title("Fade-curve parameters by lab", fontsize=12, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: PCA — do the labs cluster?
ax = axes[1]
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
for lab, color, marker in [("NASA", "#1f77b4", "o"), ("Sandia", "#ff7f0e", "^")]:
    mask = y == lab
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=color, marker=marker, s=80,
               alpha=0.7, edgecolors="black", linewidths=0.5, label=lab)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} variance)", fontsize=11)
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} variance)", fontsize=11)
ax.set_title("PCA: do labs cluster in feature space?", fontsize=12, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: classifier confidence visualization — feature importance bar chart
ax = axes[2]
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importances)))
bars = ax.barh(importances.index[::-1], importances.values[::-1], color=colors)
ax.set_xlabel("Importance (Random Forest)", fontsize=11)
ax.set_title(f"What reveals the lab?\nLOO accuracy: {accuracy:.0%} vs baseline {baseline:.0%}",
             fontsize=12, fontweight="bold")
for i, (feat, imp) in enumerate(zip(importances.index[::-1], importances.values[::-1])):
    ax.text(imp + 0.01, i, f"{imp:.2f}", va="center", fontsize=10)
ax.set_xlim(0, max(importances.values) * 1.2)
ax.grid(True, alpha=0.3, axis="x")

plt.suptitle("Phase 8 — The Lab Fingerprint Hypothesis", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("figures/phase8_lab_fingerprint.png", dpi=120, bbox_inches="tight")
print("\nSaved figures/phase8_lab_fingerprint.png")

# Save unified feature table
df.to_csv("phase8_unified_cells.csv", index=False)
print("Saved phase8_unified_cells.csv")

print(f"\n{'='*60}")
print(f"PHASE 8 VERDICT")
print(f"{'='*60}")
if accuracy > baseline + 0.15:
    print(f">>> LAB FINGERPRINT IS REAL <<<")
    print(f"With just 4 fade-curve features and no protocol info, we identify")
    print(f"the lab of origin {accuracy:.0%} of the time (baseline {baseline:.0%}).")
    print(f"This means lab-specific factors DOMINATE chemistry and temperature.")
else:
    print(f">>> NO STRONG FINGERPRINT <<<")
    print(f"Labs are not strongly distinguishable from fade shape alone.")
