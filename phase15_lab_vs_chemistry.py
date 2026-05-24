"""
Phase 15 — Lab vs Chemistry: Which Predicts Cycle Life Better?
================================================================
The field's foundational assumption: "chemistry + temperature determines aging."
Our work suggests: "lab matters too, maybe more."

Test: predict cycle life (or fade rate / max fade reached) using:
  Model A: chemistry + temperature only
  Model B: lab identity only
  Model C: both

If Model B (lab alone) beats Model A (chemistry alone), the field's framing is wrong.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_score, cross_val_predict
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

import os
os.makedirs("figures", exist_ok=True)

# ---------- Assemble combined dataset with chemistry, lab, temperature, and target ----------
nasa = pd.read_csv("phase6_aging_per_cell.csv")
sandia = pd.read_csv("phase7_alpha_fits.csv")
hnei_features = pd.read_csv("phase14_rich_features.csv")

# NASA: chemistry is LCO-NMC (varied), T from mean_T_K
nasa_rec = pd.DataFrame({
    "cell": nasa["cell_id"],
    "lab": "NASA",
    "chemistry": "LCO/NMC",  # NASA cells were Li-ion with mixed cathodes (typical 2008 commercial)
    "T_C": nasa["mean_T_K"] - 273.15,
    "alpha": nasa["alpha"],
    "k": nasa["k"],
    "max_fade": nasa["max_fade"],
    "n_cycles": nasa["n_points"],
})

# Sandia: chemistry explicit
sandia_rec = pd.DataFrame({
    "cell": sandia["name"],
    "lab": "Sandia",
    "chemistry": sandia["chem"],  # LFP, NCA, NMC
    "T_C": sandia["T_K_nominal"] - 273.15,
    "alpha": sandia["alpha"],
    "k": sandia["k"],
    "max_fade": sandia["max_fade"],
    "n_cycles": sandia["n_points"],
})

# HNEI: NMC-LCO at 25C
# Read alpha from phase13
phase13 = pd.read_csv("phase13_three_lab_features.csv")
hnei_alpha = phase13[phase13["lab"] == "HNEI"].reset_index(drop=True)
# Use feature file to get cells
hnei_cells = hnei_features[hnei_features["lab"] == "HNEI"].reset_index(drop=True)
hnei_rec = pd.DataFrame({
    "cell": hnei_cells["cell"],
    "lab": "HNEI",
    "chemistry": "NMC/LCO",
    "T_C": 25.0,
    "alpha": hnei_alpha["alpha"],
    "k": hnei_alpha["k"],
    "max_fade": hnei_alpha["max_fade"],
    "n_cycles": hnei_alpha["n_points"],
})

df = pd.concat([nasa_rec, sandia_rec, hnei_rec], ignore_index=True).dropna(subset=["alpha", "k"])
print(f"Combined dataset: {len(df)} cells")
print(df.groupby(["lab", "chemistry"]).size())

# ---------- Targets ----------
# Use α (aging exponent) as the primary fade descriptor.
# Cycle life isn't directly comparable (Sandia/HNEI stopped early), so we use α and k.
y_alpha = df["alpha"].values
y_logk = np.log(df["k"].values.clip(min=1e-10))

# ---------- Build feature matrices ----------
chem_dummies = pd.get_dummies(df["chemistry"], prefix="chem").astype(float)
lab_dummies = pd.get_dummies(df["lab"], prefix="lab").astype(float)

# Model A: chemistry + temperature
X_A = pd.concat([chem_dummies, df[["T_C"]].reset_index(drop=True)], axis=1).values

# Model B: lab + temperature
X_B = pd.concat([lab_dummies, df[["T_C"]].reset_index(drop=True)], axis=1).values

# Model C: chemistry + lab + temperature
X_C = pd.concat([chem_dummies, lab_dummies, df[["T_C"]].reset_index(drop=True)], axis=1).values

# Model D: lab only (no temperature)
X_D = lab_dummies.values

# Model E: chemistry only (no temperature)
X_E = chem_dummies.values

# ---------- Evaluate ----------
def evaluate(X, y, name):
    if X.shape[1] == 0:
        return np.nan, np.nan
    reg = RandomForestRegressor(n_estimators=300, random_state=42, max_depth=4)
    # LOO cross_val_predict gives one prediction per cell; THEN compute R² over the full set.
    # (cross_val_score with 'r2' returns NaN per fold because LOO has 1 test point per fold.)
    y_pred = cross_val_predict(reg, X, y, cv=LeaveOneOut())
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    return r2, rmse

print(f"\n{'='*70}")
print("PREDICTING α (aging exponent) — leave-one-out R²")
print(f"{'='*70}")
results_alpha = []
for name, X in [("A: chem + T", X_A), ("B: lab + T", X_B), ("C: chem + lab + T", X_C),
                 ("D: lab only", X_D), ("E: chem only", X_E)]:
    r2, rmse = evaluate(X, y_alpha, name)
    results_alpha.append({"model": name, "r2": r2, "rmse": rmse})
    print(f"  {name:<22}  R² = {r2:+.3f}   RMSE = {rmse:.3f}")

print(f"\n{'='*70}")
print("PREDICTING log(k) (aging coefficient) — leave-one-out R²")
print(f"{'='*70}")
results_logk = []
for name, X in [("A: chem + T", X_A), ("B: lab + T", X_B), ("C: chem + lab + T", X_C),
                 ("D: lab only", X_D), ("E: chem only", X_E)]:
    r2, rmse = evaluate(X, y_logk, name)
    results_logk.append({"model": name, "r2": r2, "rmse": rmse})
    print(f"  {name:<22}  R² = {r2:+.3f}   RMSE = {rmse:.3f}")

# ---------- Predict max_fade (a proxy for stress-induced damage) ----------
y_maxfade = df["max_fade"].values
print(f"\n{'='*70}")
print("PREDICTING max fade reached")
print(f"{'='*70}")
results_maxfade = []
for name, X in [("A: chem + T", X_A), ("B: lab + T", X_B), ("C: chem + lab + T", X_C),
                 ("D: lab only", X_D), ("E: chem only", X_E)]:
    r2, rmse = evaluate(X, y_maxfade, name)
    results_maxfade.append({"model": name, "r2": r2, "rmse": rmse})
    print(f"  {name:<22}  R² = {r2:+.3f}   RMSE = {rmse:.3f}")

# ---------- Save summary ----------
summary = pd.DataFrame({
    "model": [r["model"] for r in results_alpha],
    "R²_predict_alpha": [r["r2"] for r in results_alpha],
    "R²_predict_logk": [r["r2"] for r in results_logk],
    "R²_predict_maxfade": [r["r2"] for r in results_maxfade],
})
summary.to_csv("phase15_lab_vs_chem_results.csv", index=False)
print(f"\nSaved phase15_lab_vs_chem_results.csv")
print(summary.to_string(index=False))

# ---------- Visualize ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
targets = [("α (aging exponent)", results_alpha),
           ("log k (aging coefficient)", results_logk),
           ("max fade reached", results_maxfade)]
for ax, (target_name, results) in zip(axes, targets):
    models = [r["model"] for r in results]
    r2s = [r["r2"] for r in results]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    bars = ax.barh(models, r2s, color=colors, edgecolor="black")
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel(f"Leave-one-out R²")
    ax.set_title(f"Predicting {target_name}", fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")
    for i, r in enumerate(r2s):
        ax.text(r + (0.02 if r >= 0 else -0.02), i, f"{r:+.2f}",
                va="center", ha="left" if r >= 0 else "right", fontsize=10, fontweight="bold")

plt.suptitle("Phase 15 — Lab vs Chemistry: which carries more predictive signal?",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("figures/phase15_lab_vs_chemistry.png", dpi=120, bbox_inches="tight")
print(f"\nSaved figures/phase15_lab_vs_chemistry.png")

# ---------- VERDICT ----------
print(f"\n{'='*70}")
print("PHASE 15 VERDICT")
print(f"{'='*70}")
lab_r2 = results_alpha[3]["r2"]   # D: lab only
chem_r2 = results_alpha[4]["r2"]  # E: chem only
if lab_r2 > chem_r2 + 0.05:
    print(f""">>> LAB > CHEMISTRY <<<
Lab identity alone (R²={lab_r2:.2f}) outpredicts chemistry alone (R²={chem_r2:.2f}).
The field's "chemistry-first" framing is upside-down.""")
elif chem_r2 > lab_r2 + 0.05:
    print(f""">>> CHEMISTRY > LAB <<<
Chemistry (R²={chem_r2:.2f}) still beats lab (R²={lab_r2:.2f}). The field's
framing is right, but lab still contributes substantial signal.""")
else:
    print(f""">>> LAB ≈ CHEMISTRY <<<
They carry equal signal (lab R²={lab_r2:.2f}, chem R²={chem_r2:.2f}).
Both must be jointly modeled. Ignoring either is a 50% information loss.""")
