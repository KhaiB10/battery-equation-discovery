"""
Phase 13 — The Three-Lab Fingerprint Stress Test
=================================================
In Phase 8 we showed labs are 98% distinguishable with only NASA vs Sandia (47 cells).
Adding HNEI (14 cells, NMC-LCO at 25C) gives us a third independent lab.

The question: does the lab-fingerprint claim survive expansion to a 3-class problem?
If yes: lab fingerprints are universal.
If HNEI cells get confused with NASA OR Sandia: maybe what we found was just
  a NASA-vs-Sandia accident.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pickle, os, glob, warnings
warnings.filterwarnings("ignore")

os.makedirs("figures", exist_ok=True)


def fit_power_law(c, f):
    pos = f > 1e-5
    if pos.sum() < 5: return np.nan, np.nan, np.nan
    try:
        logc, logf = np.log(c[pos]), np.log(f[pos])
        slope, intercept = np.polyfit(logc, logf, 1)
        # R^2
        pred = slope * logc + intercept
        ss_res = np.sum((logf - pred) ** 2)
        ss_tot = np.sum((logf - logf.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        return slope, np.exp(intercept), r2
    except Exception:
        return np.nan, np.nan, np.nan


# ---------- LOAD HNEI ----------
def parse_hnei():
    rows = []
    for f in sorted(glob.glob("data/hnei/HNEI/*.pkl")):
        try:
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            cd = d.get("cycle_data", [])
            if len(cd) < 50:
                continue
            cycles, caps = [], []
            for c in cd:
                # discharge capacity per cycle: max of discharge_capacity_in_Ah array
                dcap = c.get("discharge_capacity_in_Ah")
                if dcap is None or len(dcap) == 0:
                    continue
                cyc_num = c.get("cycle_number")
                if cyc_num is None or cyc_num <= 0:
                    continue
                # ensure list-of-numbers
                arr = np.asarray(dcap, dtype=float)
                arr = arr[np.isfinite(arr)]
                if len(arr) == 0:
                    continue
                cycles.append(cyc_num)
                caps.append(arr.max())  # peak discharge capacity that cycle
            if len(cycles) < 30:
                continue
            cycles = np.array(cycles, dtype=float)
            caps = np.array(caps, dtype=float)
            # sort and dedupe
            order = np.argsort(cycles)
            cycles, caps = cycles[order], caps[order]
            if caps[0] <= 0:
                continue
            fade = 1.0 - caps / caps[0]
            mask = (cycles > 0) & np.isfinite(fade) & (fade >= -0.05)
            cycles, fade = cycles[mask], fade[mask]
            # Fit
            alpha, k, r2 = fit_power_law(cycles, fade)
            if not np.isfinite(alpha):
                continue
            name = os.path.basename(f).replace(".pkl", "")
            rows.append({
                "cell": name, "lab": "HNEI",
                "alpha": alpha, "k": k, "r2": r2,
                "n_points": len(cycles), "max_fade": fade.max(),
                "T_K": 298.15,  # all HNEI at 25C
            })
        except Exception as e:
            print(f"  skip {os.path.basename(f)}: {e}")
    return pd.DataFrame(rows)


print("Parsing HNEI cells...")
hnei = parse_hnei()
print(f"  Got {len(hnei)} HNEI cells")
print(hnei[["cell", "alpha", "k", "r2", "n_points", "max_fade"]].to_string(index=False))


# ---------- LOAD NASA + SANDIA (from previous phases) ----------
nasa_sandia = pd.read_csv("phase8_unified_cells.csv")
print(f"\nNASA + Sandia cells: {len(nasa_sandia)}")

# Unify schemas
hnei_clean = hnei[["lab", "alpha", "k", "r2", "max_fade", "n_points", "T_K"]]
combined = pd.concat([nasa_sandia[["lab", "alpha", "k", "r2", "max_fade", "n_points", "T_K"]], hnei_clean], ignore_index=True)
print(f"\nThree-lab combined dataset: {len(combined)} cells")
print(combined.groupby("lab").size())

combined.to_csv("phase13_three_lab_features.csv", index=False)

# ---------- THE FAIR FINGERPRINT TEST ----------
# We use ONLY shape features (alpha, k, r2). Exclude T_K because HNEI is single-temp
# (would be unfair — model could just predict HNEI whenever T=298.15).
# Also exclude max_fade and n_points (protocol artifacts).
feature_cols = ["alpha", "k", "r2"]
X = combined[feature_cols].values
y = combined["lab"].values
print(f"\nFeatures used: {feature_cols}")
print("(deliberately excluding T_K, max_fade, n_points to avoid cheating)")

clf = RandomForestClassifier(n_estimators=300, random_state=42, max_depth=5)
scores = cross_val_score(clf, X, y, cv=LeaveOneOut(), scoring="accuracy")
y_pred = cross_val_predict(clf, X, y, cv=LeaveOneOut())
accuracy = scores.mean()

# 3-class baseline: predict majority class
counts = pd.Series(y).value_counts()
baseline = counts.max() / len(y)

print(f"\n{'='*70}")
print("PHASE 13 — THREE-LAB FINGERPRINT TEST")
print(f"{'='*70}")
print(f"Leave-One-Out accuracy: {accuracy:.1%}  (n={len(y)} cells, 3 classes)")
print(f"Baseline (predict majority): {baseline:.1%}")
print(f"Lift: +{(accuracy - baseline)*100:.1f} percentage points")

# Confusion matrix
labels = sorted(set(y))
cm = confusion_matrix(y, y_pred, labels=labels)
print(f"\nConfusion matrix (rows=true, cols=predicted):")
print(f"{'':<12} " + " ".join([f"{l:<10}" for l in labels]))
for i, lab in enumerate(labels):
    print(f"{lab:<12} " + " ".join([f"{cm[i,j]:<10}" for j in range(len(labels))]))

# Feature importance
clf_full = RandomForestClassifier(n_estimators=500, random_state=42, max_depth=5)
clf_full.fit(X, y)
imp = pd.Series(clf_full.feature_importances_, index=feature_cols).sort_values(ascending=False)
print(f"\nFeature importance:")
for f, i in imp.items():
    print(f"  {f}: {i:.3f}")

# ---------- PER-LAB ACCURACY ----------
print(f"\nPer-lab accuracy:")
for lab in labels:
    mask = y == lab
    acc = (y_pred[mask] == lab).mean()
    print(f"  {lab}: {acc:.1%} ({(y_pred[mask]==lab).sum()}/{mask.sum()})")

# ---------- VISUALIZE ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
colors_lab = {"NASA": "#1f77b4", "Sandia": "#ff7f0e", "HNEI": "#2ca02c"}
markers = {"NASA": "o", "Sandia": "^", "HNEI": "s"}

# Panel 1: α vs k by lab
ax = axes[0]
for lab in labels:
    sub = combined[combined["lab"] == lab]
    ax.scatter(sub["alpha"], sub["k"], c=colors_lab[lab], marker=markers[lab], s=80,
               alpha=0.7, edgecolors="black", linewidths=0.5, label=f"{lab} (n={len(sub)})")
ax.set_xlabel("α (aging exponent)")
ax.set_ylabel("k (aging coefficient)")
ax.set_yscale("log")
ax.set_title("Fade-curve params across 3 labs", fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Panel 2: PCA
ax = axes[1]
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
for lab in labels:
    mask = y == lab
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=colors_lab[lab], marker=markers[lab], s=80,
               alpha=0.7, edgecolors="black", linewidths=0.5, label=lab)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} var)")
ax.set_title("PCA: do 3 labs separate?", fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Panel 3: Confusion matrix as heatmap
ax = axes[2]
im = ax.imshow(cm, cmap="Blues", aspect="auto")
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels)
ax.set_yticklabels(labels)
ax.set_xlabel("Predicted lab")
ax.set_ylabel("True lab")
ax.set_title(f"Confusion matrix — overall acc {accuracy:.0%}", fontweight="bold")
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black", fontweight="bold", fontsize=12)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle("Phase 13 — Lab Fingerprint Survives 3-Lab Stress Test?", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("figures/phase13_three_lab_test.png", dpi=120, bbox_inches="tight")
print(f"\nSaved figures/phase13_three_lab_test.png")

# ---------- VERDICT ----------
print(f"\n{'='*70}")
print("PHASE 13 VERDICT")
print(f"{'='*70}")
if accuracy > baseline + 0.30:
    print(f">>> LAB FINGERPRINT IS UNIVERSAL <<<")
    print(f"With 3 labs and a much harder problem, accuracy ({accuracy:.0%})")
    print(f"still vastly beats baseline ({baseline:.0%}).")
    print(f"Confirms Phase 8 was not a 2-lab accident.")
elif accuracy > baseline + 0.10:
    print(f">>> WEAK BUT REAL FINGERPRINT <<<")
    print(f"Accuracy beats baseline but less decisively than Phase 8.")
    print(f"Suggests some lab-pair contrasts are stronger than others.")
else:
    print(f">>> FINGERPRINT MAY BE 2-LAB ARTIFACT <<<")
    print(f"Adding HNEI degrades the result. Phase 8 was specific to NASA vs Sandia.")
