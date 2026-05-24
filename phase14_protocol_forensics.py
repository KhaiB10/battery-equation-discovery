"""
Phase 14 — Protocol Forensics: WHAT exactly is the lab fingerprint?
====================================================================
Phase 13 proved labs are 92% identifiable. But what SPECIFICALLY gives them away?

We extract a richer set of protocol features per cell from cycle-level data:
  - C-rate signature (mean and variance of discharge current)
  - Voltage window (min, max, swing)
  - Cycle duration
  - Initial capacity (~ form factor / chemistry proxy)
  - Capacity volatility (cycle-to-cycle std)
  - Temperature setpoint discipline (std of ambient T)

Then we ask which features carry the discriminative signal. The TOP feature(s)
are the smoking-gun lab signature.

Outcome: a prescriptive list — "if you want cross-lab generalization, control
these N variables."
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.inspection import permutation_importance
from glob import glob
import os, pickle, warnings
warnings.filterwarnings("ignore")

os.makedirs("figures", exist_ok=True)


# ---------- Build richer feature set per cell ----------

def features_nasa(cell_id, df):
    sub = df[df["battery_id"] == cell_id].sort_values("cycle")
    if len(sub) < 30: return None
    cap = sub["capacity_Ah"].values
    cur = sub["measured_I_A"].values
    Tamb = sub["ambient_T_C"].values
    vmin = sub["V_min"].values
    vmax = sub["V_max"].values
    dur = sub["duration_s"].values
    if cap[0] <= 0: return None
    fade = 1.0 - cap / cap[0]
    return {
        "lab": "NASA", "cell": cell_id,
        "init_cap_Ah": cap[0],
        "mean_C_rate": float(np.mean(np.abs(cur)) / cap[0]),
        "current_cv": float(np.std(cur) / (np.abs(np.mean(cur)) + 1e-9)),
        "v_swing": float(np.mean(vmax - vmin)),
        "v_max_mean": float(np.mean(vmax)),
        "v_min_mean": float(np.mean(vmin)),
        "mean_duration_s": float(np.mean(dur)),
        "T_set_C": float(np.mean(Tamb)),
        "T_discipline": float(np.std(Tamb)),  # low = disciplined
        "cap_volatility": float(np.std(np.diff(cap)) / (cap[0] + 1e-9)),
        "n_cycles": len(sub),
        "max_fade": float(fade.max()),
    }


def features_sandia(name, d):
    if "SOH" not in d.columns: return None
    d = d.sort_values("Cycle_Index")
    soh = d["SOH"].values
    cap = d["Discharge_Capacity (Ah)"].values if "Discharge_Capacity (Ah)" in d.columns else None
    if cap is None or len(cap) == 0 or cap[0] <= 0: return None
    # Sandia mean_current is cycle-averaged (mostly zero from rest). Recover discharge rate from
    # nominal discharge current parsed from filename: e.g. '*_0.5C_*' or extracted otherwise.
    # We rely on the discharge capacity and known protocol — Sandia ran ~1C charge, varied discharge.
    # Simplest robust feature: just record cap[0] and use it indirectly.
    Tenv_min = d["min_env_temp"].values if "min_env_temp" in d.columns else np.array([])
    Tenv_max = d["max_env_temp"].values if "max_env_temp" in d.columns else np.array([])
    Tamb = (Tenv_min + Tenv_max) / 2 if len(Tenv_min) and len(Tenv_max) else np.array([])
    fade = 1.0 - soh
    return {
        "lab": "Sandia", "cell": name,
        "init_cap_Ah": float(cap[0]),
        "mean_C_rate": np.nan,  # not comparable across labs due to averaging-window mismatch
        "current_cv": np.nan,
        "v_swing": np.nan,
        "v_max_mean": np.nan, "v_min_mean": np.nan,
        "mean_duration_s": np.nan,
        "T_set_C": float(np.mean(Tamb)) if len(Tamb) else np.nan,
        "T_discipline": float(np.std(Tamb)) if len(Tamb) else np.nan,
        "cap_volatility": float(np.std(np.diff(cap)) / (cap[0] + 1e-9)) if len(cap) > 1 else np.nan,
        "n_cycles": len(d),
        "max_fade": float(fade.max()),
    }


def features_hnei(name, d):
    cd = d.get("cycle_data", [])
    if len(cd) < 30: return None
    caps, currents, vmins, vmaxs, durs, Tamb = [], [], [], [], [], []
    init_cap = None
    for c in cd:
        dcap = np.asarray(c.get("discharge_capacity_in_Ah") or [], dtype=float)
        cur = np.asarray(c.get("current_in_A") or [], dtype=float)
        v = np.asarray(c.get("voltage_in_V") or [], dtype=float)
        t = np.asarray(c.get("time_in_s") or [], dtype=float)
        T = np.asarray(c.get("temperature_in_C") or [], dtype=float)
        if len(dcap) == 0 or not np.isfinite(dcap).any(): continue
        cap_this = np.nanmax(dcap)
        if not np.isfinite(cap_this) or cap_this <= 0: continue
        caps.append(cap_this)
        if len(cur) > 0:
            # mean discharge-phase current (where current is negative or below -threshold)
            disc_mask = cur < -0.1
            if disc_mask.any():
                currents.append(float(np.nanmean(np.abs(cur[disc_mask]))))
        if len(v) > 0:
            vmins.append(float(np.nanmin(v)))
            vmaxs.append(float(np.nanmax(v)))
        if len(t) > 0:
            durs.append(float(t[-1] - t[0]))
        if len(T) > 0 and np.isfinite(T).any():
            Tamb.append(float(np.nanmean(T)))
    if not caps: return None
    caps = np.array(caps)
    init_cap = caps[0]
    fade = 1.0 - caps / init_cap
    return {
        "lab": "HNEI", "cell": name,
        "init_cap_Ah": float(init_cap),
        "mean_C_rate": float(np.mean(currents)) / init_cap if currents else np.nan,
        "current_cv": float(np.std(currents) / (np.mean(currents) + 1e-9)) if len(currents) > 1 else np.nan,
        "v_swing": float(np.mean(np.array(vmaxs) - np.array(vmins))) if vmins and vmaxs else np.nan,
        "v_max_mean": float(np.mean(vmaxs)) if vmaxs else np.nan,
        "v_min_mean": float(np.mean(vmins)) if vmins else np.nan,
        "mean_duration_s": float(np.mean(durs)) if durs else np.nan,
        "T_set_C": float(np.mean(Tamb)) if Tamb else 25.0,
        "T_discipline": float(np.std(Tamb)) if len(Tamb) > 1 else np.nan,
        "cap_volatility": float(np.std(np.diff(caps)) / init_cap),
        "n_cycles": len(caps),
        "max_fade": float(fade.max()),
    }


# ---------- Build feature dataframe ----------
print("Building NASA features...")
nasa_df = pd.read_csv("data/nasa_discharges_v2.csv")
summary = pd.read_csv("phase6_aging_per_cell.csv")
nasa_feats = []
for cid in summary["cell_id"].unique():
    f = features_nasa(cid, nasa_df)
    if f: nasa_feats.append(f)
print(f"  {len(nasa_feats)} NASA cells")

print("Building Sandia features...")
sandia_feats = []
for chem in ["lfp", "nca", "nmc"]:
    for fpath in sorted(glob(f"data/sandia_{chem}/*.pkl")):
        try:
            d = pd.read_pickle(fpath)
            name = os.path.basename(fpath).replace("_cycle_data", "").replace(".pkl", "")
            f = features_sandia(name, d)
            if f: sandia_feats.append(f)
        except Exception: pass
print(f"  {len(sandia_feats)} Sandia cells")

print("Building HNEI features...")
hnei_feats = []
for fpath in sorted(glob("data/hnei/HNEI/*.pkl")):
    try:
        with open(fpath, "rb") as fh:
            d = pickle.load(fh)
        name = os.path.basename(fpath).replace(".pkl", "")
        f = features_hnei(name, d)
        if f: hnei_feats.append(f)
    except Exception as e:
        print(f"  skip: {e}")
print(f"  {len(hnei_feats)} HNEI cells")

feats = pd.DataFrame(nasa_feats + sandia_feats + hnei_feats)
print(f"\nTotal cells: {len(feats)}")
print(feats.groupby("lab").size())
feats.to_csv("phase14_rich_features.csv", index=False)

# ---------- Per-lab summary of each feature ----------
print(f"\n{'='*70}")
print("PER-LAB FEATURE SUMMARY (mean ± std)")
print(f"{'='*70}")
feat_cols = ["init_cap_Ah", "mean_C_rate", "current_cv", "v_swing", "v_max_mean",
             "v_min_mean", "T_set_C", "T_discipline", "cap_volatility"]
for col in feat_cols:
    means = feats.groupby("lab")[col].mean()
    stds = feats.groupby("lab")[col].std()
    print(f"\n{col}:")
    for lab in ["NASA", "Sandia", "HNEI"]:
        m, s = means.get(lab, np.nan), stds.get(lab, np.nan)
        print(f"  {lab}: {m:.4f} ± {s:.4f}")

# ---------- Run classifier with rich features ----------
# Drop columns that are mostly NaN OR carry within-lab-constant artifacts (T_discipline leaks NASA→0)
LEAK_FEATURES = {"T_discipline"}  # NASA stored T as single value/cycle → std=0 artifact
usable = [c for c in feat_cols if feats[c].notna().sum() >= len(feats) * 0.7 and c not in LEAK_FEATURES]
print(f"\nUsable features (≥70% present, no leakage): {usable}")

# Impute remaining NaNs with per-lab median (so it's not totally degenerate)
X = feats[usable].copy()
for col in usable:
    X[col] = X.groupby(feats["lab"])[col].transform(lambda s: s.fillna(s.median()))
    X[col] = X[col].fillna(X[col].median())
y = feats["lab"].values

clf = RandomForestClassifier(n_estimators=500, random_state=42, max_depth=6)
loo = LeaveOneOut()
scores = cross_val_score(clf, X, y, cv=loo, scoring="accuracy")
print(f"\nLOO accuracy with rich protocol features: {scores.mean():.1%}")

# ---------- The key analysis: PERMUTATION IMPORTANCE ----------
# (Random Forest importance is biased toward high-cardinality. Permutation is fairer.)
clf.fit(X, y)
perm = permutation_importance(clf, X, y, n_repeats=50, random_state=42, scoring="accuracy")
importance_df = pd.DataFrame({
    "feature": usable,
    "perm_importance": perm.importances_mean,
    "perm_std": perm.importances_std,
}).sort_values("perm_importance", ascending=False)
print(f"\n{'='*70}")
print("PERMUTATION IMPORTANCE — what gives the lab away?")
print(f"{'='*70}")
print(importance_df.to_string(index=False))

# ---------- Pairwise lab contrasts: which feature separates each pair? ----------
print(f"\n{'='*70}")
print("PAIRWISE LAB CONTRASTS — Cohen's d effect size")
print(f"{'='*70}")
pairs = [("NASA", "Sandia"), ("NASA", "HNEI"), ("Sandia", "HNEI")]
def cohen_d(a, b):
    a, b = np.array(a), np.array(b)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2: return np.nan
    s = np.sqrt(((len(a)-1)*np.var(a, ddof=1) + (len(b)-1)*np.var(b, ddof=1)) / (len(a)+len(b)-2))
    return (np.mean(a) - np.mean(b)) / (s + 1e-12)

contrast_table = []
for lab1, lab2 in pairs:
    row = {"pair": f"{lab1} vs {lab2}"}
    for col in usable:
        d = cohen_d(feats[feats["lab"]==lab1][col], feats[feats["lab"]==lab2][col])
        row[col] = d
    contrast_table.append(row)
contrast_df = pd.DataFrame(contrast_table)
print(contrast_df.to_string(index=False))

# ---------- Visualization ----------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Panel 1: permutation importance bar chart
ax = axes[0, 0]
imp_sorted = importance_df.sort_values("perm_importance")
bars = ax.barh(imp_sorted["feature"], imp_sorted["perm_importance"],
                xerr=imp_sorted["perm_std"], color="steelblue", edgecolor="black", error_kw={"capsize": 4})
ax.set_xlabel("Permutation importance (Δ accuracy when shuffled)")
ax.set_title(f"What gives the lab away? (rich-feature acc {scores.mean():.0%})", fontweight="bold")
ax.grid(True, alpha=0.3, axis="x")
for i, (v, s) in enumerate(zip(imp_sorted["perm_importance"], imp_sorted["perm_std"])):
    ax.text(v + s + 0.005, i, f"{v:.3f}", va="center", fontsize=9)

# Panel 2: top feature scatter
top_feat = importance_df.iloc[0]["feature"]
second_feat = importance_df.iloc[1]["feature"]
ax = axes[0, 1]
colors_lab = {"NASA": "#1f77b4", "Sandia": "#ff7f0e", "HNEI": "#2ca02c"}
markers = {"NASA": "o", "Sandia": "^", "HNEI": "s"}
for lab in feats["lab"].unique():
    sub = feats[feats["lab"] == lab]
    ax.scatter(sub[top_feat], sub[second_feat], c=colors_lab[lab], marker=markers[lab],
               s=80, alpha=0.7, edgecolors="black", linewidths=0.5, label=lab)
ax.set_xlabel(f"{top_feat}  (most discriminative)")
ax.set_ylabel(f"{second_feat}  (2nd most)")
ax.set_title("Labs separate on top 2 features", fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Panel 3: heatmap of pairwise effect sizes
ax = axes[1, 0]
cmat = contrast_df.set_index("pair")[usable].values
im = ax.imshow(np.abs(cmat), cmap="Reds", aspect="auto", vmin=0)
ax.set_xticks(range(len(usable)))
ax.set_xticklabels(usable, rotation=45, ha="right")
ax.set_yticks(range(len(pairs)))
ax.set_yticklabels([f"{a} vs {b}" for a, b in pairs])
ax.set_title("|Cohen's d|: how strongly each feature separates each lab pair", fontweight="bold")
for i in range(len(pairs)):
    for j in range(len(usable)):
        v = cmat[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center",
                    color="white" if abs(v) > np.nanmax(np.abs(cmat))/2 else "black", fontsize=9)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Panel 4: box plot of top feature by lab
ax = axes[1, 1]
box_data = [feats[feats["lab"]==l][top_feat].dropna().values for l in ["NASA", "Sandia", "HNEI"]]
box_labels = ["NASA", "Sandia", "HNEI"]
# Filter out empty arrays
box_data_valid = [(d, l) for d, l in zip(box_data, box_labels) if len(d) > 0]
if box_data_valid:
    bp = ax.boxplot([d for d, _ in box_data_valid],
                     positions=range(1, len(box_data_valid)+1),
                     patch_artist=True, widths=0.5,
                     medianprops=dict(color="red", linewidth=2))
    for i, (_, lab) in enumerate(box_data_valid):
        bp["boxes"][i].set_facecolor(colors_lab[lab])
        bp["boxes"][i].set_alpha(0.6)
    ax.set_xticks(range(1, len(box_data_valid)+1))
    ax.set_xticklabels([l for _, l in box_data_valid])
ax.set_ylabel(top_feat)
ax.set_title(f"Distribution of {top_feat} by lab", fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")

plt.suptitle("Phase 14 — The Smoking Gun: WHICH variables identify a lab",
             fontsize=14, fontweight="bold", y=1.00)
plt.tight_layout()
plt.savefig("figures/phase14_protocol_forensics.png", dpi=120, bbox_inches="tight")
print(f"\nSaved figures/phase14_protocol_forensics.png")

# ---------- VERDICT ----------
print(f"\n{'='*70}")
print("PHASE 14 VERDICT — PRESCRIPTION")
print(f"{'='*70}")
top3 = importance_df.head(3)
print(f"""
The lab fingerprint decomposes into specific protocol variables.

Top 3 discriminative features:
  1. {top3.iloc[0]['feature']:<20} (importance {top3.iloc[0]['perm_importance']:.3f})
  2. {top3.iloc[1]['feature']:<20} (importance {top3.iloc[1]['perm_importance']:.3f})
  3. {top3.iloc[2]['feature']:<20} (importance {top3.iloc[2]['perm_importance']:.3f})

>>> PRESCRIPTION FOR CROSS-LAB GENERALIZATION <<<
If you want a battery aging model to generalize, the field needs to standardize
or explicitly report these top variables. Until then, every "universal" law is
just one lab's fingerprint dressed in physics notation.
""")
