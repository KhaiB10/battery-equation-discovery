"""
Phase 12 — Why Are NASA Cells 16× Less Forecastable Than Sandia?
=================================================================
Phase 9 found NASA's median forecast horizon = 25 cycles, Sandia's = 400 cycles.

Hypotheses:
  H1: NASA's varying load conditions add noise to fade curves
  H2: NASA cells aged into the "knee" zone (below 80% SOH); Sandia stopped earlier
  H3: NASA has fewer cycles → noisier α fits → worse forecasts
  H4: Higher per-cycle measurement noise in NASA data
  H5: Real chemistry differences

We test each one with the data we have.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob
import os
import warnings
warnings.filterwarnings("ignore")

os.makedirs("figures", exist_ok=True)


def fit_power_law(c, f):
    pos = f > 1e-5
    if pos.sum() < 5: return np.nan, np.nan
    try:
        slope, intercept = np.polyfit(np.log(c[pos]), np.log(f[pos]), 1)
        return slope, np.exp(intercept)
    except Exception:
        return np.nan, np.nan


def horizon_at_threshold(cycle, fade, threshold=0.05, min_fit=20, step=10):
    """At what horizon does median forecast error exceed threshold?"""
    n = len(cycle)
    errors_by_horizon = {h: [] for h in [10, 25, 50, 100, 200, 400]}
    for ci in range(min_fit, n - 10, step):
        alpha, k = fit_power_law(cycle[:ci], fade[:ci])
        if not np.isfinite(alpha): continue
        c_now = cycle[ci - 1]
        for h in errors_by_horizon:
            target = c_now + h
            if target > cycle[-1]: continue
            actual = np.interp(target, cycle, fade)
            predicted = k * target ** alpha
            errors_by_horizon[h].append(abs(predicted - actual))
    medians = {h: np.median(e) if e else np.nan for h, e in errors_by_horizon.items()}
    # find h* where median > threshold
    over = [h for h, m in medians.items() if np.isfinite(m) and m > threshold]
    h_star = min(over) if over else np.inf
    return h_star, medians


def measurement_noise(fade, window=10):
    """Detrended std around local moving average — measurement noise proxy."""
    if len(fade) < window * 2: return np.nan
    smooth = pd.Series(fade).rolling(window, center=True).mean().values
    resid = fade - smooth
    return np.nanstd(resid)


# ---------- LOAD ALL CELLS ----------
def load_nasa_cells():
    df = pd.read_csv("data/nasa_discharges_v2.csv")
    summary = pd.read_csv("phase6_aging_per_cell.csv")
    cells = {}
    for cid in summary["cell_id"].unique():
        sub = df[df["battery_id"] == cid].sort_values("cycle")
        if len(sub) < 30: continue
        cap = sub["capacity_Ah"].values
        if cap[0] <= 0: continue
        cells[cid] = {
            "cycle": sub["cycle"].values.astype(float),
            "fade": 1.0 - cap / cap[0],
            "soh": cap / cap[0],
            "current": sub["measured_I_A"].values,
            "temp_C": sub["ambient_T_C"].values,
            "lab": "NASA",
        }
    return cells


def load_sandia_cells():
    cells = {}
    for chem in ["lfp", "nca", "nmc"]:
        for f in sorted(glob(f"data/sandia_{chem}/*.pkl")):
            try:
                d = pd.read_pickle(f).sort_values("Cycle_Index")
                if "SOH" not in d.columns: continue
                cyc = d["Cycle_Index"].values.astype(float)
                soh = d["SOH"].values
                mask = (cyc > 0) & np.isfinite(soh) & (soh > 0)
                cyc, soh = cyc[mask], soh[mask]
                if len(cyc) < 50: continue
                name = os.path.basename(f).replace("_cycle_data", "").replace(".pkl", "")
                cells[name] = {
                    "cycle": cyc,
                    "fade": 1.0 - soh,
                    "soh": soh,
                    "current": d["mean_current"].values[mask] if "mean_current" in d.columns else np.array([]),
                    "temp_C": d.get("min_env_temp", pd.Series([np.nan]*len(d))).values[mask],
                    "lab": "Sandia",
                }
            except Exception: continue
    return cells

print("Loading cells...")
nasa = load_nasa_cells()
sandia = load_sandia_cells()
print(f"  NASA: {len(nasa)}  Sandia: {len(sandia)}")

# ---------- TEST H1: load variation ----------
print(f"\n{'='*70}")
print("H1: Current variability per cell (cycle-to-cycle std of mean current)")
print(f"{'='*70}")
nasa_cur_cv = [np.std(c["current"]) / (np.abs(np.mean(c["current"])) + 1e-9) for c in nasa.values() if len(c["current"]) > 0]
sandia_cur_cv = [np.std(c["current"]) / (np.abs(np.mean(c["current"])) + 1e-9) for c in sandia.values() if len(c["current"]) > 0]
print(f"  NASA   median CV of current: {np.median(nasa_cur_cv):.3f}  (mean {np.mean(nasa_cur_cv):.3f})")
print(f"  Sandia median CV of current: {np.median(sandia_cur_cv):.3f}  (mean {np.mean(sandia_cur_cv):.3f})")

# ---------- TEST H2: depth of aging ----------
print(f"\n{'='*70}")
print("H2: Maximum fade reached (deeper aging = noisier forecast?)")
print(f"{'='*70}")
nasa_maxfade = [c["fade"].max() for c in nasa.values()]
sandia_maxfade = [c["fade"].max() for c in sandia.values()]
print(f"  NASA   median max_fade: {np.median(nasa_maxfade):.3f} ({np.median(nasa_maxfade)*100:.0f}%)")
print(f"  Sandia median max_fade: {np.median(sandia_maxfade):.3f} ({np.median(sandia_maxfade)*100:.0f}%)")

# ---------- TEST H3: SAMPLE-SIZE EQUALIZATION (the killer test) ----------
print(f"\n{'='*70}")
print("H3: TRUNCATE Sandia to NASA-length, see if horizon collapses")
print(f"{'='*70}")
nasa_lens = [len(c["cycle"]) for c in nasa.values()]
median_nasa_len = int(np.median(nasa_lens))
print(f"  Median NASA cell length: {median_nasa_len} cycles")
print(f"  Truncating Sandia cells to first {median_nasa_len} cycles for fair comparison...")

# Forecast horizons full
nasa_h = []
for cid, c in nasa.items():
    h, _ = horizon_at_threshold(c["cycle"], c["fade"])
    if np.isfinite(h): nasa_h.append(h)

sandia_h_full = []
sandia_h_trunc = []
for nm, c in sandia.items():
    h_full, _ = horizon_at_threshold(c["cycle"], c["fade"])
    if np.isfinite(h_full): sandia_h_full.append(h_full)
    # truncate to NASA length
    n_keep = min(median_nasa_len, len(c["cycle"]))
    h_trunc, _ = horizon_at_threshold(c["cycle"][:n_keep], c["fade"][:n_keep])
    if np.isfinite(h_trunc): sandia_h_trunc.append(h_trunc)

print(f"\n  NASA forecast horizon (median): {np.median(nasa_h):.0f} cycles  (n={len(nasa_h)})")
print(f"  Sandia FULL horizon (median):   {np.median(sandia_h_full):.0f} cycles  (n={len(sandia_h_full)})")
print(f"  Sandia TRUNCATED horizon:        {np.median(sandia_h_trunc):.0f} cycles  (n={len(sandia_h_trunc)})")
ratio_full = np.median(sandia_h_full) / max(np.median(nasa_h), 1)
ratio_trunc = np.median(sandia_h_trunc) / max(np.median(nasa_h), 1)
print(f"\n  Full Sandia/NASA ratio:      {ratio_full:.1f}×")
print(f"  Truncated Sandia/NASA ratio: {ratio_trunc:.1f}×")
if ratio_trunc < ratio_full * 0.5:
    print("\n  >>> H3 IS A MAJOR FACTOR: shrinking Sandia closes most of the gap <<<")
elif ratio_trunc < ratio_full * 0.8:
    print("\n  >>> H3 partially explains the gap <<<")
else:
    print("\n  >>> H3 alone does NOT explain it — even matched-length Sandia is way more predictable <<<")

# ---------- TEST H4: measurement noise ----------
print(f"\n{'='*70}")
print("H4: Per-cycle measurement noise (residuals from smoothed fade)")
print(f"{'='*70}")
nasa_noise = [measurement_noise(c["fade"]) for c in nasa.values()]
sandia_noise = [measurement_noise(c["fade"]) for c in sandia.values()]
nasa_noise = [n for n in nasa_noise if np.isfinite(n)]
sandia_noise = [n for n in sandia_noise if np.isfinite(n)]
print(f"  NASA   median noise σ: {np.median(nasa_noise):.5f}")
print(f"  Sandia median noise σ: {np.median(sandia_noise):.5f}")
print(f"  Ratio NASA/Sandia: {np.median(nasa_noise)/np.median(sandia_noise):.1f}×")

# ---------- VISUALIZE ----------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Panel 1: horizon comparison
ax = axes[0, 0]
positions = [1, 2, 3]
data = [nasa_h, sandia_h_trunc, sandia_h_full]
labels = ["NASA\n(native)", "Sandia\n(truncated to NASA length)", "Sandia\n(full)"]
bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                 boxprops=dict(facecolor="lightblue"), medianprops=dict(color="red", linewidth=2))
ax.set_xticks(positions)
ax.set_xticklabels(labels)
ax.set_ylabel("Forecast horizon (cycles until 5% error)")
ax.set_yscale("log")
ax.set_title("H3: Does truncation close the gap?", fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
for i, d in enumerate(data):
    ax.text(i+1, max(d)*1.2, f"median: {np.median(d):.0f}", ha="center", fontsize=10, fontweight="bold")

# Panel 2: measurement noise distribution
ax = axes[0, 1]
ax.hist(nasa_noise, bins=15, alpha=0.6, color="#1f77b4", edgecolor="black", label=f"NASA (n={len(nasa_noise)})")
ax.hist(sandia_noise, bins=15, alpha=0.6, color="#ff7f0e", edgecolor="black", label=f"Sandia (n={len(sandia_noise)})")
ax.set_xlabel("Per-cycle measurement noise σ")
ax.set_ylabel("Cell count")
ax.set_title(f"H4: NASA is {np.median(nasa_noise)/np.median(sandia_noise):.1f}× noisier per cycle", fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Panel 3: max-fade comparison
ax = axes[1, 0]
ax.hist(nasa_maxfade, bins=12, alpha=0.6, color="#1f77b4", edgecolor="black", label=f"NASA (n={len(nasa_maxfade)})")
ax.hist(sandia_maxfade, bins=12, alpha=0.6, color="#ff7f0e", edgecolor="black", label=f"Sandia (n={len(sandia_maxfade)})")
ax.set_xlabel("Max fade reached (1 − cap/cap₀)")
ax.set_ylabel("Cell count")
ax.set_title(f"H2: NASA pushed cells {np.median(nasa_maxfade)/np.median(sandia_maxfade):.1f}× deeper into aging", fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Panel 4: example cells side-by-side
ax = axes[1, 1]
# pick a NASA cell and a Sandia cell with similar starting state
nasa_example = list(nasa.values())[0]
sandia_example = list(sandia.values())[0]
ax.plot(nasa_example["cycle"], nasa_example["fade"], color="#1f77b4", linewidth=1.2,
        alpha=0.8, label=f"NASA example (n={len(nasa_example['cycle'])})")
ax.plot(sandia_example["cycle"], sandia_example["fade"], color="#ff7f0e", linewidth=1.2,
        alpha=0.8, label=f"Sandia example (n={len(sandia_example['cycle'])})")
ax.set_xlabel("Cycle")
ax.set_ylabel("Fade (1 − cap/cap₀)")
ax.set_title("Side-by-side: NASA jittery & short vs Sandia long & smooth", fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle("Phase 12 — Why are NASA cells 16× less forecastable?", fontsize=14, fontweight="bold", y=1.00)
plt.tight_layout()
plt.savefig("figures/phase12_horizon_mystery.png", dpi=120, bbox_inches="tight")
print(f"\nSaved figures/phase12_horizon_mystery.png")

# ---------- VERDICT ----------
print(f"\n{'='*70}")
print("PHASE 12 VERDICT")
print(f"{'='*70}")
print(f"""
Evidence summary:
  H1 (load variation):    NASA CV(current) = {np.median(nasa_cur_cv):.2f} vs Sandia {np.median(sandia_cur_cv):.2f}
  H2 (depth of aging):    NASA median max_fade {np.median(nasa_maxfade)*100:.0f}% vs Sandia {np.median(sandia_maxfade)*100:.0f}%
  H3 (sample size):       truncating Sandia drops its horizon by {(1 - np.median(sandia_h_trunc)/np.median(sandia_h_full))*100:.0f}%
  H4 (measurement noise): NASA is {np.median(nasa_noise)/np.median(sandia_noise):.1f}× noisier per cycle

  Horizon ratios:
    Sandia full / NASA = {ratio_full:.1f}×
    Sandia truncated / NASA = {ratio_trunc:.1f}×  ← if this is near 1×, sample size explains everything
""")
