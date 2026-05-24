"""
Phase 9 — The Anti-Equation: Finding the Prediction Horizon
============================================================
Don't predict fade — predict UNPREDICTABILITY.

For each cell, we ask: how far ahead can you forecast its future capacity
from its past, before the prediction becomes useless?

Method:
  For each cell, at each "current cycle" c:
    1. Fit α and k using only cycles [1, c]
    2. Project forward to cycle c + h for various horizons h
    3. Measure error vs reality
  Find the horizon h* where median error exceeds 5% (a "useless" forecast).

Then: is h* itself predictable? Is there a pattern in WHEN forecasting breaks?
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob
import os
import warnings
warnings.filterwarnings("ignore")

os.makedirs("figures", exist_ok=True)


def load_nasa_cells():
    """Load NASA per-cycle fade curves for cells in phase6_aging_per_cell.csv"""
    df = pd.read_csv("data/nasa_discharges_v2.csv")
    nasa_summary = pd.read_csv("phase6_aging_per_cell.csv")
    cells = {}
    for cid in nasa_summary["cell_id"].unique():
        sub = df[df["battery_id"] == cid].sort_values("cycle")
        if len(sub) < 30:
            continue
        cap = sub["capacity_Ah"].values
        if cap[0] <= 0:
            continue
        fade = 1.0 - cap / cap[0]
        cycle = sub["cycle"].values.astype(float)
        # only keep monotonically increasing cycles, non-negative fade
        mask = (cycle > 0) & np.isfinite(fade)
        cells[f"NASA_{cid}"] = (cycle[mask], fade[mask], "NASA")
    return cells


def load_sandia_cells(max_cells=12):
    """Load Sandia per-cycle fade curves from pickles."""
    cells = {}
    for chem in ["lfp", "nca", "nmc"]:
        files = sorted(glob(f"data/sandia_{chem}/*.pkl"))[:max_cells]
        for f in files:
            try:
                d = pd.read_pickle(f)
                if "SOH" not in d.columns or "Cycle_Index" not in d.columns:
                    continue
                d = d.sort_values("Cycle_Index")
                cycle = d["Cycle_Index"].values.astype(float)
                soh = d["SOH"].values
                fade = 1.0 - soh
                mask = (cycle > 0) & np.isfinite(fade) & (fade >= 0)
                if mask.sum() < 100:
                    continue
                name = os.path.basename(f).replace("_cycle_data", "").replace(".pkl", "")
                cells[f"Sandia_{name}"] = (cycle[mask], fade[mask], "Sandia")
            except Exception:
                continue
    return cells


def fit_power_law(c, f):
    """Fit fade = k * cycle^alpha to a window. Returns (alpha, k) or (nan, nan)."""
    pos = f > 1e-5
    if pos.sum() < 5:
        return np.nan, np.nan
    logc = np.log(c[pos])
    logf = np.log(f[pos])
    try:
        slope, intercept = np.polyfit(logc, logf, 1)
        return slope, np.exp(intercept)
    except Exception:
        return np.nan, np.nan


def measure_horizon(cycle, fade, error_threshold=0.05,
                    min_fit=20, step=10, horizons=None):
    """
    For each fit-cutoff c, project forward h cycles and measure error.
    Returns dataframe of (cutoff, horizon, predicted, actual, error).
    """
    if horizons is None:
        horizons = [10, 25, 50, 100, 200, 400, 800]
    n = len(cycle)
    rows = []
    cutoffs = list(range(min_fit, n - 10, step))
    for ci in cutoffs:
        alpha, k = fit_power_law(cycle[:ci], fade[:ci])
        if not np.isfinite(alpha) or not np.isfinite(k):
            continue
        c_now = cycle[ci - 1]
        for h in horizons:
            target_cycle = c_now + h
            # find actual fade at target cycle (interpolate)
            if target_cycle > cycle[-1]:
                continue
            actual = np.interp(target_cycle, cycle, fade)
            predicted = k * (target_cycle ** alpha)
            err = abs(predicted - actual)
            rows.append({
                "cutoff_cycle": c_now, "horizon": h, "target_cycle": target_cycle,
                "predicted": predicted, "actual": actual, "abs_error": err,
            })
    return pd.DataFrame(rows)


def cell_horizon_summary(name, cycle, fade, lab):
    """Return summary: at what horizon does median error exceed 5%?"""
    df = measure_horizon(cycle, fade)
    if df.empty:
        return None
    # median error by horizon
    median_err = df.groupby("horizon")["abs_error"].median()
    # find first horizon where median error > 5%
    over = median_err[median_err > 0.05]
    h_star = over.index.min() if len(over) > 0 else np.inf
    return {
        "cell": name, "lab": lab,
        "n_cycles": len(cycle),
        "max_fade": fade.max(),
        "h_star": h_star,
        **{f"err_h{h}": median_err.get(h, np.nan) for h in [10, 50, 100, 400]},
    }


# --- Run ---
print("Loading NASA cells...")
nasa_cells = load_nasa_cells()
print(f"  {len(nasa_cells)} NASA cells")

print("Loading Sandia cells...")
sandia_cells = load_sandia_cells()
print(f"  {len(sandia_cells)} Sandia cells")

all_cells = {**nasa_cells, **sandia_cells}
print(f"\nMeasuring prediction horizon for {len(all_cells)} cells...")

results = []
for name, (cycle, fade, lab) in all_cells.items():
    s = cell_horizon_summary(name, cycle, fade, lab)
    if s is not None:
        results.append(s)

res = pd.DataFrame(results)
print(f"\nComputed horizons for {len(res)} cells")
print(res.head(10))

# --- Aggregate ---
print(f"\n{'='*60}")
print("PHASE 9 — PREDICTION HORIZON RESULTS")
print(f"{'='*60}")
for lab, sub in res.groupby("lab"):
    finite = sub[np.isfinite(sub["h_star"])]
    pct_predictable = (sub["h_star"] >= 400).mean()
    median_h = sub["h_star"].replace(np.inf, np.nan).median()
    print(f"\n{lab} ({len(sub)} cells):")
    print(f"  Median prediction horizon (cycles until 5% error): {median_h:.0f}")
    print(f"  % of cells forecastable ≥400 cycles ahead: {pct_predictable:.0%}")
    print(f"  Median error at h=10:  {sub['err_h10'].median():.3f}")
    print(f"  Median error at h=100: {sub['err_h100'].median():.3f}")
    print(f"  Median error at h=400: {sub['err_h400'].median():.3f}")

# --- Universal? Does h* correlate with anything? ---
unified = pd.read_csv("phase8_unified_cells.csv")
# merge alpha into res
res["alpha_known"] = np.nan
for i, row in res.iterrows():
    cid = row["cell"].replace("NASA_", "").replace("Sandia_", "")
    match_nasa = unified[(unified["lab"]=="NASA")]  # would need ID match, skip
res_finite = res[np.isfinite(res["h_star"])].copy()
print(f"\nCells with finite h*: {len(res_finite)} of {len(res)}")
if len(res_finite) > 5:
    corr_with_fade = res_finite[["h_star", "max_fade", "n_cycles"]].corr()
    print("\nCorrelation matrix (h_star vs other properties):")
    print(corr_with_fade.round(3))

# --- Visualize ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Plot 1: error vs horizon, by lab
ax = axes[0]
horizons = [10, 25, 50, 100, 200, 400, 800]
for lab, color in [("NASA", "#1f77b4"), ("Sandia", "#ff7f0e")]:
    sub = res[res["lab"] == lab]
    if len(sub) == 0:
        continue
    medians = []
    for h in horizons:
        col = f"err_h{h}"
        if col in sub.columns:
            medians.append(sub[col].median())
        else:
            medians.append(np.nan)
    ax.plot(horizons, medians, "o-", color=color, label=lab, linewidth=2, markersize=8)
ax.axhline(0.05, color="red", linestyle="--", alpha=0.5, label="5% error threshold")
ax.set_xscale("log")
ax.set_xlabel("Forecast horizon (cycles ahead)", fontsize=11)
ax.set_ylabel("Median absolute error in fade prediction", fontsize=11)
ax.set_title("How fast does forecasting break?", fontsize=12, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: distribution of h*
ax = axes[1]
for lab, color in [("NASA", "#1f77b4"), ("Sandia", "#ff7f0e")]:
    sub = res[(res["lab"] == lab) & np.isfinite(res["h_star"])]
    if len(sub) == 0:
        continue
    ax.hist(sub["h_star"], bins=15, color=color, alpha=0.6, label=f"{lab} (n={len(sub)})", edgecolor="black")
ax.set_xlabel("h* (cycles until forecast hits 5% error)", fontsize=11)
ax.set_ylabel("Number of cells", fontsize=11)
ax.set_title("Prediction horizon distribution", fontsize=12, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: example cell — predicted vs actual
ax = axes[2]
# pick a representative NASA cell
example_name = "NASA_B0005" if "NASA_B0005" in all_cells else list(nasa_cells.keys())[0]
cycle, fade, lab = all_cells[example_name]
# fit using first 30% of data
n = len(cycle)
cutoff = int(n * 0.3)
alpha, k = fit_power_law(cycle[:cutoff], fade[:cutoff])
ax.plot(cycle, fade, "k-", label="actual fade", linewidth=1.5)
ax.plot(cycle[:cutoff], fade[:cutoff], "go", markersize=4, label=f"used for fit (first {cutoff})")
proj = k * cycle ** alpha
ax.plot(cycle, proj, "r--", linewidth=2, label=f"projection: k·c^α (α={alpha:.2f})")
ax.fill_between(cycle, fade - 0.05, fade + 0.05, color="gray", alpha=0.2, label="±5% band")
ax.set_xlabel("Cycle", fontsize=11)
ax.set_ylabel("Fade fraction (1 − cap/cap₀)", fontsize=11)
ax.set_title(f"Example: {example_name}\nForecast made at cycle {int(cycle[cutoff])}",
             fontsize=12, fontweight="bold")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

plt.suptitle("Phase 9 — The Anti-Equation: When does forecasting break?",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("figures/phase9_anti_equation.png", dpi=120, bbox_inches="tight")
print("\nSaved figures/phase9_anti_equation.png")

res.to_csv("phase9_horizons.csv", index=False)
print("Saved phase9_horizons.csv")
