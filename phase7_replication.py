"""
Phase 7 — Replicate α(T) on Sandia LFP/NCA/NMC data
=====================================================
Phase 6 found that the aging exponent α (in 1 - SOH = k * cycle^α) follows
Arrhenius vs temperature: α(T) = 10.63 − 2740/T  (NASA 18-cell sample, R²=0.69).

Phase 7 tests this on Sandia National Labs cells of THREE different chemistries
(LFP, NCA, NMC), each cycled at 15°C, 25°C, and 35°C to substantial capacity fade.

If the same α(T) relationship reproduces — even with chemistry-specific k —
it's a real cross-lab, cross-chemistry universal law for the SHAPE of aging.

If α(T) differs by chemistry, the relationship is at best chemistry-family
specific.
"""
import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

def r2(y, yp):
    return 1 - np.var(y - yp) / np.var(y)

def parse_filename(path):
    """LFP_15C_0_100_0_5_1C_a_cycle_data.pkl → (chem, T_C, ch_C, dis_C, letter)"""
    name = os.path.basename(path).replace("_cycle_data.pkl", "")
    parts = name.split("_")
    # Format: CHEM_TC_DOD1_DOD2_chC1_chC2_disCC_letter
    # e.g. LFP_15C_0_100_0_5_1C_a → CHEM=LFP T=15 DoD=0-100 chC=0.5C disC=1C letter=a
    chem = parts[0]
    T_C = int(parts[1].replace("C",""))
    # Discharge C-rate is the 7th token: format like "1C", "2C", "0", "5C" combos
    # Actually filename is CHEM_TC_dod1_dod2_ch_disX
    # Simplification: pull from name with regex
    m = re.match(r"([A-Z]+)_(\d+)C_(\d+)_(\d+)_(\d+)_(\d+)C?_([0-9.]+)C_([a-z])", name)
    if m:
        chem, T, dod1, dod2, ch1, ch2, disC, letter = m.groups()
        T_C = int(T)
        disC = float(disC.replace("_", "."))
        return chem, T_C, disC, letter
    # Fallback simple parse
    return chem, T_C, 1.0, parts[-1]

def fit_alpha(df, name):
    """Fit 1 - SOH = k * cycle^alpha in log-log space."""
    g = df[df['SOH'].notna() & (df['Cycle_Index'] > 0)].copy()
    g = g.sort_values('Cycle_Index')
    cycle = g['Cycle_Index'].values
    fade = 1 - g['SOH'].values
    # Need real fade and enough points
    mask = (fade > 0.005) & (cycle > 5)
    if mask.sum() < 20:
        return None
    cm = cycle[mask]; fm = fade[mask]
    try:
        coef = np.polyfit(np.log(cm), np.log(fm), 1)
        alpha, logk = coef
        pred = coef[0]*np.log(cm) + coef[1]
        r2_log = r2(np.log(fm), pred)
        if r2_log < 0.3:
            return None
        max_fade = fm.max()
        # Mean cell temperature
        T_K = np.nanmean(g['min_env_temp'].values) + 273.15 if 'min_env_temp' in g else None
        return {
            "name": name,
            "alpha": alpha,
            "k": np.exp(logk),
            "r2": r2_log,
            "n_points": int(mask.sum()),
            "max_fade": max_fade,
            "T_K": T_K,
        }
    except Exception:
        return None

print("Phase 7 — Cross-chemistry α(T) replication")
print("="*70)

# Collect all pickle files
pkl_files = []
for chem_dir in ["sandia_lfp", "sandia_nca", "sandia_nmc"]:
    files = sorted(glob.glob(f"data/{chem_dir}/*.pkl"))
    pkl_files.extend(files)

print(f"Found {len(pkl_files)} pickle files\n")

results = []
for path in pkl_files:
    chem, T_C, disC, letter = parse_filename(path)
    try:
        df = pd.read_pickle(path)
    except Exception as e:
        print(f"  Skipped {os.path.basename(path)}: {e}")
        continue
    name = f"{chem}_{T_C}C_{disC}C_{letter}"
    fit = fit_alpha(df, name)
    if fit is None:
        continue
    fit["chem"] = chem
    fit["T_C_nominal"] = T_C
    fit["disC_nominal"] = disC
    results.append(fit)

res = pd.DataFrame(results)
res["T_K_nominal"] = res["T_C_nominal"] + 273.15
res = res.sort_values(["chem","T_C_nominal"])
print("Per-cell α fits:")
print(res[["name","chem","T_K_nominal","alpha","k","r2","max_fade","n_points"]].to_string(index=False))

print(f"\nTotal cells with good fits: {len(res)}")

# ===================================================================
# Compare to Phase 6's law: α(T) = 10.63 − 2740/T (from NASA)
# ===================================================================
alpha_nasa_pred = lambda T: 10.63 - 2740/T

print("\n" + "="*70)
print("α(T) PREDICTION vs OBSERVED (Sandia)")
print("="*70)

for chem in res["chem"].unique():
    sub = res[res["chem"]==chem]
    print(f"\n{chem}:")
    grp = sub.groupby("T_K_nominal").agg(alpha_mean=("alpha","mean"), alpha_std=("alpha","std"),
                                          n=("alpha","count"))
    for T_K, row in grp.iterrows():
        pred = alpha_nasa_pred(T_K)
        std_str = f"±{row['alpha_std']:.2f}" if row['n']>1 and not np.isnan(row['alpha_std']) else ""
        print(f"  T={T_K-273.15:.0f}°C: observed α = {row['alpha_mean']:.2f}{std_str}  (n={row['n']})  |  NASA-predicted α = {pred:.2f}")

# Fit a fresh α(T) on Sandia data, compare slope
T_K = res["T_K_nominal"].values
alpha_obs = res["alpha"].values
coef_sandia = np.polyfit(1/T_K, alpha_obs, 1)
slope_san, intercept_san = coef_sandia
r2_sandia_law = r2(alpha_obs, intercept_san + slope_san/T_K)
print(f"\nSandia-only fit:  α = {intercept_san:.2f} + {slope_san:.0f}·(1/T)  R²={r2_sandia_law:.3f}")
print(f"NASA law:         α = 10.63 + −2740·(1/T)  R²(on Sandia) = {r2(alpha_obs, alpha_nasa_pred(T_K)):.3f}")

# Per-chemistry α(T) fits
print("\nPer-chemistry α(T) fits (Sandia):")
for chem in res["chem"].unique():
    sub = res[res["chem"]==chem]
    if len(sub) < 3:
        continue
    c = np.polyfit(1/sub["T_K_nominal"].values, sub["alpha"].values, 1)
    pred = c[1] + c[0]/sub["T_K_nominal"].values
    r2c = r2(sub["alpha"].values, pred)
    print(f"  {chem}: α = {c[1]:.2f} + {c[0]:.0f}·(1/T)  R²={r2c:.3f}  (n={len(sub)})")

# ===================================================================
# VISUALIZATION
# ===================================================================
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Panel 1: NASA's law overlaid on Sandia α
ax = axes[0]
T_grid = np.linspace(280, 320, 100)
ax.plot(T_grid, alpha_nasa_pred(T_grid), 'k--', lw=2.5, label='Phase 6 law: α = 10.63 − 2740/T (NASA, R²=0.69)')

# Sandia per chemistry
chem_colors = {"LFP": "#2ca02c", "NCA": "#d62728", "NMC": "#1f77b4"}
chem_markers = {"LFP": "s", "NCA": "^", "NMC": "o"}
for chem, sub in res.groupby("chem"):
    ax.scatter(sub["T_K_nominal"], sub["alpha"],
               c=chem_colors.get(chem,"gray"), marker=chem_markers.get(chem,"o"),
               s=100, edgecolor='black', linewidth=0.5, label=f'Sandia {chem} (n={len(sub)})', alpha=0.85)

# Also overlay NASA points for context
nasa_age = pd.read_csv("phase6_aging_per_cell.csv")
nasa_age = nasa_age[nasa_age['source']=='NASA']
ax.scatter(nasa_age['mean_T_K'], nasa_age['alpha'], c='gold', marker='*', s=120,
           edgecolor='black', linewidth=0.5, label=f'NASA (n={len(nasa_age)})', alpha=0.7)

ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
ax.axhline(1.0, color='gray', linestyle=':', alpha=0.5)
ax.set_xlabel('Temperature (K)')
ax.set_ylabel('Aging exponent α  (in 1−SOH = k · cycle^α)')
ax.set_title('Does the NASA-derived α(T) law replicate on Sandia?')
ax.legend(fontsize=9, loc='best')
ax.grid(alpha=0.3)

# Panel 2: Arrhenius plot (α vs 1/T)
ax = axes[1]
invT_grid = np.linspace(1/320, 1/280, 100)
ax.plot(invT_grid, alpha_nasa_pred(1/invT_grid), 'k--', lw=2.5, label='NASA law (Phase 6)')

for chem, sub in res.groupby("chem"):
    ax.scatter(1/sub["T_K_nominal"], sub["alpha"],
               c=chem_colors.get(chem,"gray"), marker=chem_markers.get(chem,"o"),
               s=100, edgecolor='black', linewidth=0.5, label=f'Sandia {chem}', alpha=0.85)
ax.scatter(1/nasa_age['mean_T_K'], nasa_age['alpha'], c='gold', marker='*', s=120,
           edgecolor='black', linewidth=0.5, label='NASA', alpha=0.7)

# Sandia joint fit line
invT_grid2 = np.linspace((1/T_K).min()*0.97, (1/T_K).max()*1.03, 100)
ax.plot(invT_grid2, intercept_san + slope_san*invT_grid2, 'r:', lw=2,
        label=f'Sandia joint: α={intercept_san:.1f}+{slope_san:.0f}/T (R²={r2_sandia_law:.2f})')

ax.set_xlabel('1/T (1/K)')
ax.set_ylabel('Aging exponent α')
ax.set_title('Arrhenius space: α vs 1/T across labs and chemistries')
ax.legend(fontsize=9, loc='best')
ax.grid(alpha=0.3)

plt.suptitle('Phase 7 — Cross-Lab, Cross-Chemistry Test of α(T) Universality',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/phase7_replication.png", dpi=160, bbox_inches='tight')
print("\nSaved figures/phase7_replication.png")

# Save data
res.to_csv("phase7_alpha_fits.csv", index=False)
print("Saved phase7_alpha_fits.csv")

# ===================================================================
# VERDICT
# ===================================================================
print("\n" + "="*70)
print("PHASE 7 — VERDICT")
print("="*70)

# Compare slopes
ratio = slope_san / -2740
print(f"NASA slope:   −2740 (1/T coefficient)")
print(f"Sandia slope: {slope_san:.0f}")
print(f"Sandia/NASA ratio: {ratio:.2f}  (1.0 = identical law)")

if abs(ratio - 1.0) < 0.5 and r2_sandia_law > 0.3:
    verdict = "α(T) LAW REPLICATES — chemistry-agnostic universal aging shape"
elif slope_san < 0 and r2_sandia_law > 0.3:
    verdict = "α(T) DIRECTION REPLICATES — α decreases with 1/T in both labs, but slopes differ"
elif slope_san < 0:
    verdict = "DIRECTIONAL AGREEMENT ONLY — weak"
else:
    verdict = "α(T) DOES NOT REPLICATE — opposite trend in Sandia"

print(f"\n>>> {verdict} <<<\n")

with open("phase7_results.txt", "w") as f:
    f.write(f"PHASE 7 — REPLICATION OF α(T) ON SANDIA DATA\n")
    f.write("="*50 + "\n\n")
    f.write(f"NASA-fit law (Phase 6): α = 10.63 − 2740/T  R²=0.69 (n=19)\n")
    f.write(f"Sandia-fit law (Phase 7): α = {intercept_san:.2f} + {slope_san:.0f}/T  R²={r2_sandia_law:.3f} (n={len(res)})\n")
    f.write(f"Slope ratio: {ratio:.2f}\n\n")
    f.write(f"R² of NASA law applied to Sandia: {r2(alpha_obs, alpha_nasa_pred(T_K)):.3f}\n\n")
    f.write(f"VERDICT: {verdict}\n")
