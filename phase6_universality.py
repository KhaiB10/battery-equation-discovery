"""
Phase 6 — Where does universality actually live?
==================================================
Phase 5 showed that cap_frac = f(C-rate, 1/T) does NOT generalize across labs.
Phase 6 tests three increasingly interesting hypotheses about where the
universal structure might actually be hiding.

Direction 1 — Add cycle/age:
    cap_frac = f(C-rate, 1/T, age)
    History was the missing variable.

Direction 2 — Predict the RATE of fade, not the level:
    dCap/dCycle = f(...)
    Rates often follow universal laws when totals don't (Severson 2019).

Direction 3 — Universal aging exponent:
    1 - cap_frac = k(chemistry) * cycle^alpha
    Test if alpha is the SAME across labs, even if k differs.
    The SEI-growth √cycle law is a real published hypothesis.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


def r2(y, yp):
    return 1 - np.var(y - yp) / np.var(y)


# ---------- Load dimensionless dataset from Phase 5 ----------
print("Loading dimensionless dataset...")
both = pd.read_csv("data/dimensionless_joint.csv")

# We also need cycle number — re-derive
nasa = pd.read_csv("data/nasa_discharges_v2.csv").rename(
    columns={'ambient_T_C': 'T_C', 'measured_I_A': 'I_A',
             'battery_id': 'cell_id', 'capacity_Ah': 'cap_Ah'})
nasa['source'] = 'NASA'
sandia = pd.read_csv("data/sandia_discharges.csv").rename(columns={'capacity_Ah': 'cap_Ah'})

def enrich(df):
    df = df.sort_values(['cell_id', 'cycle']).copy()
    first3 = df.groupby('cell_id').apply(
        lambda g: g.nsmallest(3, 'cycle')['cap_Ah'].mean()
    ).rename('C_cycle1').reset_index()
    df = df.merge(first3, on='cell_id')
    df['cap_frac'] = df['cap_Ah'] / df['C_cycle1']
    df['C_rate'] = df['I_A'] / df['C_cycle1']
    df['T_K'] = df['T_C'] + 273.15
    df['inv_T'] = 1.0 / df['T_K']
    # Age normalization: cycle / max_cycle_per_cell
    max_per_cell = df.groupby('cell_id')['cycle'].max().rename('max_cycle').reset_index()
    df = df.merge(max_per_cell, on='cell_id')
    df['age_frac'] = df['cycle'] / df['max_cycle']
    df['age_abs'] = df['cycle']  # raw cycle for direction 3
    return df

nasa = enrich(nasa)
sandia = enrich(sandia)

# Reasonable physical bounds
def clean(df):
    return df[(df['cap_frac'] > 0.3) & (df['cap_frac'] < 1.3) &
              (df['C_rate'] > 0.05) & (df['C_rate'] < 3.0)].copy()
nasa = clean(nasa); sandia = clean(sandia)
print(f"NASA: {len(nasa)} cycles across {nasa['cell_id'].nunique()} cells")
print(f"Sandia: {len(sandia)} cycles across {sandia['cell_id'].nunique()} cells")


# ===================================================================
# DIRECTION 1 — Add cycle/age as the third variable
# ===================================================================
print("\n" + "="*70)
print("DIRECTION 1 — cap_frac = f(C-rate, 1/T, age_frac)")
print("="*70)

def lin3(X, a, b, c, d):
    Cr, invT, age = X
    return a + b*Cr + c*invT + d*age

X_nasa = (nasa['C_rate'].values, nasa['inv_T'].values, nasa['age_frac'].values)
y_nasa = nasa['cap_frac'].values
X_san  = (sandia['C_rate'].values, sandia['inv_T'].values, sandia['age_frac'].values)
y_san  = sandia['cap_frac'].values

popt, _ = curve_fit(lin3, X_nasa, y_nasa, p0=[1, 0, 100, -0.1], maxfev=20000)
r2_in = r2(y_nasa, lin3(X_nasa, *popt))
r2_out = r2(y_san, lin3(X_san, *popt))
print(f"  Linear (a + b·C-rate + c/T + d·age):")
print(f"    Coefficients: a={popt[0]:.3f}, b={popt[1]:.4f}, c={popt[2]:.1f}, d(age)={popt[3]:.4f}")
print(f"    In-NASA R²: {r2_in:.3f}")
print(f"    Held-out Sandia R²: {r2_out:.3f}")
d1_linear = (r2_in, r2_out, popt)

# Try with PySR for richer forms
try:
    from pysr import PySRRegressor
    Xn3 = np.column_stack([nasa['C_rate'].values, nasa['inv_T'].values, nasa['age_frac'].values])
    Xs3 = np.column_stack([sandia['C_rate'].values, sandia['inv_T'].values, sandia['age_frac'].values])
    model = PySRRegressor(
        niterations=30, binary_operators=["+","-","*","/","pow"],
        unary_operators=["sqrt","exp","log"], maxsize=20, populations=18,
        progress=False, random_state=42, verbosity=0, temp_equation_file=False,
    )
    model.fit(Xn3, y_nasa, variable_names=["C_rate","inv_T","age"])
    best = model.get_best()
    yp_s = model.predict(Xs3)
    yp_n = model.predict(Xn3)
    r2_pysr_n = r2(y_nasa, yp_n)
    r2_pysr_s = r2(y_san, yp_s)
    print(f"  PySR best: cap_frac = {best['equation']}")
    print(f"    NASA R²: {r2_pysr_n:.3f}")
    print(f"    Held-out Sandia R²: {r2_pysr_s:.3f}")
    d1_pysr = (r2_pysr_n, r2_pysr_s, str(best['equation']))
except Exception as e:
    print(f"  PySR direction 1 failed: {e}")
    d1_pysr = None


# ===================================================================
# DIRECTION 2 — Predict the RATE of capacity fade
# ===================================================================
print("\n" + "="*70)
print("DIRECTION 2 — dCap/dCycle = f(C-rate, 1/T)")
print("="*70)

def add_rate(df):
    """Compute dCap_frac/dCycle within each cell via rolling-window slope."""
    df = df.sort_values(['cell_id','cycle']).copy()
    rows = []
    for cid, g in df.groupby('cell_id'):
        g = g.sort_values('cycle').reset_index(drop=True)
        # smoothed cap to suppress noise
        g['cap_smooth'] = g['cap_frac'].rolling(5, center=True, min_periods=2).mean()
        g['dcap_dcyc'] = g['cap_smooth'].diff() / g['cycle'].diff()
        # window around each cycle
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    return out

nasa_r = add_rate(nasa)
sand_r = add_rate(sandia)
# Drop NaN and keep negative rates (fade) — positive rates are noise/recoveries
nasa_r = nasa_r[(nasa_r['dcap_dcyc'].notna()) & (nasa_r['dcap_dcyc'].abs() < 0.05)]
sand_r = sand_r[(sand_r['dcap_dcyc'].notna()) & (sand_r['dcap_dcyc'].abs() < 0.05)]
print(f"NASA rate samples: {len(nasa_r)}, mean rate: {nasa_r['dcap_dcyc'].mean()*1000:.3f} milli/cycle")
print(f"Sandia rate samples: {len(sand_r)}, mean rate: {sand_r['dcap_dcyc'].mean()*1000:.3f} milli/cycle")

X_n_rate = (nasa_r['C_rate'].values, nasa_r['inv_T'].values)
y_n_rate = nasa_r['dcap_dcyc'].values
X_s_rate = (sand_r['C_rate'].values, sand_r['inv_T'].values)
y_s_rate = sand_r['dcap_dcyc'].values

def lin2(X, a, b, c):
    Cr, invT = X
    return a + b*Cr + c*invT

popt, _ = curve_fit(lin2, X_n_rate, y_n_rate, p0=[0,0,0], maxfev=20000)
r2_rate_in = r2(y_n_rate, lin2(X_n_rate, *popt))
r2_rate_out = r2(y_s_rate, lin2(X_s_rate, *popt))
print(f"  Linear fade-rate model:")
print(f"    Coefficients: a={popt[0]:.5f}, b={popt[1]:.6f}, c={popt[2]:.4f}")
print(f"    In-NASA R²: {r2_rate_in:.3f}")
print(f"    Held-out Sandia R²: {r2_rate_out:.3f}")
d2 = (r2_rate_in, r2_rate_out, popt)


# ===================================================================
# DIRECTION 3 — Universal aging exponent (the most interesting test)
# ===================================================================
print("\n" + "="*70)
print("DIRECTION 3 — Per-cell aging law: 1 - cap_frac = k · cycle^alpha")
print("="*70)
print("If alpha is similar across cells and labs, we have a universal aging exponent.")
print("The SEI-growth literature predicts alpha ≈ 0.5 (square-root-of-time).")

def fit_aging_per_cell(df, source_name):
    """For each cell, fit (1 - cap_frac) = k * cycle^alpha and return alpha."""
    rows = []
    for cid, g in df.groupby('cell_id'):
        g = g.sort_values('cycle')
        x = g['cycle'].values
        y = 1 - g['cap_frac'].values
        # Need at least 10 points and some fade
        if len(x) < 10:
            continue
        if y.max() < 0.02:  # essentially no fade visible
            continue
        # Only use cycles where some fade exists
        mask = (x > 1) & (y > 0.001)
        if mask.sum() < 8:
            continue
        xm = x[mask]; ym = y[mask]
        try:
            # log-log fit: log(y) = log(k) + alpha * log(x)
            coef = np.polyfit(np.log(xm), np.log(ym), 1)
            alpha = coef[0]
            logk = coef[1]
            # R² in log space
            pred = coef[0]*np.log(xm) + coef[1]
            r2_cell = r2(np.log(ym), pred)
            rows.append({'cell_id': cid, 'source': source_name, 'alpha': alpha,
                         'k': np.exp(logk), 'r2': r2_cell, 'n_points': len(xm),
                         'max_fade': ym.max(),
                         'mean_C_rate': g['C_rate'].mean(),
                         'mean_T_K': g['T_K'].mean()})
        except Exception:
            continue
    return pd.DataFrame(rows)

age_nasa = fit_aging_per_cell(nasa, 'NASA')
age_san  = fit_aging_per_cell(sandia, 'Sandia')
age_all = pd.concat([age_nasa, age_san], ignore_index=True)
# Filter for decent fits
age_good = age_all[(age_all['r2'] > 0.3) & (age_all['max_fade'] > 0.02) & 
                    (age_all['alpha'] > 0.05) & (age_all['alpha'] < 3.0)].copy()
print(f"\nCells with decent aging fits: {len(age_good)} / {len(age_all)}")
print(f"\nAlpha distribution (universal aging exponent):")
print(f"  NASA cells:   alpha = {age_good[age_good['source']=='NASA']['alpha'].mean():.3f} ± {age_good[age_good['source']=='NASA']['alpha'].std():.3f}  (n={len(age_good[age_good['source']=='NASA'])})")
if (age_good['source']=='Sandia').any():
    san_sub = age_good[age_good['source']=='Sandia']
    print(f"  Sandia cells: alpha = {san_sub['alpha'].mean():.3f} ± {san_sub['alpha'].std():.3f}  (n={len(san_sub)})")
else:
    print("  Sandia: no cell had enough fade to fit (good sign — early life)")

print(f"\nLiterature SEI-growth prediction: alpha ≈ 0.5")
print(f"Calendar-aging diffusion limited: alpha ≈ 0.5")
print(f"Linear wear-out: alpha ≈ 1.0")
print(f"\nPer-cell aging fits:")
print(age_good[['cell_id','source','alpha','k','r2','max_fade','mean_C_rate','mean_T_K']].to_string(index=False))

# Save for posterity
age_good.to_csv("phase6_aging_per_cell.csv", index=False)


# ===================================================================
# VISUALIZATION — three-panel chart
# ===================================================================
fig, axes = plt.subplots(1, 3, figsize=(19, 5.7))

# Panel 1: Direction 1 — adding age
ax = axes[0]
ax.scatter(lin3(X_nasa, *d1_linear[2]), y_nasa, s=10, alpha=0.3, c='tab:gray', label=f'NASA in-sample (R²={d1_linear[0]:.2f})')
ax.scatter(lin3(X_san, *d1_linear[2]), y_san, s=80, marker='*', edgecolor='black',
           facecolor='gold', label=f'Sandia held-out (R²={d1_linear[1]:.2f})')
lim = [0.3, 1.3]
ax.plot(lim, lim, 'k--', alpha=0.4)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Predicted capacity fraction'); ax.set_ylabel('Observed capacity fraction')
ax.set_title(f'(1) Adding age axis\ncap_frac = f(C-rate, 1/T, age)')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel 2: Direction 2 — predicting rate of fade
ax = axes[1]
yp_n_r = lin2(X_n_rate, *d2[2])
yp_s_r = lin2(X_s_rate, *d2[2])
ax.scatter(yp_n_r*1000, y_n_rate*1000, s=10, alpha=0.3, c='tab:gray', label=f'NASA (R²={d2[0]:.2f})')
ax.scatter(yp_s_r*1000, y_s_rate*1000, s=80, marker='*', edgecolor='black',
           facecolor='gold', label=f'Sandia held-out (R²={d2[1]:.2f})')
lim = [min(y_n_rate.min(), y_s_rate.min())*1000*1.1, max(y_n_rate.max(), y_s_rate.max())*1000*1.1]
ax.plot(lim, lim, 'k--', alpha=0.4)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Predicted fade rate (milli/cycle)')
ax.set_ylabel('Observed fade rate (milli/cycle)')
ax.set_title('(2) Fade rate dCap/dCycle')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel 3: Direction 3 — universal aging exponent
ax = axes[2]
for src, color, marker in [('NASA','tab:blue','o'),('Sandia','gold','*')]:
    sub = age_good[age_good['source']==src]
    if len(sub):
        ax.scatter(sub['mean_T_K'], sub['alpha'], c=color, marker=marker, s=80,
                   edgecolor='black', linewidth=0.5, label=f'{src} (n={len(sub)})')
# Reference lines
ax.axhline(0.5, color='green', linestyle='--', alpha=0.6, label='SEI-growth √t prediction (α=0.5)')
ax.axhline(1.0, color='red', linestyle='--', alpha=0.6, label='Linear wear (α=1)')
ax.set_xlabel('Mean cell temperature (K)')
ax.set_ylabel('Aging exponent α (in 1−cap = k·cycle^α)')
ax.set_title('(3) Universal aging exponent test')
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_ylim(0, 2.5)

plt.suptitle('Phase 6 — Where does universality actually live?', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/phase6_universality.png", dpi=160, bbox_inches='tight')
print("\nSaved figures/phase6_universality.png")


# ===================================================================
# VERDICT
# ===================================================================
print("\n" + "="*70)
print("PHASE 6 — WHERE UNIVERSALITY LIVES (VERDICT)")
print("="*70)

verdicts = []
if d1_linear[1] > 0.5:
    verdicts.append(f"Direction 1 (add age): GENERALIZES — Sandia R²={d1_linear[1]:.2f}")
elif d1_linear[1] > 0.0:
    verdicts.append(f"Direction 1 (add age): WEAK GENERALIZATION — Sandia R²={d1_linear[1]:.2f}")
else:
    verdicts.append(f"Direction 1 (add age): FAILS — Sandia R²={d1_linear[1]:.2f}")

if d2[1] > 0.5:
    verdicts.append(f"Direction 2 (fade rate): GENERALIZES — Sandia R²={d2[1]:.2f}")
elif d2[1] > 0.0:
    verdicts.append(f"Direction 2 (fade rate): WEAK GENERALIZATION — Sandia R²={d2[1]:.2f}")
else:
    verdicts.append(f"Direction 2 (fade rate): FAILS — Sandia R²={d2[1]:.2f}")

if len(age_good[age_good['source']=='Sandia']):
    alpha_n = age_good[age_good['source']=='NASA']['alpha'].mean()
    alpha_s = age_good[age_good['source']=='Sandia']['alpha'].mean()
    pct_diff = abs(alpha_n - alpha_s)/alpha_n*100
    if pct_diff < 30:
        verdicts.append(f"Direction 3 (aging exponent): UNIVERSAL — α_NASA={alpha_n:.2f}, α_Sandia={alpha_s:.2f} ({pct_diff:.0f}% diff)")
    else:
        verdicts.append(f"Direction 3 (aging exponent): CHEMISTRY-SPECIFIC — α_NASA={alpha_n:.2f}, α_Sandia={alpha_s:.2f}")
else:
    alpha_n = age_good[age_good['source']=='NASA']['alpha'].mean()
    verdicts.append(f"Direction 3 (aging exponent): NASA α={alpha_n:.2f}, Sandia cells didn't age enough to fit")

for v in verdicts:
    print(f"  • {v}")

# Save text summary
with open("phase6_results.txt", "w") as f:
    f.write("PHASE 6 — WHERE DOES UNIVERSALITY LIVE?\n")
    f.write("="*50 + "\n\n")
    for v in verdicts:
        f.write(f"• {v}\n")
    f.write(f"\nLiterature SEI √t prediction: α ≈ 0.5\n")
    f.write(f"NASA per-cell α distribution:\n")
    f.write(age_good[age_good['source']=='NASA'][['cell_id','alpha','r2','max_fade','mean_T_K']].to_string(index=False))
    f.write("\n")

print("\nAll Phase 6 artifacts saved.")
