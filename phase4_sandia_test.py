"""
Phase 4 — Make-or-Break Cross-Lab Test
=======================================
The Phase 3 cross-validation collapsed on NASA's own data because temperatures
were confounded with cell identity. Phase 4 is the cleaner test:

Can the form  capacity = sqrt(T_K - I^p) + c  ,
  discovered from NASA-only,
  predict Sandia NMC at 35°C?

Two evaluations:
  (A) Fit on NASA → predict Sandia. R² >0.5 = form generalizes.
  (B) Refit p,c on Sandia. Compare to NASA-derived values.
      If similar -> the FORM and the CONSTANTS travel.
      If different -> the FORM travels, the CONSTANTS are lab-specific.
      If form itself fails -> we publish the negative result honestly.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# ----- load both datasets -----
nasa = pd.read_csv("data/nasa_discharges_v2.csv")
nasa = nasa.rename(columns={'ambient_T_C':'T_C','measured_I_A':'I_A'})
nasa['T_K'] = nasa['T_C'] + 273.15
nasa['source'] = 'NASA'

sandia = pd.read_csv("data/sandia_discharges.csv")
sandia['T_K'] = sandia['T_C'] + 273.15

print(f"NASA: {len(nasa)} cycles, T_C in {sorted(nasa['T_C'].unique())}, I_A in {sorted(nasa['I_A'].round(1).unique())}")
print(f"Sandia: {len(sandia)} cycles, T_C={sandia['T_C'].iloc[0]}, I_A in {sorted(sandia['I_A'].round(1).unique())}")

# Sanity: scale Sandia 2.5Ah → match NASA 2A absolute scale? No, keep raw — Sandia 18650 NMC has ~3Ah nominal.
# This is a chemistry mismatch (NASA 18650 ~2Ah LCO/NMC vs Sandia 18650 NMC ~3Ah). We test FORM, not absolute fit.

# ----- the form to test -----
def f(X, p, c):
    T_K, I = X
    arg = T_K - I**p
    arg = np.where(arg > 0, arg, 1e-9)
    return np.sqrt(arg) + c

# ----- (A) Fit on NASA, predict Sandia -----
print("\n=== (A) Fit on NASA → predict Sandia ===")
X_nasa = (nasa['T_K'].values, nasa['I_A'].values)
y_nasa = nasa['capacity_Ah'].values
popt_nasa, _ = curve_fit(f, X_nasa, y_nasa, p0=[2.0, -15.0], maxfev=10000)
p_nasa, c_nasa = popt_nasa
print(f"NASA-fit params: p={p_nasa:.3f}, c={c_nasa:.3f}")

y_nasa_pred = f(X_nasa, *popt_nasa)
r2_in_nasa = 1 - np.var(y_nasa - y_nasa_pred) / np.var(y_nasa)
print(f"In-sample R² on NASA: {r2_in_nasa:.3f}")

X_sandia = (sandia['T_K'].values, sandia['I_A'].values)
y_sandia = sandia['capacity_Ah'].values
y_sandia_pred = f(X_sandia, *popt_nasa)
r2_sandia_from_nasa = 1 - np.var(y_sandia - y_sandia_pred) / np.var(y_sandia)
rmse_sandia = np.sqrt(np.mean((y_sandia - y_sandia_pred)**2))
print(f"Held-out R² on Sandia: {r2_sandia_from_nasa:.3f}")
print(f"Held-out RMSE on Sandia: {rmse_sandia:.3f} Ah")
print(f"Sandia observed mean: {y_sandia.mean():.3f} Ah, predicted mean: {y_sandia_pred.mean():.3f} Ah")

# ----- (B) Refit on Sandia, compare params -----
print("\n=== (B) Refit on Sandia alone ===")
try:
    popt_sandia, _ = curve_fit(f, X_sandia, y_sandia, p0=[2.0, -15.0], maxfev=10000)
    p_sandia, c_sandia = popt_sandia
    print(f"Sandia-fit params: p={p_sandia:.3f}, c={c_sandia:.3f}")
    y_sandia_refit = f(X_sandia, *popt_sandia)
    r2_sandia_self = 1 - np.var(y_sandia - y_sandia_refit) / np.var(y_sandia)
    print(f"Sandia self-fit R²: {r2_sandia_self:.3f}")
    p_diff = abs(p_sandia - p_nasa) / p_nasa * 100
    c_diff = abs(c_sandia - c_nasa) / abs(c_nasa) * 100
    print(f"Parameter shift: p {p_diff:.1f}%, c {c_diff:.1f}%")
except Exception as e:
    print(f"Refit failed: {e}")
    p_sandia, c_sandia, r2_sandia_self = None, None, None

# ----- (C) Combined fit (joint) -----
print("\n=== (C) Joint fit on NASA + Sandia ===")
both = pd.concat([nasa[['T_K','I_A','capacity_Ah']], sandia[['T_K','I_A','capacity_Ah']]])
X_both = (both['T_K'].values, both['I_A'].values)
y_both = both['capacity_Ah'].values
popt_both, _ = curve_fit(f, X_both, y_both, p0=[2.0, -15.0], maxfev=10000)
p_b, c_b = popt_both
y_both_pred = f(X_both, *popt_both)
r2_both = 1 - np.var(y_both - y_both_pred) / np.var(y_both)
print(f"Joint params: p={p_b:.3f}, c={c_b:.3f}")
print(f"Joint R²: {r2_both:.3f}")

# ----- VISUALIZATION -----
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# Panel 1: NASA fit + Sandia overlay
ax = axes[0]
colors = {4: 'tab:blue', 24: 'tab:green', 43: 'tab:red'}
for t_c, sub in nasa.groupby('T_C'):
    ax.scatter(sub['I_A'], sub['capacity_Ah'], s=18, alpha=0.35,
               c=colors.get(int(t_c), 'gray'), label=f'NASA {int(t_c)}°C')
ax.scatter(sandia['I_A'], sandia['capacity_Ah'], s=70, marker='*',
           edgecolor='black', facecolor='gold', linewidth=0.6, label='Sandia NMC 35°C', zorder=10)
# Plot predicted curves at each NASA temp + Sandia 35°C
I_grid = np.linspace(0.5, 5, 100)
for t_c, col in [(4,'tab:blue'),(24,'tab:green'),(35,'orange'),(43,'tab:red')]:
    pred = f((np.full_like(I_grid, t_c+273.15), I_grid), *popt_nasa)
    ax.plot(I_grid, pred, '--', c=col, alpha=0.55, lw=1.4)
ax.set_xlabel('Discharge current I (A)')
ax.set_ylabel('Discharge capacity (Ah)')
ax.set_title(f'(A) NASA-fit form predicting Sandia\nHeld-out R²={r2_sandia_from_nasa:.3f}')
ax.legend(fontsize=8, loc='upper right')
ax.grid(alpha=0.3)

# Panel 2: residuals on Sandia
ax = axes[1]
resid = y_sandia - y_sandia_pred
ax.scatter(y_sandia_pred, resid, s=30, c='tab:purple', alpha=0.55)
ax.axhline(0, color='black', lw=0.7)
ax.set_xlabel('Predicted capacity (Ah, NASA-fit)')
ax.set_ylabel('Sandia observed − predicted (Ah)')
ax.set_title(f'(B) Sandia residuals\nRMSE={rmse_sandia:.3f} Ah, bias={resid.mean():+.3f} Ah')
ax.grid(alpha=0.3)

# Panel 3: predicted vs observed (both datasets)
ax = axes[2]
ax.scatter(y_nasa_pred, y_nasa, s=12, alpha=0.35, c='tab:gray', label=f'NASA (in-sample R²={r2_in_nasa:.3f})')
ax.scatter(y_sandia_pred, y_sandia, s=70, marker='*', edgecolor='black',
           facecolor='gold', linewidth=0.6,
           label=f'Sandia (held-out R²={r2_sandia_from_nasa:.3f})', zorder=10)
lim = [min(y_nasa.min(), y_sandia.min())*0.95,
       max(y_nasa.max(), y_sandia.max())*1.05]
ax.plot(lim, lim, 'k--', alpha=0.6, label='y=x')
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Predicted capacity (Ah)')
ax.set_ylabel('Observed capacity (Ah)')
ax.set_title('(C) Cross-lab predicted vs observed')
ax.legend(fontsize=8, loc='upper left')
ax.grid(alpha=0.3)

plt.suptitle('Phase 4 — Make-or-Break: does √(T_K − I^p) + c travel from NASA → Sandia?',
             fontsize=13, fontweight='bold')
plt.tight_layout()
out = "figures/phase4_makeorbreak.png"
plt.savefig(out, dpi=160, bbox_inches='tight')
print(f"\nSaved {out}")

# ----- Write summary -----
verdict = "FORM_TRAVELS" if r2_sandia_from_nasa > 0.5 else (
    "FORM_OK_CONSTANTS_DIFFER" if (p_sandia and r2_sandia_self > 0.6) else "FORM_FAILS"
)
with open("phase4_results.txt", "w") as f_out:
    f_out.write(f"PHASE 4 MAKE-OR-BREAK RESULTS\n")
    f_out.write(f"================================\n\n")
    f_out.write(f"NASA-fit:    p={p_nasa:.3f}, c={c_nasa:.3f}, in-sample R²={r2_in_nasa:.3f}\n")
    f_out.write(f"Sandia held-out R² (using NASA params): {r2_sandia_from_nasa:.3f}\n")
    f_out.write(f"Sandia RMSE: {rmse_sandia:.3f} Ah\n")
    f_out.write(f"Sandia mean bias: {resid.mean():+.3f} Ah\n\n")
    if p_sandia is not None:
        f_out.write(f"Sandia-refit: p={p_sandia:.3f}, c={c_sandia:.3f}, self R²={r2_sandia_self:.3f}\n")
        f_out.write(f"Param shift: p {p_diff:.1f}%, c {c_diff:.1f}%\n\n")
    f_out.write(f"Joint fit:   p={p_b:.3f}, c={c_b:.3f}, joint R²={r2_both:.3f}\n\n")
    f_out.write(f"VERDICT: {verdict}\n")
print(f"\nVERDICT: {verdict}")
