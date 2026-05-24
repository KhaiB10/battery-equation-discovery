"""
Phase 5 — The Universal Truth Hunt
====================================
Phase 4 proved capacity (Ah) and current (A) are NOT universal quantities.
Cell size and chemistry confound any direct comparison.

Phase 5 reformulates the problem in dimensionless form, the way every real
physical law is structured:

    capacity_fraction = f( C-rate, E_a / k_B*T )

Where:
    capacity_fraction = C(T, I) / C_cycle1   (0..1, scale-free)
    C-rate            = I / C_cycle1         (rate, scale-free)
    1/T_K             = the Arrhenius variable (Kelvin-scale)

If a law exists, it should be writable in these variables and hold across
labs and chemistries.

We test in this order:
    (5A) Baseline analytic forms
    (5B) PySR symbolic regression on the joint NASA+Sandia dimensionless data
    (5C) Cross-lab holdout: fit on NASA, predict Sandia and vice versa
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


# ---------- Build dimensionless dataset ----------
print("Building dimensionless dataset...")

nasa = pd.read_csv("data/nasa_discharges_v2.csv").rename(
    columns={'ambient_T_C': 'T_C', 'measured_I_A': 'I_A',
             'battery_id': 'cell_id', 'capacity_Ah': 'cap_Ah'})
nasa['source'] = 'NASA'

sandia = pd.read_csv("data/sandia_discharges.csv").rename(columns={'capacity_Ah': 'cap_Ah'})

# Cycle-1 capacity per cell as normalizer
def add_dimensionless(df):
    df = df.sort_values(['cell_id', 'cycle']).copy()
    # Capacity at cycle 1 = first valid cycle per cell (use mean of cycles 1-3 for stability)
    first3 = df.groupby('cell_id').apply(
        lambda g: g.nsmallest(3, 'cycle')['cap_Ah'].mean()
    ).rename('C_cycle1').reset_index()
    df = df.merge(first3, on='cell_id')
    df['cap_frac'] = df['cap_Ah'] / df['C_cycle1']
    df['C_rate'] = df['I_A'] / df['C_cycle1']
    df['T_K'] = df['T_C'] + 273.15
    df['inv_T'] = 1.0 / df['T_K']
    return df

nasa = add_dimensionless(nasa)
sandia = add_dimensionless(sandia)

# Keep only physically sensible rows
def clean(df):
    return df[(df['cap_frac'] > 0.3) & (df['cap_frac'] < 1.3) &
              (df['C_rate'] > 0.05) & (df['C_rate'] < 3.0)].copy()

nasa = clean(nasa)
sandia = clean(sandia)

print(f"NASA after clean: {len(nasa)} cycles, cells={nasa['cell_id'].nunique()}")
print(f"  C_cycle1 range: {nasa['C_cycle1'].min():.2f} - {nasa['C_cycle1'].max():.2f} Ah")
print(f"  cap_frac range: {nasa['cap_frac'].min():.2f} - {nasa['cap_frac'].max():.2f}")
print(f"  C_rate range:   {nasa['C_rate'].min():.2f} - {nasa['C_rate'].max():.2f}")
print(f"Sandia after clean: {len(sandia)} cycles, cells={sandia['cell_id'].nunique()}")
print(f"  C_cycle1: {sandia['C_cycle1'].iloc[0]:.2f} Ah")
print(f"  cap_frac range: {sandia['cap_frac'].min():.2f} - {sandia['cap_frac'].max():.2f}")
print(f"  C_rate range:   {sandia['C_rate'].min():.2f} - {sandia['C_rate'].max():.2f}")

both = pd.concat([nasa[['source','cell_id','C_rate','T_K','inv_T','cap_frac']],
                  sandia[['source','cell_id','C_rate','T_K','inv_T','cap_frac']]],
                 ignore_index=True)
print(f"\nJoint dataset: {len(both)} rows")

# Save the dimensionless dataset
both.to_csv("data/dimensionless_joint.csv", index=False)


# ---------- Baseline analytic forms ----------
def r2(y, yp):
    return 1 - np.var(y - yp) / np.var(y)

def fit_and_eval(form_name, model_fn, X_train, y_train, X_test, y_test, **kwargs):
    popt, _ = curve_fit(model_fn, X_train, y_train, maxfev=20000, **kwargs)
    y_pred_train = model_fn(X_train, *popt)
    y_pred_test = model_fn(X_test, *popt)
    return popt, r2(y_train, y_pred_train), r2(y_test, y_pred_test)


def linear_arrh(X, a, b, c):
    Cr, invT = X
    return a + b*Cr + c*invT

def peukert_like(X, K, k):
    Cr, _ = X
    return K * Cr**(-k)

def sqrt_form(X, p, c):
    """The Phase 2e form, rewritten in dimensionless space"""
    Cr, invT = X
    T_K = 1.0/invT
    arg = T_K - (Cr * 100)**p  # scale C-rate to match T_K magnitude
    arg = np.where(arg > 0, arg, 1e-9)
    return (np.sqrt(arg) + c) / 20  # rough normalization

forms = {
    "Linear (a + b·C-rate + c/T)": linear_arrh,
    "Peukert-like (K·C-rate^-k)":  peukert_like,
    "Sqrt form (Phase 2e)":         sqrt_form,
}

print("\n" + "="*70)
print("(5A) Baseline analytic forms — joint fit, then cross-lab holdout")
print("="*70)

# Cross-lab evaluations
print("\n--- Train on NASA, test on Sandia ---")
results_5a = []
X_nasa = (nasa['C_rate'].values, nasa['inv_T'].values)
y_nasa = nasa['cap_frac'].values
X_san  = (sandia['C_rate'].values, sandia['inv_T'].values)
y_san  = sandia['cap_frac'].values

for name, fn in forms.items():
    try:
        popt, r2_in, r2_out = fit_and_eval(name, fn, X_nasa, y_nasa, X_san, y_san,
                                            p0=[0.9, -0.05, 100.0][:fn.__code__.co_argcount-1])
        print(f"  {name:38s}  in-NASA R²={r2_in:+.3f}  held-out Sandia R²={r2_out:+.3f}")
        results_5a.append((name, "NASA->Sandia", r2_in, r2_out, popt))
    except Exception as e:
        print(f"  {name}: failed ({e})")

print("\n--- Train on Sandia, test on NASA ---")
for name, fn in forms.items():
    try:
        popt, r2_in, r2_out = fit_and_eval(name, fn, X_san, y_san, X_nasa, y_nasa,
                                            p0=[0.9, -0.05, 100.0][:fn.__code__.co_argcount-1])
        print(f"  {name:38s}  in-Sandia R²={r2_in:+.3f}  held-out NASA R²={r2_out:+.3f}")
        results_5a.append((name, "Sandia->NASA", r2_in, r2_out, popt))
    except Exception as e:
        print(f"  {name}: failed ({e})")

print("\n--- Joint fit on both, evaluate per-source ---")
X_both = (both['C_rate'].values, both['inv_T'].values)
y_both = both['cap_frac'].values
joint_results = []
for name, fn in forms.items():
    try:
        popt, _ = curve_fit(fn, X_both, y_both, maxfev=20000,
                            p0=[0.9, -0.05, 100.0][:fn.__code__.co_argcount-1])
        yp = fn(X_both, *popt)
        r2_joint = r2(y_both, yp)
        yp_n = fn(X_nasa, *popt); r2_n = r2(y_nasa, yp_n)
        yp_s = fn(X_san, *popt);  r2_s = r2(y_san, yp_s)
        print(f"  {name:38s}  joint R²={r2_joint:+.3f}  NASA={r2_n:+.3f}  Sandia={r2_s:+.3f}")
        joint_results.append((name, popt, r2_joint, r2_n, r2_s))
    except Exception as e:
        print(f"  {name}: failed ({e})")

# ---------- PySR symbolic regression ----------
print("\n" + "="*70)
print("(5B) PySR — searching dimensionless space")
print("="*70)

try:
    from pysr import PySRRegressor

    X_pysr = np.column_stack([both['C_rate'].values, both['inv_T'].values])
    y_pysr = both['cap_frac'].values

    model = PySRRegressor(
        niterations=40,
        binary_operators=["+", "-", "*", "/", "pow"],
        unary_operators=["sqrt", "exp", "log"],
        maxsize=18,
        populations=20,
        progress=False,
        random_state=42,
        verbosity=0,
        temp_equation_file=False,
    )
    model.fit(X_pysr, y_pysr, variable_names=["C_rate", "inv_T"])

    print("\nTop equations (Pareto front):")
    eqs = model.equations_
    eqs_top = eqs.nlargest(min(6, len(eqs)), 'score')
    for _, row in eqs_top.iterrows():
        print(f"  complexity={row['complexity']:2d}  loss={row['loss']:.4f}  {row['equation']}")

    best = model.get_best()
    print(f"\nBest equation: cap_frac = {best['equation']}")

    # Cross-lab eval of the best equation
    yp_n = model.predict(np.column_stack([nasa['C_rate'].values, nasa['inv_T'].values]))
    yp_s = model.predict(np.column_stack([sandia['C_rate'].values, sandia['inv_T'].values]))
    r2_n_pysr = r2(y_nasa, yp_n)
    r2_s_pysr = r2(y_san, yp_s)
    print(f"PySR best — NASA R²={r2_n_pysr:+.3f}  Sandia R²={r2_s_pysr:+.3f}")

    # Hold-one-source-out for PySR
    print("\nNow fitting PySR on NASA only, testing on Sandia (true holdout):")
    X_n_only = np.column_stack([nasa['C_rate'].values, nasa['inv_T'].values])
    model_n = PySRRegressor(
        niterations=40,
        binary_operators=["+", "-", "*", "/", "pow"],
        unary_operators=["sqrt", "exp", "log"],
        maxsize=18,
        populations=20,
        progress=False,
        random_state=42,
        verbosity=0,
        temp_equation_file=False,
    )
    model_n.fit(X_n_only, y_nasa, variable_names=["C_rate", "inv_T"])
    best_n = model_n.get_best()
    print(f"  NASA-only best: cap_frac = {best_n['equation']}")
    yp_san_holdout = model_n.predict(np.column_stack([sandia['C_rate'].values, sandia['inv_T'].values]))
    r2_holdout = r2(y_san, yp_san_holdout)
    print(f"  Held-out Sandia R² (NASA-trained): {r2_holdout:+.3f}")

except ImportError:
    print("PySR not available — skipping symbolic regression")
    r2_holdout = None

# ---------- VERDICT ----------
print("\n" + "="*70)
print("FINAL VERDICT — Phase 5")
print("="*70)

best_linear = next((r for r in results_5a if 'Linear' in r[0] and r[1] == 'NASA->Sandia'), None)
if best_linear:
    name, direction, r2_in, r2_out, popt = best_linear
    print(f"Linear-Arrhenius in dimensionless space:")
    print(f"  In-sample (NASA) R²: {r2_in:.3f}")
    print(f"  Held-out (Sandia) R²: {r2_out:.3f}")
    print(f"  Coefficients: a={popt[0]:.3f}, b(C-rate)={popt[1]:.4f}, c(1/T)={popt[2]:.1f}")

if 'r2_holdout' in dir() and r2_holdout is not None:
    print(f"\nPySR (NASA-trained → Sandia): {r2_holdout:+.3f}")
    verdict = ("CANDIDATE UNIVERSAL LAW" if r2_holdout > 0.7 else
               "PARTIAL CROSS-LAB AGREEMENT" if r2_holdout > 0.4 else
               "NO UNIVERSAL LAW — chemistry-specific parameters required")
else:
    verdict = "incomplete"

print(f"\n>>> {verdict} <<<\n")

# ---------- VISUALIZATION ----------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# Panel 1: dimensionless scatter
ax = axes[0]
for src, sub, color, marker in [('NASA', nasa, 'tab:blue', 'o'),
                                 ('Sandia', sandia, 'gold', '*')]:
    sc = ax.scatter(sub['C_rate'], sub['cap_frac'], c=sub['T_K'], cmap='coolwarm',
                    s=30 if src=='NASA' else 90, marker=marker, alpha=0.6,
                    edgecolor='black' if src=='Sandia' else 'none',
                    linewidth=0.5, label=src)
ax.set_xlabel('C-rate (= I / C_cycle1)')
ax.set_ylabel('Capacity fraction (= cap / C_cycle1)')
ax.set_title('(A) Dimensionless space — both labs')
ax.legend()
ax.grid(alpha=0.3)
plt.colorbar(sc, ax=ax, label='T (K)')

# Panel 2: NASA-fit linear predicting Sandia
ax = axes[1]
if best_linear:
    name, _, _, _, popt = best_linear
    yp_san = linear_arrh(X_san, *popt)
    ax.scatter(yp_san, y_san, s=80, marker='*', edgecolor='black', facecolor='gold')
    yp_n = linear_arrh(X_nasa, *popt)
    ax.scatter(yp_n, y_nasa, s=12, alpha=0.3, c='tab:gray', label='NASA in-sample')
    lim = [0.3, 1.2]
    ax.plot(lim, lim, 'k--', alpha=0.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('Predicted capacity fraction (NASA-fit linear)')
    ax.set_ylabel('Observed capacity fraction')
    r2_out = best_linear[3]
    ax.set_title(f'(B) NASA→Sandia in dimensionless\nHeld-out R²={r2_out:.3f}')
    ax.grid(alpha=0.3)
    ax.legend()

# Panel 3: residuals histogram
ax = axes[2]
if best_linear:
    yp_n_full = linear_arrh(X_nasa, *best_linear[4])
    yp_s_full = linear_arrh(X_san, *best_linear[4])
    ax.hist(y_nasa - yp_n_full, bins=40, alpha=0.55, label='NASA residuals', color='tab:gray')
    ax.hist(y_san - yp_s_full, bins=20, alpha=0.75, label='Sandia residuals', color='gold', edgecolor='black')
    ax.axvline(0, color='black', lw=0.7)
    ax.set_xlabel('Observed − predicted (capacity fraction)')
    ax.set_ylabel('Count')
    ax.set_title('(C) Residual distributions')
    ax.legend()
    ax.grid(alpha=0.3)

plt.suptitle('Phase 5 — Universal Truth Hunt: dimensionless cap_frac vs (C-rate, 1/T)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/phase5_universal.png", dpi=160, bbox_inches='tight')
print("Saved figures/phase5_universal.png")

# Write summary
with open("phase5_results.txt", "w") as f:
    f.write("PHASE 5 — UNIVERSAL TRUTH HUNT\n")
    f.write("==============================\n\n")
    f.write("Dimensionless variables: cap_frac = cap / C_cycle1, C-rate = I / C_cycle1\n\n")
    if best_linear:
        f.write(f"Linear-Arrhenius (a + b·C-rate + c/T):\n")
        f.write(f"  Coefficients: a={best_linear[4][0]:.3f}, b={best_linear[4][1]:.4f}, c={best_linear[4][2]:.1f}\n")
        f.write(f"  In-NASA R²: {best_linear[2]:.3f}\n")
        f.write(f"  Held-out Sandia R²: {best_linear[3]:.3f}\n\n")
    if 'r2_holdout' in dir() and r2_holdout is not None:
        f.write(f"PySR (NASA-trained) on Sandia: R²={r2_holdout:.3f}\n\n")
    f.write(f"VERDICT: {verdict}\n")

print("\nAll Phase 5 artifacts saved.")
