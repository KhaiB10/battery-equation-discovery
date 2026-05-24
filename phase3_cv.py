"""
Phase 3: Leave-one-condition-out cross-validation.

If our discovered √(T_K - I^p) form is real physics, it should EXTRAPOLATE
to temperatures it never saw during fitting. We test by:

  Fit on {4°C, 24°C}      → predict 43°C  (extrapolating to HOT)
  Fit on {4°C, 43°C}      → predict 24°C  (interpolating)
  Fit on {24°C, 43°C}     → predict 4°C   (extrapolating to COLD)

This is a strong test — if R² collapses on held-out conditions, the equation
was memorizing dataset quirks. If R² stays high, the physics is genuine.

We compare 4 candidate models head-to-head:
  - Peukert (T-blind, our baseline)
  - Linear 1/T_K + I (the Arrhenius-ish form)
  - PySR novel √(T_K - I^p)
  - Exponential Arrhenius A·exp(-Ea/T_K)/I^c
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("/home/user/workspace/battery_sr/data/nasa_discharges_v2.csv")
df = df[
    (df['capacity_Ah'] > 0.5) & (df['capacity_Ah'] < 2.5) &
    (df['measured_I_A'] > 0.3) &
    (df['cell_T_mean_C'] > 0) & (df['cell_T_mean_C'] < 70)
].copy()
df['cycle_frac'] = df.groupby('battery_id')['cycle'].transform(lambda x: x.rank() / x.max())
df['T_K'] = df['cell_T_mean_C'] + 273.15
df['invT_K'] = 1.0 / df['T_K']
df_fr = df[df['cycle_frac'] <= 0.20].copy()

# Models
def peukert(I, a, b): return a * I**b
def lin_arr(X, a, b, c):
    I_, invT_ = X; return a + b*invT_ + c*I_
def pysr_sqrt(X, p_exp, off, scale):
    I_, TK_ = X
    arg = TK_ - I_**p_exp
    arg = np.clip(arg, 0.01, None)
    return scale * np.sqrt(arg) + off
def exp_arr(X, A, EakB, c):
    I_, invT_ = X; return A * np.exp(-EakB * invT_) / (I_**c)

def r2(y, p): return 1 - np.var(y - p) / np.var(y)

def fit_and_predict(model_name, train_df, test_df):
    I_tr, TK_tr, invT_tr, y_tr = (train_df['measured_I_A'].values, train_df['T_K'].values,
                                    train_df['invT_K'].values, train_df['capacity_Ah'].values)
    I_te, TK_te, invT_te, y_te = (test_df['measured_I_A'].values, test_df['T_K'].values,
                                    test_df['invT_K'].values, test_df['capacity_Ah'].values)
    try:
        if model_name == "Peukert":
            p, _ = curve_fit(peukert, I_tr, y_tr, p0=[2, -0.1])
            pred_tr = peukert(I_tr, *p); pred_te = peukert(I_te, *p)
        elif model_name == "Lin Arrhenius":
            p, _ = curve_fit(lin_arr, (I_tr, invT_tr), y_tr, p0=[11.7, -2853, -0.28])
            pred_tr = lin_arr((I_tr, invT_tr), *p); pred_te = lin_arr((I_te, invT_te), *p)
        elif model_name == "PySR sqrt":
            p, _ = curve_fit(pysr_sqrt, (I_tr, TK_tr), y_tr, p0=[2.36, -15.49, 1.0], maxfev=10000)
            pred_tr = pysr_sqrt((I_tr, TK_tr), *p); pred_te = pysr_sqrt((I_te, TK_te), *p)
        elif model_name == "Exp Arrhenius":
            p, _ = curve_fit(exp_arr, (I_tr, invT_tr), y_tr, p0=[10, 500, 0.1], maxfev=10000)
            pred_tr = exp_arr((I_tr, invT_tr), *p); pred_te = exp_arr((I_te, invT_te), *p)
        return r2(y_tr, pred_tr), r2(y_te, pred_te), p
    except Exception as e:
        return np.nan, np.nan, None

# Three CV splits — leave one ambient temperature out
splits = [
    ("Hold out 43°C (extrap HOT)",  [4, 24], [43]),
    ("Hold out 24°C (interpolate)", [4, 43], [24]),
    ("Hold out 4°C  (extrap COLD)", [24, 43], [4]),
]

models = ["Peukert", "Lin Arrhenius", "PySR sqrt", "Exp Arrhenius"]

print("\n" + "="*90)
print("LEAVE-ONE-TEMPERATURE-OUT CROSS-VALIDATION")
print("="*90)
print(f"{'Split':<32} {'Model':<16} {'R²_train':>10} {'R²_held-out':>14}")
print("-"*90)

results_all = []
for split_name, train_temps, test_temps in splits:
    train_df = df_fr[df_fr['ambient_T_C'].isin(train_temps)]
    test_df  = df_fr[df_fr['ambient_T_C'].isin(test_temps)]
    print(f"  TRAIN: {train_temps} (n={len(train_df)})  TEST: {test_temps} (n={len(test_df)})")
    for m in models:
        r2_tr, r2_te, params = fit_and_predict(m, train_df, test_df)
        print(f"{split_name:<32} {m:<16} {r2_tr:>10.4f} {r2_te:>14.4f}")
        results_all.append({'split': split_name, 'model': m, 'r2_train': r2_tr, 'r2_test': r2_te,
                            'n_train': len(train_df), 'n_test': len(test_df)})
    print("-"*90)

res = pd.DataFrame(results_all)
res.to_csv("/home/user/workspace/battery_sr/phase3_cv_results.csv", index=False)

# === Make the plot — group bar chart ===
fig, ax = plt.subplots(figsize=(12, 6))

split_labels = [s[0] for s in splits]
x = np.arange(len(split_labels))
width = 0.20
colors = {'Peukert': '#888888', 'Lin Arrhenius': '#01696F', 'PySR sqrt': '#FFC553', 'Exp Arrhenius': '#A84B2F'}

for i, m in enumerate(models):
    r2_test_vals = [res[(res['split']==s) & (res['model']==m)]['r2_test'].iloc[0] for s in split_labels]
    bars = ax.bar(x + (i-1.5)*width, r2_test_vals, width, label=m, color=colors[m], edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, r2_test_vals):
        h = bar.get_height()
        y_pos = h + 0.02 if h > 0 else 0.02
        ax.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{val:.2f}' if not np.isnan(val) else 'fail',
                ha='center', va='bottom', fontsize=9, fontweight='bold' if m == "PySR sqrt" else 'normal')

ax.axhline(0, color='black', lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels(split_labels, fontsize=10)
ax.set_ylabel('R² on held-out temperature', fontsize=11)
ax.set_title('Leave-one-temperature-out cross-validation\n(How well does each model EXTRAPOLATE to a temperature it never saw?)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=10, loc='upper right', framealpha=0.95)
ax.grid(alpha=0.25, axis='y')
ax.set_ylim(-1.5, 1.1)

plt.tight_layout()
plt.savefig('/home/user/workspace/battery_sr/phase3_cv.png', dpi=140, bbox_inches='tight')
print("\nSaved phase3_cv.png")
