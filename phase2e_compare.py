"""
Final head-to-head: Arrhenius vs Eyring vs PySR's novel sqrt form.

All fit to fresh-battery data, fixed at I = 2A (most data) for visualization.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

df = pd.read_csv("/home/user/workspace/battery_sr/data/nasa_discharges_v2.csv")
df = df[
    (df['capacity_Ah'] > 0.5) & (df['capacity_Ah'] < 2.5) &
    (df['measured_I_A'] > 0.3) &
    (df['cell_T_mean_C'] > 0) & (df['cell_T_mean_C'] < 70)
].copy()
df['T_K'] = df['cell_T_mean_C'] + 273.15
df['cycle_frac'] = df.groupby('battery_id')['cycle'].transform(lambda x: x.rank() / x.max())
df_fr = df[df['cycle_frac'] <= 0.20].copy()

I = df_fr['measured_I_A'].values
TK = df_fr['T_K'].values
y = df_fr['capacity_Ah'].values

def r2(y, p): return 1 - np.var(y - p) / np.var(y)
def rmse(y, p): return np.sqrt(np.mean((y - p)**2))

# 1. Arrhenius: cap = A * exp(-Ea/(k_B T_K)) / I^c
def arrhenius(X, A, EakB, c):
    I_, TK_ = X; return A * np.exp(-EakB/TK_) / (I_**c)
p_a, _ = curve_fit(arrhenius, (I, TK), y, p0=[10, 500, 0.1], maxfev=10000)
pred_a = arrhenius((I, TK), *p_a)

# 2. Eyring: cap = (T_K / B) * exp(-dG/(k_B T_K)) / I^c
def eyring(X, B, dGkB, c):
    I_, TK_ = X; return (TK_ / B) * np.exp(-dGkB/TK_) / (I_**c)
p_e, _ = curve_fit(eyring, (I, TK), y, p0=[300, 1000, 0.1], maxfev=10000)
pred_e = eyring((I, TK), *p_e)

# 3. PySR's novel sqrt form
def pysr_sqrt(X, p_exp, off):
    I_, TK_ = X
    arg = TK_ - I_**p_exp
    arg = np.clip(arg, 0, None)  # guard for sqrt
    return np.sqrt(arg) + off
p_s, _ = curve_fit(pysr_sqrt, (I, TK), y, p0=[2.36, -15.49], maxfev=10000)
pred_s = pysr_sqrt((I, TK), *p_s)

# 4. Pure additive linear-in-(1/T_K) (best known so far)
def lin(X, a, b, c):
    I_, TK_ = X; return a + b/TK_ + c*I_
p_l, _ = curve_fit(lin, (I, TK), y, p0=[11.7, -2853, -0.28])
pred_l = lin((I, TK), *p_l)

results = [
    ("Arrhenius: A·exp(-Ea/T_K)/I^c",    pred_a, p_a, 3),
    ("Eyring: (T_K/B)·exp(-dG/T_K)/I^c", pred_e, p_e, 3),
    ("PySR novel: √(T_K - I^p) + const",  pred_s, p_s, 2),
    ("Linear: a + b/T_K + c·I",          pred_l, p_l, 3),
]

print(f"\n{'Model':<40} {'RMSE':>8} {'R²':>7} {'Params':>40} {'#':>3}")
print("-"*110)
for name, pred, p, n in results:
    pstr = "(" + ", ".join(f"{x:.3g}" for x in p) + ")"
    print(f"{name:<40} {rmse(y,pred):>8.4f} {r2(y,pred):>7.4f} {pstr[-40:]:>40} {n:>3}")

# === Visualize all 4 models predicted vs actual ===
fig, axes = plt.subplots(2, 2, figsize=(13, 11))

for ax, (name, pred, p, n) in zip(axes.flatten(), results):
    ax.scatter(y, pred, alpha=0.5, s=14, color='#01696F', edgecolor='white', linewidth=0.3)
    ax.plot([0.5, 2.5], [0.5, 2.5], 'k--', lw=1)
    ax.set_xlim(0.5, 2.5); ax.set_ylim(0.5, 2.5)
    ax.set_xlabel('Actual capacity (Ah)')
    ax.set_ylabel('Predicted capacity (Ah)')
    r2_v = r2(y, pred)
    ax.set_title(f'{name}\nR² = {r2_v:.4f}, {n} params', fontsize=11, fontweight='bold')
    ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig('/home/user/workspace/battery_sr/phase2e_compare.png', dpi=140, bbox_inches='tight')
print("\nSaved phase2e_compare.png")
