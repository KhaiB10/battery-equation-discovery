"""
Phase 2d: Fit separate Arrhenius lines for each discharge current level.
Test whether activation energy depends on current.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy import stats
import matplotlib.pyplot as plt

df = pd.read_csv("/home/user/workspace/battery_sr/data/nasa_discharges_v2.csv")
df = df[
    (df['capacity_Ah'] > 0.5) & (df['capacity_Ah'] < 2.5) &
    (df['measured_I_A'] > 0.3) &
    (df['cell_T_mean_C'] > 0) & (df['cell_T_mean_C'] < 70)
].copy()
df['cycle_frac'] = df.groupby('battery_id')['cycle'].transform(lambda x: x.rank() / x.max())
df['T_K'] = df['cell_T_mean_C'] + 273.15
df['invT_K'] = 1.0 / df['T_K']

# Restrict to fresh-battery cycles to isolate temperature×current from aging
df_fr = df[df['cycle_frac'] <= 0.20].copy()

k_B_eV = 8.617e-5

print(f"Fitting separate Arrhenius lines per nominal current:")
print(f"{'I (A)':>6} {'N':>5} {'T_K range':<14} {'slope b':>10} {'intercept a':>12} {'Ea/k_B (K)':>12} {'Ea (eV)':>9} {'R²':>7}")
print("-"*90)

results = []
for I_nom in sorted(df_fr['nominal_I_A'].unique()):
    sub = df_fr[abs(df_fr['nominal_I_A'] - I_nom) < 0.1]
    if len(sub) < 10:
        continue
    
    invTK = sub['invT_K'].values
    cap = sub['capacity_Ah'].values
    
    # Linear fit: cap = a + b * (1/T_K)
    slope, intercept, r_val, p_val, stderr = stats.linregress(invTK, cap)
    Ea_K = -slope  # if cap = a + b/T_K with b<0, "activation-energy-like" magnitude = -b
    
    # For the exponential form cap = A * exp(-Ea/(k_B T_K)), use log-linear fit
    # log(cap) = log(A) - (Ea/k_B) * (1/T_K)
    log_cap = np.log(cap)
    log_slope, log_intercept, log_r, _, _ = stats.linregress(invTK, log_cap)
    Ea_over_kB = -log_slope  # this is the actual Arrhenius Ea/k_B in Kelvin
    Ea_eV = Ea_over_kB * k_B_eV
    
    print(f"{I_nom:>6.1f} {len(sub):>5} {sub['T_K'].min():>4.0f}-{sub['T_K'].max():>4.0f} K   "
          f"{slope:>10.0f} {intercept:>12.3f} {Ea_over_kB:>12.0f} {Ea_eV:>9.3f} {log_r**2:>7.4f}")
    
    results.append({
        'I_nom': I_nom,
        'n': len(sub),
        'lin_slope': slope, 'lin_intercept': intercept,
        'Ea_over_kB': Ea_over_kB, 'Ea_eV': Ea_eV,
        'r2': log_r**2,
    })

print("\nKey question: does activation energy Ea CHANGE with current?")
print(f"If parallel slopes → current is a SHIFT, not a modulator of Arrhenius physics.")
print(f"If diverging slopes → current modulates the activation barrier itself.")

res_df = pd.DataFrame(results)
res_df.to_csv("/home/user/workspace/battery_sr/phase2d_slopes.csv", index=False)

# === PLOTS ===
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Left: Arrhenius plot with per-current fits
ax = axes[0]
colors = {1.0: '#0066CC', 2.0: '#01696F', 4.0: '#CC3300'}
markers = {1.0: 'o', 2.0: 's', 4.0: '^'}
for I_nom in sorted(df_fr['nominal_I_A'].unique()):
    sub = df_fr[abs(df_fr['nominal_I_A'] - I_nom) < 0.1]
    if len(sub) < 10: continue
    c = colors.get(I_nom, 'gray'); m = markers.get(I_nom, 'D')
    
    ax.scatter(1000*sub['invT_K'], np.log(sub['capacity_Ah']), 
               alpha=0.5, s=25, color=c, marker=m, label=f'{I_nom}A (n={len(sub)})',
               edgecolor='white', linewidth=0.4)
    
    # Fit line
    slope, intercept, _, _, _ = stats.linregress(sub['invT_K'], np.log(sub['capacity_Ah']))
    x_plot = np.linspace(sub['invT_K'].min(), sub['invT_K'].max(), 50)
    Ea_eV = -slope * k_B_eV
    ax.plot(1000*x_plot, intercept + slope*x_plot, '-', color=c, lw=2, alpha=0.85,
            label=f'  Ea={Ea_eV:.3f} eV')

ax.set_xlabel('1000 / T_K   (1/K × 1000)', fontsize=11)
ax.set_ylabel('ln(capacity)  [Arrhenius axis]', fontsize=11)
ax.set_title('Arrhenius plot per current level\nare the slopes parallel?', fontsize=12, fontweight='bold')
ax.legend(fontsize=8, ncol=2, loc='lower left')
ax.grid(alpha=0.25)

# Right: Ea vs current — the headline chart
ax = axes[1]
I_vals = res_df['I_nom'].values
Ea_vals = res_df['Ea_eV'].values
ax.scatter(I_vals, Ea_vals, s=120, c=[colors.get(i, 'gray') for i in I_vals], 
           marker='D', edgecolor='black', zorder=3, linewidth=1.2)
for i, (Iv, Ev) in enumerate(zip(I_vals, Ea_vals)):
    ax.annotate(f'{Ev:.3f} eV', (Iv, Ev), fontsize=10, va='bottom', ha='center',
                xytext=(0, 12), textcoords='offset points', fontweight='bold')

# Trend line
if len(I_vals) >= 2:
    p = np.polyfit(I_vals, Ea_vals, 1)
    x_t = np.linspace(0.5, 4.5, 50)
    ax.plot(x_t, p[0]*x_t + p[1], 'k--', lw=1.5, 
            label=f'Linear trend: {p[0]:.4f} eV/A')

# Reference: literature Li-ion Ea range
ax.axhspan(0.2, 0.7, alpha=0.10, color='#2E8B57', label='Li-ion literature range', zorder=1)

ax.set_xlabel('Discharge current (A)', fontsize=11)
ax.set_ylabel('Activation energy Ea (eV)', fontsize=11)
ax.set_title('Does Ea depend on current?\n(if flat → independent, if sloped → coupled)', fontsize=12, fontweight='bold')
ax.set_xlim(0.3, 4.7)
ax.set_ylim(0, 0.8)
ax.legend(fontsize=9, loc='upper right', framealpha=0.95)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig('/home/user/workspace/battery_sr/phase2d_slopes.png', dpi=140, bbox_inches='tight')
print("Saved phase2d_slopes.png")
