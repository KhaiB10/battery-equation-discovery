"""
Phase 2b: Feed PySR the Arrhenius-transformed variable (1/T_Kelvin) and see
if it finds a simpler, better equation.

Hypothesis: ion mobility in batteries follows Arrhenius:
    rate ~ exp(-Ea / (k * T_Kelvin))
which means capacity loss should be linear in 1/T_K.

If true, PySR should find something like:
    capacity = a * exp(-b/T_K) / I^c
or simpler.
"""
import numpy as np
import pandas as pd
from pysr import PySRRegressor

df = pd.read_csv("/home/user/workspace/battery_sr/data/nasa_discharges_v2.csv")

# QC
df = df[
    (df['capacity_Ah'] > 0.5) & (df['capacity_Ah'] < 2.5) &
    (df['measured_I_A'] > 0.3) &
    (df['cell_T_mean_C'] > 0) & (df['cell_T_mean_C'] < 70)
].copy()
df['cycle_frac'] = df.groupby('battery_id')['cycle'].transform(lambda x: x.rank() / x.max())
df_fresh = df[df['cycle_frac'] <= 0.20].copy()

# Convert Celsius to Kelvin, then to inverse Kelvin (the Arrhenius variable)
df_fresh['T_K'] = df_fresh['cell_T_mean_C'] + 273.15
df_fresh['invT_K'] = 1.0 / df_fresh['T_K']

# Inputs: discharge current and INVERSE absolute temperature
X = df_fresh[['measured_I_A', 'invT_K']].values
y = df_fresh['capacity_Ah'].values

print(f"Running PySR with Arrhenius-transformed temperature...")
print(f"  N samples: {len(X)}")
print(f"  Idis range: {X[:,0].min():.2f} - {X[:,0].max():.2f} A")
print(f"  invT_K range: {X[:,1].min():.5f} - {X[:,1].max():.5f} (1/K)")
print(f"    corresponds to T = {1/X[:,1].max()-273.15:.1f}C to {1/X[:,1].min()-273.15:.1f}C")

model = PySRRegressor(
    niterations=80,
    binary_operators=["+", "-", "*", "/", "pow"],
    unary_operators=["log", "exp", "sqrt"],
    population_size=40,
    populations=30,
    maxsize=20,
    progress=False,
    verbosity=0,
    random_state=42,
    deterministic=True,
    parallelism="serial",
    constraints={"pow": (9, 1)},
    elementwise_loss="loss(x, y) = (x - y)^2",
    output_directory="/home/user/workspace/battery_sr/pysr_runs",
    run_id="phase2b_arrhenius",
)

model.fit(X, y, variable_names=["Idis", "invTK"])

print("\n" + "="*70)
print("DISCOVERED EQUATIONS (Arrhenius variable):")
print("="*70)
print(model)

print("\n" + "="*70)
print("BEST EQUATION:")
print("="*70)
best = model.get_best()
print(f"Equation: {best['equation']}")
print(f"Loss: {best['loss']:.6f}")
print(f"Complexity: {best['complexity']}")
print(f"Sympy form: {best['sympy_format']}")

# Save Pareto front
pareto = pd.DataFrame(model.equations_)[['complexity','loss','equation']]
pareto.to_csv("/home/user/workspace/battery_sr/phase2b_pareto.csv", index=False)
print(f"\nFull Pareto front:")
print(pareto.to_string(index=False))
