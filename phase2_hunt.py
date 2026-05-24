"""
Phase 2: Hunt for the missing temperature term in Peukert's law.

Peukert (1897): capacity = C0 * I^(1-k)  — no temperature term

We give PySR: I (current), T (cell temp during discharge), cycle (aging)
We let it find: capacity = f(I, T, cycle)

We use only the EARLY cycles (first 20%) of each battery to focus on the
fresh-battery behavior first, isolating I and T effects from aging.
"""
import numpy as np
import pandas as pd
from pysr import PySRRegressor

df = pd.read_csv("/home/user/workspace/battery_sr/data/nasa_discharges_v2.csv")
print(f"Total rows: {len(df)}")

# Use only fresh-battery cycles (first 20% of each battery's life) for cleaner fit
df['cycle_frac'] = df.groupby('battery_id')['cycle'].transform(lambda x: x.rank() / x.max())
df_fresh = df[df['cycle_frac'] <= 0.20].copy()
print(f"Fresh-battery rows (first 20% of cycles): {len(df_fresh)}")

# Filter out obvious bad rows
df_fresh = df_fresh[
    (df_fresh['capacity_Ah'] > 0.5) & 
    (df_fresh['capacity_Ah'] < 2.5) &
    (df_fresh['measured_I_A'] > 0.3) &
    (df_fresh['cell_T_mean_C'] > 0) &
    (df_fresh['cell_T_mean_C'] < 70)
].copy()
print(f"After QC: {len(df_fresh)}")

# Show distribution
print("\nCondition distribution:")
print(df_fresh.groupby(['ambient_T_C', 'nominal_I_A']).agg(
    n=('cycle','count'),
    cap_mean=('capacity_Ah','mean'),
    T_cell=('cell_T_mean_C', 'mean'),
).round(2))

# Inputs: discharge current (A), cell mean temperature (C)
X = df_fresh[['measured_I_A', 'cell_T_mean_C']].values
y = df_fresh['capacity_Ah'].values

print(f"\nFitting PySR on {len(X)} samples...")
print(f"  I range:  {X[:,0].min():.2f} - {X[:,0].max():.2f} A")
print(f"  T range:  {X[:,1].min():.1f} - {X[:,1].max():.1f} C")
print(f"  Cap range: {y.min():.2f} - {y.max():.2f} Ah")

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
    constraints={"pow": (9, 1)},  # exponents must be simple (constants/single vars)
    elementwise_loss="loss(x, y) = (x - y)^2",
    output_directory="/home/user/workspace/battery_sr/pysr_runs",
    run_id="phase2_fresh",
)

model.fit(X, y, variable_names=["Idis", "Tcell"])

print("\n" + "="*70)
print("DISCOVERED EQUATIONS:")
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

# Save the full Pareto front
pareto = pd.DataFrame(model.equations_)
pareto.to_csv("/home/user/workspace/battery_sr/phase2_pareto.csv", index=False)
print(f"\nSaved Pareto front to phase2_pareto.csv")
print(f"Trained model state in pysr_runs/phase2_fresh/")
