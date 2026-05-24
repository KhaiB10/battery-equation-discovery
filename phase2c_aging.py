"""
Phase 2c: Add cycle number to PySR inputs. Hunt for the aging term.

Now using ALL discharge cycles (not just fresh), with three features:
  - Idis: discharge current (A)
  - invTK: 1/T_K (Arrhenius variable)
  - cyc: cycle number (proxy for battery age)
"""
import numpy as np
import pandas as pd
from pysr import PySRRegressor

df = pd.read_csv("/home/user/workspace/battery_sr/data/nasa_discharges_v2.csv")

df = df[
    (df['capacity_Ah'] > 0.5) & (df['capacity_Ah'] < 2.5) &
    (df['measured_I_A'] > 0.3) &
    (df['cell_T_mean_C'] > 0) & (df['cell_T_mean_C'] < 70)
].copy()

df['T_K'] = df['cell_T_mean_C'] + 273.15
df['invT_K'] = 1.0 / df['T_K']

# Use ALL cycles now
X = df[['measured_I_A', 'invT_K', 'cycle']].values
y = df['capacity_Ah'].values

print(f"Phase 2c: hunting for aging term across ALL {len(df)} cycles")
print(f"  Idis:  {X[:,0].min():.2f} - {X[:,0].max():.2f} A")
print(f"  invTK: {X[:,1].min():.5f} - {X[:,1].max():.5f} (1/K)")
print(f"  cyc:   {X[:,2].min():.0f} - {X[:,2].max():.0f}")

model = PySRRegressor(
    niterations=100,
    binary_operators=["+", "-", "*", "/", "pow"],
    unary_operators=["log", "exp", "sqrt"],
    population_size=50,
    populations=40,
    maxsize=22,
    progress=False,
    verbosity=0,
    random_state=42,
    deterministic=True,
    parallelism="serial",
    constraints={"pow": (9, 1), "log": 9, "exp": 7, "sqrt": 9},
    elementwise_loss="loss(x, y) = (x - y)^2",
    output_directory="/home/user/workspace/battery_sr/pysr_runs",
    run_id="phase2c_aging",
)

model.fit(X, y, variable_names=["Idis", "invTK", "cyc"])

print("\nDISCOVERED EQUATIONS:")
print(model)
print("\nBEST EQUATION:")
best = model.get_best()
print(f"  Equation: {best['equation']}")
print(f"  Loss: {best['loss']:.6f}")
print(f"  Complexity: {best['complexity']}")
print(f"  Sympy: {best['sympy_format']}")

print("\nFull Pareto front:")
pareto = pd.DataFrame(model.equations_)[['complexity','loss','equation']]
print(pareto.to_string(index=False))
pareto.to_csv("/home/user/workspace/battery_sr/phase2c_pareto.csv", index=False)
