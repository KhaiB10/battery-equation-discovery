"""
Phase 2e: Long PySR run, full freedom. Which rate-theory form emerges?
We pass T_K directly (not 1/T_K) so PySR has to discover the structure itself.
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
df['cycle_frac'] = df.groupby('battery_id')['cycle'].transform(lambda x: x.rank() / x.max())
df_fr = df[df['cycle_frac'] <= 0.20].copy()

X = df_fr[['measured_I_A', 'T_K']].values
y = df_fr['capacity_Ah'].values

print(f"Phase 2e: PySR with raw T_K and full operator freedom")
print(f"  N samples: {len(X)} (fresh-battery cycles)")
print(f"  Idis: {X[:,0].min():.2f} - {X[:,0].max():.2f} A")
print(f"  T_K:  {X[:,1].min():.1f} - {X[:,1].max():.1f} K")
print(f"  Running 150 iterations with larger population...")

model = PySRRegressor(
    niterations=150,
    binary_operators=["+", "-", "*", "/", "pow"],
    unary_operators=["log", "exp", "sqrt"],
    population_size=60,
    populations=40,
    maxsize=25,
    progress=False,
    verbosity=0,
    random_state=42,
    deterministic=True,
    parallelism="serial",
    constraints={"pow": (9, 1), "exp": 6, "log": 9, "sqrt": 9},
    nested_constraints={"exp": {"exp": 0}, "log": {"log": 0}},  # no exp(exp) or log(log)
    elementwise_loss="loss(x, y) = (x - y)^2",
    output_directory="/home/user/workspace/battery_sr/pysr_runs",
    run_id="phase2e_eyring",
)

model.fit(X, y, variable_names=["Idis", "TK"])

print("\n" + "="*70)
print("DISCOVERED EQUATIONS:")
print("="*70)
print(model)

print("\nBEST:")
b = model.get_best()
print(f"  {b['equation']}")
print(f"  Loss={b['loss']:.6f}, Complexity={b['complexity']}")
print(f"  Sympy: {b['sympy_format']}")

pareto = pd.DataFrame(model.equations_)[['complexity','loss','equation']]
print("\nFull Pareto:")
print(pareto.to_string(index=False))
pareto.to_csv("/home/user/workspace/battery_sr/phase2e_pareto.csv", index=False)
