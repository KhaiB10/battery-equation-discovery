"""
Phase 1: Can PySR rediscover Peukert's law (1897) from synthetic data?

Peukert's law:  t = H * (C/(I*H))^k
where:
  t = discharge time (hours)
  H = reference discharge time (e.g. 20 h)
  C = rated capacity (Ah)
  I = actual discharge current (A)
  k = Peukert exponent (typically 1.1-1.3 for lead-acid)

Simplified form we'll test:  capacity_delivered = C * (I_ref / I)^(k-1)
This says: delivered capacity decreases as a power law in current.

We generate synthetic data with k=1.25, C=100 Ah, then add 2% noise.
PySR should recover a power-law structure and a coefficient near 0.25.
"""
import numpy as np
from pysr import PySRRegressor

np.random.seed(42)

# Ground truth Peukert parameters
C_RATED = 100.0   # Ah at 20-hour rate
I_REF = 5.0       # A (= C_rated / 20h)
K_TRUE = 1.25     # Peukert exponent

# Generate discharge currents across a realistic range
I_vals = np.random.uniform(2.0, 40.0, 400)

# Peukert delivered capacity (Ah) at current I
# t = (C^k) / (I^k * I_ref^(1-k))  ... rearrange:
# C_delivered = I * t = C * (I_ref/I)^(k-1)
C_delivered_true = C_RATED * (I_REF / I_vals) ** (K_TRUE - 1)

# Add 2% gaussian noise (realistic measurement noise)
noise = np.random.normal(0, 0.02, len(I_vals)) * C_delivered_true
C_delivered = C_delivered_true + noise

# Inputs to PySR: current I (we hide I_ref and C_rated; let it find structure)
X = I_vals.reshape(-1, 1)
y = C_delivered

print(f"Generated {len(X)} samples")
print(f"Current range: {I_vals.min():.1f} - {I_vals.max():.1f} A")
print(f"Delivered capacity range: {y.min():.1f} - {y.max():.1f} Ah")
print(f"Ground truth: C_delivered = {C_RATED} * ({I_REF}/I)^{K_TRUE - 1}")
print(f"              = {C_RATED * I_REF**(K_TRUE-1):.2f} * I^{-(K_TRUE-1)}")
print(f"              ≈ {C_RATED * I_REF**(K_TRUE-1):.2f} * I^{-0.25}")
print()
print("Starting PySR search...")

model = PySRRegressor(
    niterations=40,
    binary_operators=["+", "-", "*", "/", "pow"],
    unary_operators=["log", "exp", "sqrt"],
    population_size=30,
    populations=20,
    maxsize=15,
    progress=False,
    verbosity=0,
    random_state=42,
    deterministic=True,
    parallelism="serial",
    variable_names=["I"],
    elementwise_loss="loss(x, y) = (x - y)^2",
    output_directory="/home/user/workspace/battery_sr/pysr_runs",
)

model.fit(X, y)

print("\n" + "="*70)
print("DISCOVERED EQUATIONS (top 5 by complexity/loss tradeoff):")
print("="*70)
print(model)

print("\n" + "="*70)
print("BEST EQUATION:")
print("="*70)
best = model.get_best()
print(f"Equation: {best['equation']}")
print(f"Loss: {best['loss']:.6f}")
print(f"Complexity: {best['complexity']}")
print(f"\nSympy form: {best['sympy_format']}")
