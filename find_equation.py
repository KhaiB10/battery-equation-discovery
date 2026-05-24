#!/usr/bin/env python3
"""
find_equation.py — Bring Your Own Battery Data (BYOD)
=====================================================
Generic CLI tool to run symbolic regression on any per-cycle battery CSV.
Pass it a CSV with columns: temperature, current, capacity. It will:
  1. Fit Peukert (capacity = C/I^k)
  2. Fit linear Arrhenius (capacity = a + b*I + c/T_K)
  3. Run PySR symbolic regression to search for novel forms
  4. Hold out one temperature group as a generalization test
  5. Print a verdict: does the discovered form actually generalize?

USAGE:
  python find_equation.py path/to/data.csv \\
    --temp-col T_C --current-col I_A --capacity-col capacity_Ah \\
    [--temp-unit C|K] [--niter 30] [--holdout 25]

Then read what comes back HONESTLY. Most equations will fail the holdout
test — that's the whole point of this tool.
"""
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def fit_peukert(I, cap):
    """C = K / I^k  -> log C = log K - k log I"""
    valid = (I > 0.05) & (cap > 0.05)
    I, cap = I[valid], cap[valid]
    logI, logC = np.log(I), np.log(cap)
    k, logK = np.polyfit(logI, logC, 1)
    k = -k
    K = np.exp(logK)
    pred = K / I**k
    r2 = 1 - np.var(cap - pred) / np.var(cap)
    return {"K": K, "k": k, "r2": r2}


def fit_arrhenius_linear(T_K, I, cap):
    """cap = a + b*I + c/T_K"""
    X = np.column_stack([np.ones_like(I), I, 1.0 / T_K])
    coef, *_ = np.linalg.lstsq(X, cap, rcond=None)
    pred = X @ coef
    r2 = 1 - np.var(cap - pred) / np.var(cap)
    return {"a": coef[0], "b": coef[1], "c": coef[2], "r2": r2, "coef": coef}


def pred_arrhenius(coef, T_K, I):
    X = np.column_stack([np.ones_like(I), I, 1.0 / T_K])
    return X @ coef


def run_pysr(T_K, I, cap, niter=30):
    """Run PySR symbolic regression. Returns best equation as a callable + string."""
    try:
        from pysr import PySRRegressor
    except ImportError:
        print("PySR not installed. Install with: pip install pysr")
        return None
    X = np.column_stack([T_K, I])
    model = PySRRegressor(
        niterations=niter,
        binary_operators=["+", "-", "*", "/", "pow"],
        unary_operators=["sqrt", "exp", "log"],
        maxsize=20,
        populations=15,
        progress=False,
        random_state=42,
        verbosity=0,
    )
    model.fit(X, cap, variable_names=["T_K", "I"])
    best = model.get_best()
    return {
        "equation": str(best["equation"]),
        "loss": float(best["loss"]),
        "complexity": int(best["complexity"]),
        "model": model,
    }


def main():
    ap = argparse.ArgumentParser(description="Generic battery equation discovery")
    ap.add_argument("csv", help="Path to CSV file with per-cycle data")
    ap.add_argument("--temp-col", default="T_C", help="Temperature column name")
    ap.add_argument("--current-col", default="I_A", help="Discharge current column name")
    ap.add_argument("--capacity-col", default="capacity_Ah", help="Capacity column name")
    ap.add_argument("--temp-unit", choices=["C", "K"], default="C", help="Temperature unit in CSV")
    ap.add_argument("--niter", type=int, default=30, help="PySR iterations (more = slower but better)")
    ap.add_argument("--holdout", type=float, default=None,
                    help="Hold out this temperature (in source unit) as test set. Skip PySR if None.")
    ap.add_argument("--no-pysr", action="store_true", help="Skip PySR symbolic regression")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    print(f"\nLoaded {len(df)} rows from {args.csv}")
    print(f"Columns: {list(df.columns)}\n")

    T = df[args.temp_col].values
    I = df[args.current_col].values
    cap = df[args.capacity_col].values

    # Filter sane discharge cycles
    valid = (I > 0.05) & (cap > 0.05)
    if not valid.all():
        print(f"Dropping {(~valid).sum()} rows where I<=0.05A or cap<=0.05Ah")
    T, I, cap = T[valid], I[valid], cap[valid]
    T_K = T + 273.15 if args.temp_unit == "C" else T.copy()

    print(f"Range: T={T.min():.1f}–{T.max():.1f}{args.temp_unit}, I={I.min():.2f}–{I.max():.2f}A, cap={cap.min():.2f}–{cap.max():.2f}Ah")
    print(f"Unique temperatures: {sorted(set(np.round(T,1)))}")
    print(f"Unique currents:    {sorted(set(np.round(I,1)))}\n")

    # Split holdout if requested
    if args.holdout is not None:
        mask_test = np.isclose(T, args.holdout, atol=1.0)
        if not mask_test.any():
            print(f"WARN: no rows match holdout T={args.holdout}, ignoring")
            mask_test = np.zeros_like(T, dtype=bool)
        train = ~mask_test
        test = mask_test
        print(f"Holdout T={args.holdout}: {test.sum()} test, {train.sum()} train\n")
    else:
        train = np.ones_like(T, dtype=bool)
        test = np.zeros_like(T, dtype=bool)

    # 1. Peukert
    print("=" * 60)
    print("MODEL 1: Peukert (1897) — capacity = K / I^k")
    print("=" * 60)
    res = fit_peukert(I[train], cap[train])
    print(f"  K = {res['K']:.3f}, k = {res['k']:.3f}")
    print(f"  In-sample R² = {res['r2']:.3f}")
    if test.any():
        pred_test = res["K"] / I[test] ** res["k"]
        r2_test = 1 - np.var(cap[test] - pred_test) / np.var(cap[test])
        print(f"  Held-out R²  = {r2_test:.3f}")

    # 2. Arrhenius linear
    print("\n" + "=" * 60)
    print("MODEL 2: Linear Arrhenius — capacity = a + b·I + c/T_K")
    print("=" * 60)
    res2 = fit_arrhenius_linear(T_K[train], I[train], cap[train])
    print(f"  a = {res2['a']:.3f}, b = {res2['b']:.4f}, c = {res2['c']:.1f}")
    print(f"  In-sample R² = {res2['r2']:.3f}")
    if test.any():
        pred_test = pred_arrhenius(res2["coef"], T_K[test], I[test])
        r2_test = 1 - np.var(cap[test] - pred_test) / np.var(cap[test])
        print(f"  Held-out R²  = {r2_test:.3f}")

    # 3. PySR
    if not args.no_pysr:
        print("\n" + "=" * 60)
        print(f"MODEL 3: PySR symbolic regression (niter={args.niter})")
        print("=" * 60)
        print("  Searching... (this may take 1–5 minutes)")
        res3 = run_pysr(T_K[train], I[train], cap[train], niter=args.niter)
        if res3:
            print(f"  Best equation: capacity = {res3['equation']}")
            print(f"  Loss = {res3['loss']:.4f}, complexity = {res3['complexity']}")
            if test.any():
                X_test = np.column_stack([T_K[test], I[test]])
                pred_test = res3["model"].predict(X_test)
                r2_test = 1 - np.var(cap[test] - pred_test) / np.var(cap[test])
                print(f"  Held-out R² = {r2_test:.3f}")
        else:
            print("  PySR skipped (not installed).")
    else:
        print("\n(PySR skipped per --no-pysr flag)")

    # Verdict
    print("\n" + "=" * 60)
    print("HONEST VERDICT")
    print("=" * 60)
    if test.any():
        print("If any held-out R² above is < 0.5, your equation does NOT")
        print("generalize beyond the data it was fit on. That is the most")
        print("common result in symbolic regression — and the most useful")
        print("knowledge you can publish.")
    else:
        print("No holdout set provided — pass --holdout <T_value> to run")
        print("the only test that actually matters: out-of-sample prediction.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    sys.exit(main() or 0)
