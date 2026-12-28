"""Retention budget optimiser: knapsack vs 3 rules, with Monte Carlo.

Use as a library (the app calls these):
    load_customers(path)                        -> DataFrame with churn_probability
    calculate_net_benefit(df, success_rate)     -> df + customer_value, cost, net_benefit
    optimise_budget(df, budget, success_rate)   -> dict (who to target, spend, net benefit)
    compare_strategies(df, budget, success_rate)-> DataFrame, one row per strategy

Or from the command line:
    python retention_knapsack.py                      Kaggle file if found, else synthetic dummies
    python retention_knapsack.py original.csv         raw Kaggle file, baseline probabilities
    python retention_knapsack.py original.csv --dummy raw Kaggle file, dummy probabilities
    python retention_knapsack.py sample_or_final.csv  teammate's probabilities
    python retention_knapsack.py original.csv --budgets 150000 --success-rate 0.3

Required columns: customerID, MonthlyCharges, tenure, Contract, plus either
churn_probability (used as is) or the raw dataset's Churn and feature columns
(a baseline Logistic Regression then estimates churn_probability).

Functions never print and raise ValueError on bad input.
"""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import pulp
except ImportError:
    pulp = None


# ---------------- Assumptions (edit the defaults here only) ----------------
@dataclass(frozen=True)
class Assumptions:
    horizon_months: float = 12       # months of revenue kept if a churner is saved
    gross_margin: float = 0.60       # share of revenue that is profit
    contact_cost: float = 10.0       # fixed cost per targeted customer ($)
    discount_rate: float = 0.20      # retention discount on the monthly bill
    discount_months: float = 3       # paid for every targeted customer (conservative)
    success_rate: float = 0.30       # P(stays | would churn and is targeted)
    success_range: tuple = (0.15, 0.45)   # uncertainty used in Monte Carlo


DEFAULTS = Assumptions()
BUDGETS = [10_000, 25_000, 50_000]       # $ (used by the command line)
N_SIMS = 5_000
N_RANDOM = 200           # random selections averaged for the random rule
SEED = 42
RAW_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REQUIRED = ["customerID", "churn_probability", "MonthlyCharges", "tenure", "Contract"]
STRATEGIES = ["Optimiser", "Highest risk", "Highest value", "Random"]


# ---------------- Data ----------------
def baseline_probabilities(df):
    """Out-of-fold churn probabilities from Logistic Regression on the raw data.

    Returns (probabilities, metrics dict).
    """
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import brier_score_loss, roc_auc_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError as e:
        raise ImportError("Install scikit-learn:  python -m pip install scikit-learn") from e

    numeric = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    categorical = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
                   "InternetService", "OnlineSecurity", "OnlineBackup",
                   "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                   "Contract", "PaperlessBilling", "PaymentMethod"]
    missing = [c for c in numeric + categorical if c not in df.columns]
    if missing:
        raise ValueError(f"Raw dataset is missing columns: {missing}")

    X = df[numeric + categorical].copy()
    # TotalCharges is blank for brand-new customers (tenure 0): nothing billed yet
    X["TotalCharges"] = pd.to_numeric(
        X["TotalCharges"].astype(str).str.strip().replace("", "0"), errors="coerce")
    if X.isna().any().any():
        raise ValueError("Empty or invalid values in the feature columns")

    y = df["Churn"].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Churn must contain only Yes or No")

    # no class weighting or resampling: both would distort the probabilities
    model = make_pipeline(
        ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]),
        LogisticRegression(max_iter=5000),
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    p = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
    metrics = {"roc_auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
               "mean_predicted": p.mean(), "actual_churn": y.mean()}
    return p, metrics


def validate(df):
    """Check the columns every later step relies on. Returns the cleaned frame."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[REQUIRED].isna().any().any():
        raise ValueError("Empty values in required columns")
    if df["customerID"].duplicated().any():
        raise ValueError("Duplicate customerID values")
    if not df["churn_probability"].between(0, 1).all():
        raise ValueError("churn_probability must be between 0 and 1")
    if not (df["MonthlyCharges"] > 0).all():
        raise ValueError("MonthlyCharges must be positive")
    return df[REQUIRED].reset_index(drop=True)


def dummy_probabilities(n, seed=SEED):
    return np.random.default_rng(seed).beta(1.0, 2.8, n)  # mean about 0.26


def load_customers(path=None, dummy=False):
    """Load a CSV and return (DataFrame with REQUIRED columns, tag, source text, metrics).

    path=None looks for the Kaggle file, else builds synthetic customers.
    tag is "", "_dummy" or "_baseline" (used in output file names).
    """
    rng = np.random.default_rng(SEED)
    if path is None:
        for folder in (Path.cwd(), Path(__file__).resolve().parent):
            if (folder / RAW_FILE).is_file():
                path = folder / RAW_FILE
                break

    if path is None:
        n = 7043
        df = pd.DataFrame({
            "customerID": [f"DUMMY-{i:05d}" for i in range(n)],
            "MonthlyCharges": rng.uniform(18, 119, n).round(2),
            "tenure": rng.integers(0, 73, n),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n,
                                   p=[0.55, 0.21, 0.24]),
        })
        dummy, source = True, "synthetic customers, DUMMY probabilities"
    else:
        df = pd.read_csv(path)
        source = "probabilities from the file"

    tag, metrics = "", None
    if dummy:
        df["churn_probability"] = dummy_probabilities(len(df))
        tag = "_dummy"
        if path is not None:
            source = "DUMMY probabilities"
    elif "churn_probability" not in df.columns and "Churn" in df.columns:
        df["churn_probability"], metrics = baseline_probabilities(df)
        tag, source = "_baseline", "BASELINE Logistic Regression probabilities"

    return validate(df), tag, source, metrics


# ---------------- Economics ----------------
def calculate_net_benefit(df, success_rate=None, assumptions=DEFAULTS):
    """Add customer_value, cost and net_benefit (expected, per customer).

    net_benefit = churn_probability * customer_value * success_rate - cost
    """
    a = assumptions if success_rate is None else replace(assumptions,
                                                          success_rate=success_rate)
    if not 0 <= a.success_rate <= 1:
        raise ValueError("success_rate must be between 0 and 1")
    df = df.copy()
    df["customer_value"] = df["MonthlyCharges"] * a.horizon_months * a.gross_margin
    df["cost"] = a.contact_cost + a.discount_rate * a.discount_months * df["MonthlyCharges"]
    df["net_benefit"] = df["churn_probability"] * df["customer_value"] * a.success_rate - df["cost"]
    return df


def _need_economics(df):
    if not {"customer_value", "cost", "net_benefit"} <= set(df.columns):
        raise ValueError("Call calculate_net_benefit(df) first")


# ---------------- Selection rules ----------------
def _knapsack(df, budget):
    """0/1 knapsack: maximise total net benefit subject to total cost <= budget."""
    chosen = np.zeros(len(df), dtype=bool)
    idx = np.flatnonzero(df["net_benefit"].to_numpy() > 0)  # others never help
    if len(idx) == 0:
        return chosen
    gain = df["net_benefit"].to_numpy()[idx]
    cost = df["cost"].to_numpy()[idx]

    if pulp is not None:
        prob = pulp.LpProblem("retention", pulp.LpMaximize)
        x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in idx]
        prob += pulp.lpSum(float(g) * v for g, v in zip(gain, x))
        prob += pulp.lpSum(float(c) * v for c, v in zip(cost, x)) <= budget
        prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=60, gapRel=1e-5))
        if prob.sol_status not in (pulp.LpSolutionOptimal,
                                   pulp.LpSolutionIntegerFeasible):
            raise RuntimeError("PuLP found no solution")
        picked = np.array([(v.value() or 0) > 0.5 for v in x])
    else:
        from scipy.optimize import Bounds, LinearConstraint, milp
        res = milp(-gain, integrality=np.ones(len(idx)), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(cost[None, :], -np.inf, budget),
                   options={"time_limit": 60, "mip_rel_gap": 1e-5})
        if res.x is None:
            raise RuntimeError(res.message)
        picked = res.x > 0.5

    chosen[idx[picked]] = True
    return chosen


def _fill(df, order, budget):
    """Go down a ranked list, taking every customer that still fits."""
    cost = df["cost"].to_numpy()
    chosen = np.zeros(len(df), dtype=bool)
    left, cheapest = budget, cost.min()
    for i in order:
        if cost[i] <= left:
            chosen[i] = True
            left -= cost[i]
            if left < cheapest:
                break
    return chosen


def _selections(df, budget, rng, n_random=N_RANDOM):
    """{strategy: 2D bool array (n_variants, n_customers)}"""
    return {
        "Optimiser": _knapsack(df, budget)[None, :],
        "Highest risk": _fill(df, np.argsort(-df["churn_probability"].to_numpy(),
                                             kind="stable"), budget)[None, :],
        "Highest value": _fill(df, np.argsort(-df["customer_value"].to_numpy(),
                                              kind="stable"), budget)[None, :],
        "Random": np.array([_fill(df, rng.permutation(len(df)), budget)
                            for _ in range(n_random)]),
    }


def _check_budget(budget):
    if not budget > 0:
        raise ValueError("budget must be positive")


def optimise_budget(df, budget, success_rate=None, assumptions=DEFAULTS):
    """Best set of customers to target for this budget and success rate.

    Returns a dict: budget, success_rate, targeted, spend, expected_net_benefit,
    and customers (DataFrame of the chosen rows, highest net benefit first).
    """
    _check_budget(budget)
    rate = assumptions.success_rate if success_rate is None else success_rate
    df = calculate_net_benefit(df, rate, assumptions)
    chosen = _knapsack(df, budget)
    picked = df[chosen].sort_values("net_benefit", ascending=False)
    spend = float(picked["cost"].sum())
    assert spend <= budget + 1e-4, "optimiser exceeds budget"
    return {
        "budget": budget, "success_rate": rate,
        "targeted": int(chosen.sum()), "spend": spend,
        "expected_net_benefit": float(picked["net_benefit"].sum()),
        "customers": picked.reset_index(drop=True),
    }


# ---------------- Comparison with Monte Carlo ----------------
def _simulate(df, selections, rng, n_sims, success_range):
    """Realised net benefit per simulation. All strategies share the same draws."""
    p = df["churn_probability"].to_numpy()
    value = df["customer_value"].to_numpy()
    cost = df["cost"].to_numpy()
    out = {name: np.empty(n_sims) for name in selections}
    for s in range(n_sims):
        rate = rng.uniform(*success_range)
        saved = (rng.random(len(df)) < p) & (rng.random(len(df)) < rate)
        gain = value * saved - cost
        for name, sel in selections.items():
            out[name][s] = gain[sel[s % len(sel)]].sum()
    return out


def compare_strategies(df, budget, success_rate=None, assumptions=DEFAULTS,
                       n_sims=N_SIMS, n_random=N_RANDOM, seed=SEED, return_targets=False):
    """Optimiser vs highest risk, highest value and random, at one budget.

    Returns a DataFrame with one row per strategy. The Monte Carlo draws the success
    rate from assumptions.success_range. With return_targets=True returns
    (DataFrame, boolean array of customers the optimiser targets).
    """
    _check_budget(budget)
    rate = assumptions.success_rate if success_rate is None else success_rate
    df = calculate_net_benefit(df, rate, assumptions)
    rng = np.random.default_rng(seed)
    selections = _selections(df, budget, rng, n_random)
    sims = _simulate(df, selections, rng, n_sims, assumptions.success_range)

    rows = []
    for name in STRATEGIES:
        sel = selections[name]
        spend = (sel * df["cost"].to_numpy()).sum(axis=1)
        assert spend.max() <= budget + 1e-4, f"{name} exceeds budget"
        r = sims[name]
        rows.append({
            "budget": budget, "success_rate": rate, "strategy": name,
            "targeted": round(sel.sum(axis=1).mean()),
            "spend": round(spend.mean()),
            "expected_net": round((sel * df["net_benefit"].to_numpy()).sum(axis=1).mean()),
            "mc_mean": round(r.mean()),
            "mc_p5": round(np.percentile(r, 5)),
            "mc_p95": round(np.percentile(r, 95)),
            "prob_loss": round((r < 0).mean(), 3),
            "prob_optimiser_wins": (None if name == "Optimiser" else
                                    round((sims["Optimiser"] > r).mean(), 3)),
        })
    result = pd.DataFrame(rows)
    return (result, selections["Optimiser"][0]) if return_targets else result


# ---------------- Command line ----------------
def run(df, budgets=BUDGETS, success_rate=None):
    frames, targets = [], df[["customerID", "Contract"]].copy()
    for budget in budgets:
        res, chosen = compare_strategies(df, budget, success_rate, return_targets=True)
        frames.append(res)
        targets[f"target_{budget}"] = chosen
    return pd.concat(frames, ignore_index=True), targets


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--dummy", action="store_true", help="replace probabilities with dummies")
    ap.add_argument("--budgets", type=float, nargs="+", default=BUDGETS)
    ap.add_argument("--success-rate", type=float, default=None)
    args = ap.parse_args()

    try:
        data, tag, source, metrics = load_customers(args.csv, args.dummy)
        if tag == "_baseline":
            data.to_csv("baseline_probabilities.csv", index=False)
        results, targets = run(data, args.budgets, args.success_rate)
    except (ValueError, ImportError) as e:
        raise SystemExit(str(e))

    results.to_csv(f"results{tag}.csv", index=False)
    targets.to_csv(f"targets{tag}.csv", index=False)
    if metrics:
        print(f"Baseline model (5-fold): ROC AUC {metrics['roc_auc']:.3f} | "
              f"Brier {metrics['brier']:.3f} | mean predicted "
              f"{metrics['mean_predicted']:.3f} vs actual churn {metrics['actual_churn']:.3f}")
    n_profit = (calculate_net_benefit(data, args.success_rate).net_benefit > 0).sum()
    print(f"Solver: {'PuLP (CBC)' if pulp else 'SciPy fallback (PuLP not installed)'}")
    print(f"Source: {source}")
    print(f"Customers: {len(data)} | profitable to target: {n_profit}")
    print(results.to_string(index=False))
