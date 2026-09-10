"""
Generates a synthetic dataset with the schema of LCData_accptd-processed.parquet.

It exists so the pipeline can be exercised end to end without the Lending Club
download: the real data lives outside the repo and takes a Kaggle account to fetch,
which makes it impossible to verify a change on a fresh checkout. The fixture validates
the plumbing -- feature parsing, censored labelling, sample weights, threshold
strategies, output layout -- and says nothing about model quality, since the signal is
planted by hand.

Deterministic given --seed, so results computed on one run stay comparable to another.

    python scripts/make_fixture.py --out ../data/fixture.parquet
    python Pipelines/pipe_sa_clf.py --oot --manual_params --input_path ../data/fixture.parquet
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(".")
from Pipelines.functions.clf_functions import TRAIN_TEST_COLUMNS

CATEGORICAL = ("addr_state", "purpose", "home_ownership", "title")
# Columns given missing values, one per imputation strategy in the preprocessor:
# the first two are "event time" features, the last two "history" features
MISSING = ("mths_since_last_delinq", "mths_since_last_record", "emp_length", "mo_sin_old_il_acct")


def build(seed: int, start: str, end: str, rows_first: int, rows_last: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Monthly volumes grow over the window, as they do in the real Lending Club data
    months = pd.date_range(start, end, freq="MS")
    per_month = np.linspace(rows_first, rows_last, len(months)).astype(int)
    issue = np.repeat(months, per_month)
    n = len(issue)

    numeric = [c for c in TRAIN_TEST_COLUMNS
               if c not in CATEGORICAL and c != "f_initial_list_status"]
    df = pd.DataFrame({c: rng.normal(size=n) for c in numeric})

    # A planted linear signal, so ROC AUC is not 0.5 and the Beta fits have two
    # separable score distributions to work with
    signal = (-1.1 * df["fico_range_low"] + 0.8 * df["dti"] - 0.6 * df["annual_inc"]
              + 0.5 * df["revol_util"] + 0.4 * df["inq_last_6mths"])
    label = (rng.random(n) < 1 / (1 + np.exp(-(signal - 1.2)))).astype(int)

    df["loan_amnt"] = rng.uniform(1000, 35000, n)
    df["fico_range_high"] = df["fico_range_low"] + 4
    for col in MISSING:
        df.loc[rng.random(n) < 0.4, col] = np.nan

    # Cardinalities chosen to exercise both encoder branches of the preprocessor:
    # <= 7 classes goes to one-hot, more goes to the target encoder
    df["addr_state"] = rng.choice([f"S{i:02d}" for i in range(50)], n)
    df["purpose"] = rng.choice([f"p{i}" for i in range(14)], n)
    df["home_ownership"] = rng.choice(["RENT", "OWN", "MORTGAGE", "OTHER"], n)
    df["title"] = rng.choice(["debt consolidation", "credit card", "home", "other"], n)
    df["f_initial_list_status"] = rng.integers(0, 2, n)

    df["id"] = np.arange(n).astype(str)
    df["issue_d"] = issue
    df["label"] = label
    # Good payers run the full 36 months; defaulters stop somewhere between 3 and 30,
    # which is what makes the censoring rules and the sample weights meaningful
    duration = np.where(label == 1, rng.integers(3, 30, n), 36)
    df["last_pymnt_d"] = issue + pd.to_timedelta(duration * 30, unit="D")
    df["profit"] = np.where(
        label == 1,
        -df["loan_amnt"] * rng.uniform(0.2, 0.9, n),
        df["loan_amnt"] * rng.uniform(0.05, 0.25, n),
    )
    df["int_rate"] = rng.uniform(5, 28, n)
    df["installment"] = df["loan_amnt"] / 36
    df["term60"] = 0
    df["verification_status"] = rng.choice(["Verified", "Not Verified"], n)
    df["sub_grade"] = rng.choice(["A1", "B2", "C3", "D4"], n)
    df["grade"] = rng.choice(["A", "B", "C", "D"], n)

    # prep.py leaves the dates as '%b-%Y' strings; pipe_sa_clf.py parses them back
    df["issue_d"] = df["issue_d"].dt.strftime("%b-%Y")
    df["last_pymnt_d"] = df["last_pymnt_d"].dt.strftime("%b-%Y")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a fixture for pipeline verification")
    parser.add_argument("--out", default="../data/fixture.parquet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", default="2012-09-01")
    parser.add_argument("--end", default="2016-03-01")
    parser.add_argument("--rows-first", type=int, default=900, help="rows in the first month")
    parser.add_argument("--rows-last", type=int, default=2600, help="rows in the last month")
    args = parser.parse_args()

    frame = build(args.seed, args.start, args.end, args.rows_first, args.rows_last)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, engine="pyarrow")
    print(f"{out}: {len(frame):,} rows, {frame.shape[1]} columns, "
          f"default rate {frame['label'].mean():.3f}")
