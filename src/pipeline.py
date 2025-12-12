import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Loan status prediction workflow")
    parser.add_argument("--data-path", required=True, help="Path to accepted loans CSV")
    parser.add_argument("--sample", type=int, default=None, help="Optional stratified row sample size")
    parser.add_argument("--max-missing-col", type=float, default=0.8,
                        help="Drop columns with missing fraction above this threshold")
    parser.add_argument("--max-missing-row", type=float, default=0.5,
                        help="Drop rows with missing fraction above this threshold (skipped if >20%% rows would be removed)")
    parser.add_argument("--discretize", action="store_true", help="Enable quantile-based discretization for skewed numeric features")
    parser.add_argument("--export-cleaned", action="store_true",
                        help="Export cleaned (pre-model) sample to outputs/cleaned_sample.csv")
    return parser.parse_args()


def load_data(path: str, sample: Optional[int] = None) -> pd.DataFrame:
    print(f"Loading data from {path}")
    df = pd.read_csv(path, low_memory=False)
    print(f"Raw shape: {df.shape}")
    if sample:
        if "loan_status" not in df.columns:
            raise ValueError("loan_status column is required for stratified sampling.")
        if sample >= len(df):
            return df.reset_index(drop=True)
        stratified = df.groupby("loan_status", group_keys=False).apply(
            lambda g: g.sample(max(1, int(np.ceil(sample * len(g) / len(df)))), random_state=42)
        )
        df = stratified.sample(n=sample, random_state=42)
        print(f"Sampled shape: {df.shape}")
    return df.reset_index(drop=True)


def map_target(df: pd.DataFrame) -> pd.DataFrame:
    """Map loan_status to binary target: 1=default/bad, 0=good. Unmapped statuses are dropped."""
    status_col = "loan_status"
    if status_col not in df.columns:
        raise KeyError("loan_status column not found in data.")

    good_statuses = {
        "Fully Paid",
        "Does not meet the credit policy. Status:Fully Paid",
    }
    bad_statuses = {
        "Charged Off",
        "Default",
        "Late (31-120 days)",
        "Late (16-30 days)",
        "Does not meet the credit policy. Status:Charged Off",
        "In Grace Period",
    }

    def _map_status(val: str) -> Optional[int]:
        if pd.isna(val):
            return None
        if val in good_statuses:
            return 0
        if val in bad_statuses:
            return 1
        # Pending or current loans are dropped to avoid data leakage
        if str(val).lower().strip() in {"current", "issued"}:
            return None
        return None

    df = df.copy()
    df["target"] = df[status_col].apply(_map_status)
    before = len(df)
    df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype(int)
    # Drop original status to avoid target leakage
    df = df.drop(columns=[status_col])
    removed = before - len(df)
    print(f"Mapped target; removed {removed} rows with ambiguous loan_status.")
    return df


def drop_leakage_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Drop columns that leak post-origination payment info."""
    leakage_tokens = [
        "pymnt",
        "payment",
        "recover",
        "collection_recovery_fee",
        "last_credit_pull_d",
        "next_pymnt",
        "last_pymnt",
        "total_rec",
        "total_pymnt",
        "out_prncp",
    ]
    to_drop = []
    for col in df.columns:
        lower = col.lower()
        if any(tok in lower for tok in leakage_tokens):
            to_drop.append(col)
    cleaned = df.drop(columns=to_drop)
    return cleaned, to_drop


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert percentage strings and dates to numeric where possible."""
    percent_cols = [c for c in df.columns if any(x in c for x in ["int_rate", "revol_util"])]
    df = df.copy()
    for col in percent_cols:
        df[col] = (
            df[col]
            .replace("%", "", regex=True)
            .replace(r"[^\d.]+", np.nan, regex=True)
            .astype(float)
        )

    date_cols = [c for c in df.columns if c.endswith("_d") or "issue_d" in c or "earliest_cr_line" in c]
    for col in date_cols:
        try:
            parsed = pd.to_datetime(df[col], format="%b-%Y", errors="coerce")
        except Exception:
            parsed = pd.to_datetime(df[col], errors="coerce")
        df[f"{col}_year"] = parsed.dt.year
        df[f"{col}_month"] = parsed.dt.month
        df = df.drop(columns=[col])
    return df


def clean_data(df: pd.DataFrame, max_missing_col: float, max_missing_row: float) -> Tuple[pd.DataFrame, Dict]:
    initial_rows = len(df)
    df = df.drop_duplicates()
    dropped_dupes = initial_rows - len(df)

    # Drop leakage columns
    df, leakage_cols = drop_leakage_columns(df)

    # Drop high-missing columns
    missing_fraction = df.isna().mean()
    drop_cols = missing_fraction[missing_fraction > max_missing_col].index.tolist()
    df = df.drop(columns=drop_cols)

    # Optional row drop based on missingness, but keep under 20% removal
    row_missing_fraction = df.isna().mean(axis=1)
    drop_rows_mask = row_missing_fraction > max_missing_row
    potential_drop = drop_rows_mask.sum()
    if potential_drop / len(df) <= 0.2:
        df = df.loc[~drop_rows_mask]
        dropped_rows = potential_drop
    else:
        dropped_rows = 0
        print("Skipping row-level drop to honor <=20% removal rule.")

    df = convert_types(df)

    info = {
        "dropped_duplicates": int(dropped_dupes),
        "dropped_leakage_columns": leakage_cols,
        "dropped_missing_columns": drop_cols,
        "dropped_rows_missingness": int(dropped_rows),
        "final_shape": df.shape,
    }
    print(f"Cleaning summary: {json.dumps(info, default=str, indent=2)}")
    return df, info


def split_feature_types(df: pd.DataFrame, target_col: str = "target") -> Tuple[List[str], List[str]]:
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = df.select_dtypes(exclude=["object", "category"]).columns.tolist()
    if target_col in cat_cols:
        cat_cols.remove(target_col)
    if target_col in num_cols:
        num_cols.remove(target_col)
    return cat_cols, num_cols


def build_preprocessor(cat_cols: List[str], num_cols: List[str], enable_discretize: bool) -> ColumnTransformer:
    bin_candidates = {"annual_inc", "dti", "int_rate", "revol_util", "installment", "loan_amnt"}
    bin_features = [c for c in num_cols if c in bin_candidates] if enable_discretize else []
    cont_num_cols = [c for c in num_cols if c not in bin_features]

    num_steps: List[Tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    num_transformer = Pipeline(num_steps)

    bin_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("kbins", KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")),
        ]
    )

    cat_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []
    if cont_num_cols:
        transformers.append(("num", num_transformer, cont_num_cols))
    if bin_features:
        transformers.append(("num_bins", bin_transformer, bin_features))
    if cat_cols:
        transformers.append(("cat", cat_transformer, cat_cols))

    return ColumnTransformer(transformers)


def evaluate_model(pipeline: Pipeline, X_val: pd.DataFrame, y_val: pd.Series, label: str) -> Dict[str, float]:
    preds = pipeline.predict(X_val)
    proba = pipeline.predict_proba(X_val)[:, 1] if hasattr(pipeline, "predict_proba") else None
    metrics = {
        "accuracy": float(accuracy_score(y_val, preds)),
        "f1_default": float(f1_score(y_val, preds)),
    }
    if proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_val, proba))
    print(f"{label} metrics: {json.dumps(metrics, indent=2)}")
    return metrics


def train_models(preprocessor: ColumnTransformer, X_train, X_val, y_train, y_val) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}

    log_reg = Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=1000, n_jobs=1, class_weight="balanced")),
        ]
    )
    log_reg.fit(X_train, y_train)
    results["logistic_regression"] = evaluate_model(log_reg, X_val, y_val, "Logistic Regression")

    tree = Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", DecisionTreeClassifier(max_depth=12, min_samples_leaf=50, class_weight="balanced", random_state=42)),
        ]
    )
    tree.fit(X_train, y_train)
    results["decision_tree"] = evaluate_model(tree, X_val, y_val, "Decision Tree")

    return results


def plot_target_balance(df: pd.DataFrame, output_dir: Path) -> None:
    counts = df["target"].value_counts(normalize=True).sort_index()
    plt.figure(figsize=(4, 4))
    sns.barplot(x=counts.index, y=counts.values, palette="viridis")
    plt.xlabel("target (1=default)")
    plt.ylabel("proportion")
    plt.title("Target Balance")
    plt.tight_layout()
    plt.savefig(output_dir / "target_balance.png", dpi=150)
    plt.close()


def plot_top_categorical(df: pd.DataFrame, output_dir: Path) -> None:
    for col in ["grade", "home_ownership", "purpose"]:
        if col not in df.columns:
            continue
        plt.figure(figsize=(8, 4))
        sns.countplot(data=df, x=col, hue="target", order=df[col].value_counts().index)
        plt.title(f"{col} vs target")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / f"{col}_vs_target.png", dpi=150)
        plt.close()


def plot_numeric_distributions(df: pd.DataFrame, output_dir: Path) -> None:
    numeric_cols = [c for c in ["loan_amnt", "annual_inc", "dti", "int_rate", "revol_util", "installment"] if c in df.columns]
    for col in numeric_cols:
        plt.figure(figsize=(6, 4))
        sns.histplot(df[col], kde=True, bins=40)
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        plt.savefig(output_dir / f"{col}_distribution.png", dpi=150)
        plt.close()


def plot_correlation(df: pd.DataFrame, output_dir: Path) -> None:
    numeric_cols = df.select_dtypes(exclude=["object", "category"]).columns.tolist()
    if not numeric_cols:
        return
    max_cols = 25
    if len(numeric_cols) > max_cols:
        numeric_cols = numeric_cols[:max_cols]
    corr = df[numeric_cols].corr().fillna(0)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Numeric Feature Correlation")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close()


def generate_plots(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_target_balance(df, output_dir)
    plot_top_categorical(df, output_dir)
    plot_numeric_distributions(df, output_dir)
    plot_correlation(df, output_dir)
    print(f"Saved plots to {output_dir}")


def save_metrics(metrics: Dict[str, Dict[str, float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {output_path}")


def export_cleaned(df: pd.DataFrame, path: Path, max_rows: int = 100_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)
    df.to_csv(path, index=False)
    print(f"Exported cleaned sample to {path} ({len(df)} rows)")


def main() -> None:
    args = parse_args()
    outputs_dir = Path("outputs")
    plots_dir = outputs_dir / "plots"

    df = load_data(args.data_path, sample=args.sample)
    df = map_target(df)
    df, clean_info = clean_data(df, max_missing_col=args.max_missing_col, max_missing_row=args.max_missing_row)

    cat_cols, num_cols = split_feature_types(df, target_col="target")
    preprocessor = build_preprocessor(cat_cols, num_cols, enable_discretize=args.discretize)

    # Ensure target columns are not used as features
    drop_cols = [c for c in ["target", "loan_status"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["target"]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    metrics = train_models(preprocessor, X_train, X_val, y_train, y_val)
    metrics["cleaning"] = clean_info

    save_metrics(metrics, outputs_dir / "metrics.json")
    generate_plots(df, plots_dir)
    if args.export_cleaned:
        export_cleaned(df, outputs_dir / "cleaned_sample.csv")


if __name__ == "__main__":
    main()
