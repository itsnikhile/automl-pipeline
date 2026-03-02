"""
AutoML Pipeline with Bayesian Hyperparameter Search + MLflow Tracking
Author: Nikhil E
"""
import optuna
import mlflow
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
import warnings; warnings.filterwarnings("ignore")

optuna.logging.set_verbosity(optuna.logging.WARNING)


def detect_column_types(df: pd.DataFrame, target_col: str):
    """Auto-detect numeric vs categorical columns."""
    feature_cols = [c for c in df.columns if c != target_col]
    numeric = [c for c in feature_cols if df[c].dtype in ["int64", "float64"]]
    categorical = [c for c in feature_cols if c not in numeric]
    return numeric, categorical


def build_preprocessor(numeric_cols: list, categorical_cols: list):
    """Build sklearn ColumnTransformer for preprocessing."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols)
    ])


def check_data_quality(df: pd.DataFrame, target_col: str):
    """Run automated data quality checks and warn about issues."""
    issues = []
    # Check for target leakage
    for col in df.columns:
        if col == target_col: continue
        corr = df[col].corr(df[target_col])
        if abs(corr) > 0.95:
            issues.append(f"⚠️  Possible target leakage: '{col}' has correlation {corr:.3f} with target")
    # Check class imbalance
    imbalance = df[target_col].value_counts(normalize=True).min()
    if imbalance < 0.10:
        issues.append(f"⚠️  Class imbalance detected: minority class = {imbalance:.1%}. Consider class_weight='balanced'")
    # Check missing values
    missing_pct = df.isnull().mean()
    for col, pct in missing_pct[missing_pct > 0.3].items():
        issues.append(f"⚠️  High missingness: '{col}' is {pct:.0%} missing")
    for issue in issues:
        print(issue)
    return issues


def objective(trial, X, y, preprocessor, cv):
    """Optuna objective — try different model families."""
    model_name = trial.suggest_categorical("model", ["xgb", "lgbm", "rf", "lr"])

    if model_name == "xgb":
        from xgboost import XGBClassifier
        clf = XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800),
            max_depth=trial.suggest_int("max_depth", 3, 9),
            learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            eval_metric="logloss", use_label_encoder=False, n_jobs=-1
        )
    elif model_name == "lgbm":
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800),
            max_depth=trial.suggest_int("max_depth", 3, 9),
            learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            num_leaves=trial.suggest_int("num_leaves", 20, 300),
            verbose=-1, n_jobs=-1
        )
    elif model_name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            max_depth=trial.suggest_int("max_depth", 3, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            n_jobs=-1
        )
    else:
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(
            C=trial.suggest_float("C", 1e-3, 10, log=True),
            max_iter=500, n_jobs=-1
        )

    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    score = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1).mean()

    with mlflow.start_run(nested=True):
        mlflow.log_params(trial.params)
        mlflow.log_metric("cv_auc", score)

    return score


def run_automl(df: pd.DataFrame, target_col: str, n_trials: int = 200):
    """Main AutoML entry point."""
    print(f"\n{'='*50}")
    print(f"AutoML starting | {len(df)} rows | target: '{target_col}'")
    print(f"{'='*50}\n")

    check_data_quality(df, target_col)

    X = df.drop(columns=[target_col])
    y = df[target_col]
    numeric_cols, categorical_cols = detect_column_types(df, target_col)
    print(f"Features: {len(numeric_cols)} numeric, {len(categorical_cols)} categorical")

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    mlflow.set_experiment("automl-run")
    with mlflow.start_run(run_name="automl-search"):
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10)
        )
        study.optimize(
            lambda trial: objective(trial, X, y, preprocessor, cv),
            n_trials=n_trials, n_jobs=4, show_progress_bar=True
        )
        best = study.best_trial
        print(f"\n✅ Best AUC: {best.value:.4f} | Config: {best.params}")
        mlflow.log_metric("best_auc", best.value)
        mlflow.log_params(best.params)

    return study


if __name__ == "__main__":
    # Demo with synthetic data
    from sklearn.datasets import make_classification
    X_demo, y_demo = make_classification(n_samples=5000, n_features=20, random_state=42)
    df_demo = pd.DataFrame(X_demo, columns=[f"feature_{i}" for i in range(20)])
    df_demo["target"] = y_demo
    run_automl(df_demo, "target", n_trials=50)
