# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#   "scikit-learn==1.6.1",
#   "pandas>=2.2,<3",
#   "polars>=1.33,<2",
#   "pyarrow>=21",
#   "optuna>=4.0,<5",
#   "partition_tree @ https://huggingface.co/Lonelyguyse1/partition-tree-wheels/resolve/main/partition_tree-0.0.6-py3-none-any.whl",
#   "pyo3-partition-tree @ https://huggingface.co/Lonelyguyse1/partition-tree-wheels/resolve/main/pyo3_partition_tree-0.0.5-cp313-cp313-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
# ]
# ///
"""Matched 5-fold CV + Optuna tuning: Partition Tree vs CART (log-loss).

Protocol notes (differences from the first pass, all explicit):
  * --dataset optdigits = UCI optical digits, 3823 train + 1797 test concatenated (5620 rows).
    This is the only digits variant on which the paper's absolute numbers are reachable;
    sklearn's load_digits() is the 1797-sample test split only.
  * --paper-era (default) disables _refine_probabilities_with_leaf_frequencies, which was
    added to the library on 2026-03-14 (commit 0fc4e73), AFTER arXiv 2602.04042 (Feb 2026).
    The paper's numbers were produced by code that returned the raw piecewise density.
    This is the only behavioural difference vs. the installed wheel; pass --refined to undo.
Prints a single JSON blob between RESULT_JSON markers.
"""
import argparse
import json
import time
import warnings

import numpy as np
import optuna
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

LETTER_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/letter-recognition/letter-recognition.data"
OPTDIGITS = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.{}"


def load_data(name):
    import pandas as pd
    if name == "digits":
        from sklearn.datasets import load_digits
        X, y = load_digits(return_X_y=True)
        X = np.asarray(X, dtype=float)
    elif name == "optdigits":
        df = pd.concat([pd.read_csv(OPTDIGITS.format("tra"), header=None),
                        pd.read_csv(OPTDIGITS.format("tes"), header=None)],
                       ignore_index=True)
        X = df.iloc[:, :-1].to_numpy(dtype=float)
        y = df.iloc[:, -1].to_numpy()
    elif name == "letter":
        df = pd.read_csv(LETTER_URL, header=None)
        y = df.iloc[:, 0].to_numpy()
        X = df.iloc[:, 1:].to_numpy(dtype=float)
    else:
        raise ValueError(name)
    le = LabelEncoder()
    y = le.fit_transform(y)
    return X, y, list(le.classes_)


def make_pt(trial):
    from partition_tree.sklearn import PartitionTreeClassifier
    params = dict(
        max_leaves=trial.suggest_int("max_leaves", 2, 40000, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 60, log=True),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 200, log=True),
        min_samples_xy=trial.suggest_int("min_samples_xy", 1, 200, log=True),
        min_gain=trial.suggest_float("min_gain", 1e-9, 1e-1, log=True),
        max_candidate_split_points=trial.suggest_categorical(
            "max_candidate_split_points", [16, 64, 256, 1024, 4096]
        ),
        boundaries_expansion_factor=trial.suggest_float("boundaries_expansion_factor", 0.0, 0.5),
        random_state=42,
    )
    return PartitionTreeClassifier(**params)


def make_cart(trial):
    max_depth = trial.suggest_categorical("max_depth", [None, 4, 6, 8, 10, 12, 16, 20, 30, 50])
    params = dict(
        criterion="log_loss",
        max_depth=max_depth,
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 200, log=True),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 200, log=True),
        ccp_alpha=trial.suggest_float("ccp_alpha", 1e-9, 1e-1, log=True),
        max_features=trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
        random_state=42,
    )
    return DecisionTreeClassifier(**params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["digits", "optdigits", "letter"], required=True)
    ap.add_argument("--model", choices=["pt", "cart"], required=True)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--refined", action="store_true",
                    help="keep post-paper per-leaf frequency refinement (default: paper-era raw density)")
    args = ap.parse_args()

    refinement = "leaf_frequency_refinement" if args.refined else "raw_piecewise_density"
    if not args.refined:
        import partition_tree.sklearn.partition_tree as ptsk
        ptsk._refine_probabilities_with_leaf_frequencies = (
            lambda probabilities, leaf_ids, leaf_class_probs, classes: probabilities
        )

    t_start = time.time()
    X, y, classes = load_data(args.dataset)
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed).split(X, y))
    assert args.folds <= 5
    splits = splits[: args.folds]
    n_classes = len(classes)
    fit_times = []

    def objective(trial):
        fold_losses = []
        for tr, te in splits:
            model = make_pt(trial) if args.model == "pt" else make_cart(trial)
            t0 = time.time()
            model.fit(X[tr], y[tr])
            fit_times.append(time.time() - t0)
            proba = np.clip(model.predict_proba(X[te]), 1e-15, 1.0)
            proba = proba / proba.sum(axis=1, keepdims=True)
            fold_losses.append(float(log_loss(y[te], proba, labels=list(range(n_classes)))))
        trial.set_user_attr("fold_losses", fold_losses)
        return float(np.mean(fold_losses))

    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=20, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=args.trials, timeout=args.timeout,
                   catch=(Exception,), gc_after_trial=True)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    fold_losses = best.user_attrs["fold_losses"]
    import sklearn
    import importlib.metadata as im
    result = {
        "dataset": args.dataset,
        "model": args.model,
        "probability_mode": refinement,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": n_classes,
        "n_trials_requested": args.trials,
        "n_trials_complete": len(complete),
        "n_trials_failed": len(study.trials) - len(complete),
        "folds_requested": args.folds,
        "cv_seed": args.seed,
        "best_value_mean_fold_logloss": float(np.mean(fold_losses)),
        "fold_loglosses": [float(v) for v in fold_losses],
        "fold_logloss_mean": float(np.mean(fold_losses)),
        "fold_logloss_std": float(np.std(fold_losses, ddof=1)) if len(fold_losses) > 1 else 0.0,
        "best_params": best.params,
        "best_trial_number": best.number,
        "mean_fit_seconds": float(np.mean(fit_times)) if fit_times else None,
        "total_fit_seconds": float(np.sum(fit_times)),
        "wall_minutes": (time.time() - t_start) / 60.0,
        "sklearn_version": sklearn.__version__,
        "partition_tree_version": im.version("partition_tree"),
        "pyo3_partition_tree_version": im.version("pyo3_partition_tree"),
        "optuna_version": optuna.__version__,
        "numpy_version": np.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print("RESULT_JSON_BEGIN", flush=True)
    print(json.dumps(result, indent=2, default=str), flush=True)
    print("RESULT_JSON_END", flush=True)


if __name__ == "__main__":
    main()
