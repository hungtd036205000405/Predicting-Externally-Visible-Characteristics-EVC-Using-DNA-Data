"""
EVC pipeline: clean -> train/val (5-fold) -> select best -> test -> charts
Uses existing full_dataset.csv (SNP features + eye/hair/skin labels).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "full_dataset.csv"
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"
MODEL_DIR = OUT_DIR / "models"
FOLD_DIR = OUT_DIR / "folds"
REPORT_PATH = OUT_DIR / "report.json"

TASKS = ["eye", "hair", "skin"]
MODELS = ["LR", "SVM", "RF"]
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5

LABEL_NAMES = {
    "eye": ["blue", "intermediate", "brown"],
    "hair": ["blond", "brown", "red", "black", "light", "dark"],
    "skin": ["very_pale", "pale", "intermediate", "dark", "dark_to_black"],
}


def make_estimator(name: str):
    if name == "LR":
        return LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        )
    if name == "SVM":
        return SVC(class_weight="balanced", kernel="rbf", random_state=RANDOM_STATE)
    if name == "RF":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(name)


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean ML-ready dataset and return cleaned frame + cleaning report."""
    report = {
        "source": str(DATA_PATH.name),
        "raw_shape": list(df.shape),
        "steps": [],
    }

    # Expected columns
    snp_cols = [f"snp_{i}" for i in range(41)]
    label_cols = TASKS
    expected = snp_cols + label_cols
    missing_cols = [c for c in expected if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in expected]
    report["steps"].append(
        {
            "step": "check_columns",
            "missing_cols": missing_cols,
            "extra_cols": extra_cols,
        }
    )
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    before = len(df)
    df = df[expected].copy()

    # Coerce to numeric
    for c in expected:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    null_before = int(df.isnull().sum().sum())
    df = df.dropna()
    report["steps"].append(
        {
            "step": "drop_null_after_numeric_coerce",
            "null_cells_found": null_before,
            "rows_removed": before - len(df),
        }
    )

    # SNP dosage should be in {0,1,2}; drop invalid rows
    before2 = len(df)
    snp = df[snp_cols]
    valid_mask = snp.apply(lambda col: col.isin([0, 1, 2])).all(axis=1)
    invalid_snp_rows = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    report["steps"].append(
        {
            "step": "filter_snp_dosage_0_1_2",
            "invalid_rows_removed": invalid_snp_rows,
            "rows_after": len(df),
        }
    )

    # Labels as int
    for c in label_cols:
        df[c] = df[c].astype(int)

    # Note: do NOT drop_duplicates — identical SNP+label rows can be
    # different people (no sample ID in full_dataset.csv).
    n_dup = int(df.duplicated().sum())
    report["steps"].append(
        {
            "step": "duplicate_check_only",
            "exact_duplicate_rows": n_dup,
            "action": "kept (no sample id to prove true duplicates)",
        }
    )

    # Class distribution
    dist = {}
    for task in TASKS:
        counts = df[task].value_counts().sort_index()
        dist[task] = {str(int(k)): int(v) for k, v in counts.items()}
    report["class_distribution"] = dist
    report["clean_shape"] = list(df.shape)
    report["rows_removed_total"] = before - len(df)
    return df, report


def plot_class_distribution(df: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, task in zip(axes, TASKS):
        counts = df[task].value_counts().sort_index()
        labels = [
            LABEL_NAMES[task][i] if i < len(LABEL_NAMES[task]) else str(i)
            for i in counts.index
        ]
        ax.bar(range(len(counts)), counts.values, color="#2F6F8F")
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_title(f"{task.upper()} distribution")
        ax.set_ylabel("count")
    fig.suptitle("Label distribution after cleaning")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cv_results(results: dict, path: Path):
    # results[task][model] = list of macro-F1
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(TASKS))
    width = 0.25
    colors = {"LR": "#2F6F8F", "SVM": "#C45C26", "RF": "#3A7D44"}
    for i, model in enumerate(MODELS):
        means = [float(np.mean(results[t][model])) for t in TASKS]
        stds = [float(np.std(results[t][model])) for t in TASKS]
        ax.bar(
            x + i * width,
            means,
            width,
            yerr=stds,
            label=model,
            color=colors[model],
            capsize=4,
        )
    ax.set_xticks(x + width)
    ax.set_xticklabels([t.upper() for t in TASKS])
    ax.set_ylabel("Macro F1")
    ax.set_title("5-fold CV Macro F1 (mean ± std)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true, y_pred, task: str, model_name: str, path: Path):
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    tick_names = [
        LABEL_NAMES[task][i] if i < len(LABEL_NAMES[task]) else str(i) for i in labels
    ]
    ax.set_xticklabels(tick_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(tick_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{task.upper()} — {model_name} confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_test_metrics(test_metrics: dict, path: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(TASKS))
    width = 0.35
    acc = [test_metrics[t]["accuracy"] for t in TASKS]
    f1 = [test_metrics[t]["macro_f1"] for t in TASKS]
    ax.bar(x - width / 2, acc, width, label="Accuracy", color="#2F6F8F")
    ax.bar(x + width / 2, f1, width, label="Macro F1", color="#C45C26")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{t.upper()}\n({test_metrics[t]['model']})" for t in TASKS]
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Test set metrics (best model per task)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (a, f) in enumerate(zip(acc, f1)):
        ax.text(i - width / 2, a + 0.02, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(i + width / 2, f + 0.02, f"{f:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    CHART_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    FOLD_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("1) LOAD & CLEAN")
    print("=" * 60)
    raw = pd.read_csv(DATA_PATH)
    df, clean_report = clean_data(raw)
    print(f"Raw shape: {clean_report['raw_shape']}")
    print(f"Clean shape: {clean_report['clean_shape']}")
    for step in clean_report["steps"]:
        print(f"  - {step}")
    print("Class distribution:", json.dumps(clean_report["class_distribution"], indent=2))

    plot_class_distribution(df, CHART_DIR / "01_label_distribution.png")
    df.to_csv(OUT_DIR / "full_dataset_clean.csv", index=False)

    feature_cols = [f"snp_{i}" for i in range(41)]
    X = df[feature_cols].values
    y = {t: df[t].values for t in TASKS}

    print("\n" + "=" * 60)
    print("2) TRAIN / TEST SPLIT")
    print("=" * 60)
    # Stratify by hair (same as notebook); rare hair classes may warn
    (
        X_train_val,
        X_test,
        y_eye_tv,
        y_eye_te,
        y_hair_tv,
        y_hair_te,
        y_skin_tv,
        y_skin_te,
    ) = train_test_split(
        X,
        y["eye"],
        y["hair"],
        y["skin"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y["hair"],
    )
    print(f"Train+Val: {X_train_val.shape} | Test: {X_test.shape}")

    train_full_df = pd.DataFrame(X_train_val, columns=feature_cols)
    train_full_df["eye"] = y_eye_tv
    train_full_df["hair"] = y_hair_tv
    train_full_df["skin"] = y_skin_tv
    test_df = pd.DataFrame(X_test, columns=feature_cols)
    test_df["eye"] = y_eye_te
    test_df["hair"] = y_hair_te
    test_df["skin"] = y_skin_te
    train_full_df.to_csv(OUT_DIR / "train_val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    print("\n" + "=" * 60)
    print("3) 5-FOLD CV (macro F1)")
    print("=" * 60)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {task: {m: [] for m in MODELS} for task in TASKS}
    fold_details = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train_val, y_hair_tv)):
        fold_path = FOLD_DIR / f"fold_{fold_idx}"
        fold_path.mkdir(exist_ok=True)
        tr_df = train_full_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_full_df.iloc[va_idx].reset_index(drop=True)
        tr_df.to_csv(fold_path / "train.csv", index=False)
        va_df.to_csv(fold_path / "valid.csv", index=False)

        X_tr = tr_df[feature_cols].values
        X_va = va_df[feature_cols].values
        print(f"\n=== Fold {fold_idx} | train={tr_df.shape} valid={va_df.shape} ===")
        fold_row = {"fold": fold_idx}

        for task in TASKS:
            y_tr = tr_df[task].values
            y_va = va_df[task].values
            for model_name in MODELS:
                clf = make_estimator(model_name)
                clf.fit(X_tr, y_tr)
                pred = clf.predict(X_va)
                score = float(f1_score(y_va, pred, average="macro", zero_division=0))
                results[task][model_name].append(score)
                fold_row[f"{task}_{model_name}"] = score
            print(
                f"  {task.upper()} -> "
                + ", ".join(f"{m}={results[task][m][-1]:.4f}" for m in MODELS)
            )
        fold_details.append(fold_row)

    summary = {
        task: {m: float(np.mean(results[task][m])) for m in MODELS} for task in TASKS
    }
    summary_std = {
        task: {m: float(np.std(results[task][m])) for m in MODELS} for task in TASKS
    }
    print("\n=== AVERAGE VALIDATION MACRO F1 (5 folds) ===")
    summary_df = pd.DataFrame(summary)
    print(summary_df.round(4))
    print("\n=== STD ===")
    print(pd.DataFrame(summary_std).round(4))

    best_models = {
        task: max(summary[task], key=summary[task].get) for task in TASKS
    }
    print("\n=== BEST MODEL PER TASK ===")
    print(best_models)
    plot_cv_results(results, CHART_DIR / "02_cv_macro_f1.png")

    print("\n" + "=" * 60)
    print("4) RETRAIN BEST MODELS ON TRAIN+VAL")
    print("=" * 60)
    fitted = {}
    for task in TASKS:
        name = best_models[task]
        clf = make_estimator(name)
        clf.fit(X_train_val, train_full_df[task].values)
        fitted[task] = clf
        path = MODEL_DIR / f"best_{task}_{name}.joblib"
        joblib.dump(clf, path)
        print(f"  Saved {path.name}")

    print("\n" + "=" * 60)
    print("5) TEST EVALUATION")
    print("=" * 60)
    y_true = {"eye": y_eye_te, "hair": y_hair_te, "skin": y_skin_te}
    test_metrics = {}
    classification_reports = {}

    for task in TASKS:
        model_name = best_models[task]
        pred = fitted[task].predict(X_test)
        acc = float(accuracy_score(y_true[task], pred))
        macro_f1 = float(
            f1_score(y_true[task], pred, average="macro", zero_division=0)
        )
        weighted_f1 = float(
            f1_score(y_true[task], pred, average="weighted", zero_division=0)
        )
        report = classification_report(
            y_true[task], pred, zero_division=0, output_dict=True
        )
        test_metrics[task] = {
            "model": model_name,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        }
        classification_reports[task] = report
        print(f"\n### {task.upper()} ({model_name}) ###")
        print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
        print(classification_report(y_true[task], pred, zero_division=0))
        plot_confusion(
            y_true[task],
            pred,
            task,
            model_name,
            CHART_DIR / f"03_cm_{task}_{model_name}.png",
        )

    plot_test_metrics(test_metrics, CHART_DIR / "04_test_metrics.png")

    full_report = {
        "cleaning": clean_report,
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratify": "hair",
            "train_val_rows": int(X_train_val.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "n_features": int(X_train_val.shape[1]),
        },
        "cv": {
            "n_folds": N_FOLDS,
            "metric": "macro_f1",
            "fold_details": fold_details,
            "mean": summary,
            "std": summary_std,
            "best_models": best_models,
        },
        "test": test_metrics,
        "classification_reports": classification_reports,
        "charts": [
            str(p.relative_to(ROOT)).replace("\\", "/")
            for p in sorted(CHART_DIR.glob("*.png"))
        ],
    }
    REPORT_PATH.write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n" + "=" * 60)
    print("DONE")
    print(f"Report: {REPORT_PATH}")
    print(f"Charts: {CHART_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
