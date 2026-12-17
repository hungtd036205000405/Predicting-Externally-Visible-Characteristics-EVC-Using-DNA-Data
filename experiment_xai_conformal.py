import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, average_precision_score
from sklearn.preprocessing import label_binarize
import shap

# Seed for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR = os.path.join("outputs", "experiments")
os.makedirs(OUT_DIR, exist_ok=True)


def load_snp_names():
    """Extract real rsID names from hirisplex_results_FN_v2.csv."""
    try:
        df_raw = pd.read_csv("hirisplex_results_FN_v2.csv", nrows=5)
        sample_input = df_raw["input_csv"].dropna().iloc[0]
        header_line = sample_input.strip().split("\n")[0].strip()
        snp_names = [s.strip() for s in header_line.split(",")]
        if len(snp_names) == 41:
            return snp_names
    except Exception as e:
        print("Warning: Could not parse rsID names, using default snp_i:", e)
    return [f"snp_{i}" for i in range(41)]


class TunedMLP(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def train_mlp_fold(X_tr, y_tr, X_val, num_classes, class_weights, epochs=60, lr=2e-3):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    device = torch.device("cpu")
    model = TunedMLP(X_tr.shape[1], num_classes).to(device)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    ds = TensorDataset(
        torch.tensor(X_tr_s, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long)
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True, drop_last=False)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            if len(bx) < 2:
                continue
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_val_s, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).numpy()

    return model, scaler, probs


def compute_macro_pr_auc(y_true, probs, num_classes):
    if num_classes == 2:
        return float(average_precision_score(y_true, probs[:, 1]))
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    aps = []
    for c in range(num_classes):
        if y_bin[:, c].sum() > 0:
            aps.append(average_precision_score(y_bin[:, c], probs[:, c]))
    return float(np.mean(aps)) if aps else 0.0


def evaluate_conformal_reject(oof_probs, y_true, alphas=(0.05, 0.10, 0.15, 0.20)):
    """Split-conformal evaluation averaged across 10 random calibration/eval splits."""
    results = {}
    n = len(y_true)
    base_preds = np.argmax(oof_probs, axis=1)
    base_acc = float(accuracy_score(y_true, base_preds))
    base_f1 = float(f1_score(y_true, base_preds, average="macro", zero_division=0))

    results["baseline"] = {
        "coverage": 1.0,
        "acceptance_rate": 1.0,
        "accuracy": round(base_acc, 4),
        "macro_f1": round(base_f1, 4),
        "n_accepted": int(n),
        "n_total": int(n)
    }

    for alpha in alphas:
        covs, acc_rates, accs, f1s = [], [], [], []
        for split_seed in range(10):
            idx_cal, idx_eval = train_test_split(
                np.arange(n), test_size=0.5, stratify=y_true, random_state=SEED + split_seed
            )
            cal_probs, cal_y = oof_probs[idx_cal], y_true[idx_cal]
            eval_probs, eval_y = oof_probs[idx_eval], y_true[idx_eval]

            # Non-conformity score: 1 - prob of true class
            cal_scores = 1.0 - cal_probs[np.arange(len(cal_y)), cal_y]
            n_cal = len(cal_scores)
            q_level = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
            q_level = min(q_level, 1.0)
            q_hat = np.quantile(cal_scores, q_level, method="higher")

            # Prediction sets on eval
            pred_sets = (1.0 - eval_probs) <= q_hat
            set_sizes = pred_sets.sum(axis=1)

            # Empirical coverage: true label in pred_set
            in_set = pred_sets[np.arange(len(eval_y)), eval_y]
            covs.append(np.mean(in_set))

            # Reject option: accept only singleton sets (size == 1)
            singleton_mask = set_sizes == 1
            acc_rate = np.mean(singleton_mask)
            acc_rates.append(acc_rate)

            if singleton_mask.sum() > 0:
                sel_preds = np.argmax(eval_probs[singleton_mask], axis=1)
                sel_y = eval_y[singleton_mask]
                accs.append(accuracy_score(sel_y, sel_preds))
                f1s.append(f1_score(sel_y, sel_preds, average="macro", zero_division=0))

        results[f"alpha_{alpha:.2f}"] = {
            "target_coverage": round(1.0 - alpha, 2),
            "empirical_coverage": round(float(np.mean(covs)), 4),
            "acceptance_rate": round(float(np.mean(acc_rates)), 4),
            "rejected_rate": round(float(1.0 - np.mean(acc_rates)), 4),
            "accepted_accuracy": round(float(np.mean(accs)) if accs else 0.0, 4),
            "accepted_macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        }
    return results


def run_task(df, snp_cols, target_col):
    print(f"\n================ TASK: {target_col.upper()} ================")
    # Filter classes with >= 10 samples for clean 5-Fold Stratified CV & Calibration
    counts = df[target_col].value_counts()
    valid_classes = counts[counts >= 10].index.tolist()
    dropped = counts[counts < 10].to_dict()
    df_sub = df[df[target_col].isin(valid_classes)].copy()

    le = LabelEncoder()
    y = le.fit_transform(df_sub[target_col].values)
    X = df_sub[snp_cols].values.astype(np.float32)
    num_classes = len(le.classes_)

    class_counts = np.bincount(y)
    print(f"Samples: {len(y)}, Classes: {list(le.classes_)} -> counts: {class_counts.tolist()}")
    if dropped:
        print(f"Dropped ultra-rare classes (<10 samples) for 5-Fold stability: {dropped}")

    # Inverse frequency class weights (capped slightly to avoid gradient explosion)
    total = len(y)
    raw_weights = total / (num_classes * class_counts)
    class_weights = np.clip(raw_weights, 0.5, 10.0)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_mlp = np.zeros((len(y), num_classes), dtype=np.float32)
    oof_rf = np.zeros((len(y), num_classes), dtype=np.float32)

    last_mlp_model = None
    last_scaler = None
    last_X_tr = None
    last_X_val = None

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # 1. Tuned Weighted MLP
        mlp_model, scaler, val_probs_mlp = train_mlp_fold(
            X_tr, y_tr, X_val, num_classes, class_weights
        )
        oof_mlp[val_idx] = val_probs_mlp

        # 2. Random Forest (balanced)
        rf = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=SEED + fold, n_jobs=-1
        )
        rf.fit(X_tr, y_tr)
        oof_rf[val_idx] = rf.predict_proba(X_val)

        if fold == 4:
            last_mlp_model = mlp_model
            last_scaler = scaler
            last_X_tr = X_tr
            last_X_val = X_val

    # Overall OOF metrics
    mlp_preds = np.argmax(oof_mlp, axis=1)
    rf_preds = np.argmax(oof_rf, axis=1)

    metrics = {
        "n_samples": int(len(y)),
        "classes": [int(c) for c in le.classes_],
        "class_counts": [int(c) for c in class_counts],
        "dropped_rare_classes": {str(k): int(v) for k, v in dropped.items()},
        "Tuned_MLP": {
            "accuracy": round(float(accuracy_score(y, mlp_preds)), 4),
            "macro_f1": round(float(f1_score(y, mlp_preds, average="macro")), 4),
            "weighted_f1": round(float(f1_score(y, mlp_preds, average="weighted")), 4),
            "macro_pr_auc": round(compute_macro_pr_auc(y, oof_mlp, num_classes), 4),
        },
        "Random_Forest": {
            "accuracy": round(float(accuracy_score(y, rf_preds)), 4),
            "macro_f1": round(float(f1_score(y, rf_preds, average="macro")), 4),
            "weighted_f1": round(float(f1_score(y, rf_preds, average="weighted")), 4),
            "macro_pr_auc": round(compute_macro_pr_auc(y, oof_rf, num_classes), 4),
        }
    }
    print("Tuned MLP OOF:", metrics["Tuned_MLP"])
    print("Random Forest OOF:", metrics["Random_Forest"])

    # Conformal Prediction Reject Option on Tuned MLP
    conformal_res = evaluate_conformal_reject(oof_mlp, y)
    metrics["conformal_mlp"] = conformal_res
    print("Conformal Reject Option (Tuned MLP):")
    for k, v in conformal_res.items():
        print(f"  {k}: {v}")

    # Step 2: SHAP Explainability on Tuned MLP (Fold 4 validation subset)
    print("Computing SHAP values for Tuned MLP...")
    bg_size = min(100, len(last_X_tr))
    eval_size = min(150, len(last_X_val))
    bg_data = torch.tensor(last_scaler.transform(last_X_tr[:bg_size]), dtype=torch.float32)
    eval_data = torch.tensor(last_scaler.transform(last_X_val[:eval_size]), dtype=torch.float32)

    explainer = shap.GradientExplainer(last_mlp_model, bg_data)
    shap_values = explainer.shap_values(eval_data)
    # shap_values can be list of arrays (num_classes) or 3D array (N, F, C)
    if isinstance(shap_values, list):
        mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    elif shap_values.ndim == 3:
        mean_abs_shap = np.abs(shap_values).mean(axis=(0, 2))
    else:
        mean_abs_shap = np.abs(shap_values).mean(axis=0)

    top_idx = np.argsort(mean_abs_shap)[::-1][:12]
    top_features = [
        {"snp": snp_cols[i], "mean_abs_shap": round(float(mean_abs_shap[i]), 5)}
        for i in top_idx
    ]
    metrics["top_12_shap_snps"] = top_features
    print("Top 5 SHAP SNPs:", top_features[:5])

    # Plot SHAP Top 12 Bar Chart
    plt.figure(figsize=(9, 5.2))
    names_plot = [snp_cols[i] for i in top_idx][::-1]
    vals_plot = [mean_abs_shap[i] for i in top_idx][::-1]
    colors = ["#C51230" if idx >= 9 else "#003366" for idx in range(len(names_plot))]
    plt.barh(names_plot, vals_plot, color=colors)
    plt.xlabel("Mean |SHAP value| (Tác động trung bình tới dự đoán của Tuned MLP)", fontsize=10)
    plt.title(f"Top 12 SNPs Quan Trọng Nhất - Đặc Tính {target_col.upper()} (SHAP)", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    shap_fig_path = os.path.join(OUT_DIR, f"shap_top12_{target_col}.png")
    plt.savefig(shap_fig_path, dpi=200)
    plt.close()

    return metrics


def plot_conformal_tradeoff(all_results):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    alphas = ["baseline", "alpha_0.20", "alpha_0.15", "alpha_0.10", "alpha_0.05"]
    labels = ["Baseline\n(100%)", "α=0.20", "α=0.15", "α=0.10", "α=0.05"]

    for ax, trait in zip(axes, ["eye", "hair", "skin"]):
        conf = all_results[trait]["conformal_mlp"]
        accs = [
            conf["baseline"]["accuracy"] if k == "baseline" else conf[k]["accepted_accuracy"]
            for k in alphas
        ]
        covs = [
            100.0 if k == "baseline" else conf[k]["acceptance_rate"] * 100.0
            for k in alphas
        ]
        x = np.arange(len(alphas))
        ax2 = ax.twinx()

        l1 = ax.plot(x, [a * 100 for a in accs], marker="o", color="#C51230", linewidth=2.2, label="Accuracy (%) trên ca chấp nhận")
        l2 = ax2.bar(x, covs, alpha=0.25, color="#003366", width=0.45, label="Tỷ lệ chấp nhận kết luận (%)")

        ax.set_title(f"Đặc tính: {trait.upper()}", fontweight="bold", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Accuracy (%)", color="#C51230", fontsize=9)
        ax2.set_ylabel("Acceptance Rate (%)", color="#003366", fontsize=9)
        ax.set_ylim(max(50, min(accs) * 100 - 8), 101.5)
        ax2.set_ylim(0, 110)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for xi, yi in zip(x, [a * 100 for a in accs]):
            ax.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, fontweight="bold", color="#C51230")

    plt.suptitle("Conformal Prediction (Reject Option): Đánh Đổi Giữa Tỷ Lệ Kết Luận & Độ Chính Xác An Toàn", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "conformal_tradeoff.png")
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    snp_names = load_snp_names()
    df = pd.read_csv("full_dataset.csv")
    old_snp_cols = [f"snp_{i}" for i in range(41)]
    rename_map = dict(zip(old_snp_cols, snp_names))
    df = df.rename(columns=rename_map)

    all_results = {}
    for trait in ["eye", "hair", "skin"]:
        all_results[trait] = run_task(df, snp_names, trait)

    plot_conformal_tradeoff(all_results)

    res_path = os.path.join(OUT_DIR, "experiment_results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nAll experiments finished! Results saved to {res_path}")


if __name__ == "__main__":
    main()
