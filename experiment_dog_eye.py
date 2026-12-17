import os
import json
import time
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
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score,
    precision_score, recall_score, accuracy_score
)
import shap

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR = os.path.join("outputs", "dog_experiments")
os.makedirs(OUT_DIR, exist_ok=True)


class DogEyeMLP(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def select_top_k_snps_train_only(X_tr, y_tr, k=52):
    """Fast vectorized Pearson correlation ranking on training fold only (zero data leakage)."""
    yc = y_tr - y_tr.mean()
    yss = np.sqrt(np.sum(yc ** 2))
    Xc = X_tr - X_tr.mean(axis=0)
    xss = np.sqrt(np.sum(Xc ** 2, axis=0))
    valid = xss > 1e-8
    r = np.zeros(X_tr.shape[1], dtype=np.float64)
    r[valid] = np.abs(np.dot(yc, Xc[:, valid]) / (yss * xss[valid]))
    top_idx = np.argsort(r)[::-1][:k]
    return top_idx


def train_tuned_mlp(X_tr, y_tr, X_val, pos_weight_val, epochs=60, lr=1.5e-3):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    model = DogEyeMLP(X_tr.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    ds = TensorDataset(
        torch.tensor(X_tr_s, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32)
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            if len(bx) < 2:
                continue
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(torch.tensor(X_val_s, dtype=torch.float32))
        val_probs = torch.sigmoid(val_logits).numpy()

    return model, scaler, val_probs


def best_f1_threshold(y_true, probs):
    best_f1, best_t = 0.0, 0.5
    for t in np.linspace(0.1, 0.95, 86):
        preds = (probs >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_f1, best_t


def eval_binary_metrics(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    best_f1, best_t = best_f1_threshold(y_true, probs)
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "f1_at_0.5": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "best_f1": round(float(best_f1), 4),
        "best_threshold": round(best_t, 2),
        "precision_at_best": round(float(precision_score(y_true, (probs >= best_t).astype(int), zero_division=0)), 4),
        "recall_at_best": round(float(recall_score(y_true, (probs >= best_t).astype(int), zero_division=0)), 4),
    }


def run_conformal_binary(oof_probs, y_true, alphas=(0.05, 0.10, 0.15)):
    """Split Conformal Prediction (Class-conditional / Standard) for imbalanced binary classification."""
    probs_2d = np.column_stack([1.0 - oof_probs, oof_probs])
    n = len(y_true)
    _, best_t = best_f1_threshold(y_true, oof_probs)
    base_preds = (oof_probs >= best_t).astype(int)
    res = {
        "baseline": {
            "acceptance_rate": 1.0,
            "accuracy": round(float(accuracy_score(y_true, base_preds)), 4),
            "f1_blue": round(float(f1_score(y_true, base_preds, zero_division=0)), 4),
            "precision_blue": round(float(precision_score(y_true, base_preds, zero_division=0)), 4),
            "recall_blue": round(float(recall_score(y_true, base_preds, zero_division=0)), 4),
        }
    }

    for alpha in alphas:
        covs, acc_rates, accs, f1s, precs, recs = [], [], [], [], [], []
        for s in range(10):
            idx_cal, idx_eval = train_test_split(
                np.arange(n), test_size=0.5, stratify=y_true, random_state=SEED + s
            )
            cal_p, cal_y = probs_2d[idx_cal], y_true[idx_cal]
            ev_p, ev_y = probs_2d[idx_eval], y_true[idx_eval]

            cal_scores = 1.0 - cal_p[np.arange(len(cal_y)), cal_y]
            q_level = min(np.ceil((len(cal_scores) + 1) * (1 - alpha)) / len(cal_scores), 1.0)
            q_hat = np.quantile(cal_scores, q_level, method="higher")

            pred_sets = (1.0 - ev_p) <= q_hat
            covs.append(np.mean(pred_sets[np.arange(len(ev_y)), ev_y]))

            singleton = pred_sets.sum(axis=1) == 1
            acc_rates.append(np.mean(singleton))
            if singleton.sum() > 0:
                sel_pred = np.argmax(ev_p[singleton], axis=1)
                sel_y = ev_y[singleton]
                accs.append(accuracy_score(sel_y, sel_pred))
                if sel_y.sum() > 0:
                    f1s.append(f1_score(sel_y, sel_pred, zero_division=0))
                    precs.append(precision_score(sel_y, sel_pred, zero_division=0))
                    recs.append(recall_score(sel_y, sel_pred, zero_division=0))

        res[f"alpha_{alpha:.2f}"] = {
            "target_coverage": round(1.0 - alpha, 2),
            "empirical_coverage": round(float(np.mean(covs)), 4),
            "acceptance_rate": round(float(np.mean(acc_rates)), 4),
            "rejected_rate": round(float(1.0 - np.mean(acc_rates)), 4),
            "accepted_accuracy": round(float(np.mean(accs)) if accs else 0.0, 4),
            "accepted_f1_blue": round(float(np.mean(f1s)) if f1s else 0.0, 4),
            "accepted_precision_blue": round(float(np.mean(precs)) if precs else 0.0, 4),
            "accepted_recall_blue": round(float(np.mean(recs)) if recs else 0.0, 4),
        }
    return res


def main():
    t0 = time.time()
    csv_path = r"c:\Users\Admin\FDP-EVC\data_dog\canine_eye_gwas_filtered.csv"
    df = pd.read_csv(csv_path)
    meta_cols = ["anonymous_id", "blue_eyes", "haplotype_count", "breed"]
    snp_cols = [c for c in df.columns if c not in meta_cols]

    X_all = df[snp_cols].values.astype(np.float32)
    y_all = df["blue_eyes"].values.astype(int)
    pos_weight_val = float((len(y_all) - y_all.sum()) / y_all.sum())
    print(f"Loaded canine dataset: {len(y_all)} dogs, {len(snp_cols)} candidate SNPs, pos_weight={pos_weight_val:.2f}")

    # Load chromosome/pos info for SHAP biological verification
    hits_df = pd.read_csv(r"c:\Users\Admin\FDP-EVC\data_dog\canine_eye_gwas_hits.csv")
    snp_info = hits_df.set_index("snp")[["chrom", "pos", "pval"]].to_dict("index")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_lr = np.zeros(len(y_all))
    oof_rf = np.zeros(len(y_all))
    oof_mlp = np.zeros(len(y_all))

    last_model, last_scaler, last_Xtr, last_Xval, last_snps = None, None, None, None, None

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        X_tr_full, y_tr = X_all[tr_idx], y_all[tr_idx]
        X_val_full, y_val = X_all[val_idx], y_all[val_idx]

        # Select top 52 SNPs strictly inside training fold
        top52 = select_top_k_snps_train_only(X_tr_full, y_tr, k=52)
        X_tr = X_tr_full[:, top52]
        X_val = X_val_full[:, top52]
        fold_snps = [snp_cols[i] for i in top52]

        # 1. Logistic Regression
        sc = StandardScaler()
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.1, random_state=SEED + fold)
        lr.fit(sc.fit_transform(X_tr), y_tr)
        oof_lr[val_idx] = lr.predict_proba(sc.transform(X_val))[:, 1]

        # 2. Random Forest
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED + fold, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        oof_rf[val_idx] = rf.predict_proba(X_val)[:, 1]

        # 3. Tuned Weighted MLP
        mlp_model, mlp_scaler, val_probs_mlp = train_tuned_mlp(X_tr, y_tr, X_val, pos_weight_val)
        oof_mlp[val_idx] = val_probs_mlp

        print(f"Fold {fold+1} finished.")
        if fold == 4:
            last_model, last_scaler, last_Xtr, last_Xval, last_snps = mlp_model, mlp_scaler, X_tr, X_val, fold_snps

    results = {
        "dataset": "Canine Eye Color Discovery Panel (Deane-Coe et al., Dryad h305b15)",
        "n_dogs": int(len(y_all)),
        "n_blue_eyes": int(y_all.sum()),
        "blue_ratio": round(float(y_all.mean()), 4),
        "pos_weight": round(pos_weight_val, 2),
        "models_5fold_oof": {
            "Logistic_Regression": eval_binary_metrics(y_all, oof_lr),
            "Random_Forest": eval_binary_metrics(y_all, oof_rf),
            "Tuned_MLP_Weighted": eval_binary_metrics(y_all, oof_mlp),
        }
    }
    print("\n=== 5-FOLD OOF RESULTS (CANINE EYE COLOR - 52 SNPs/Fold) ===")
    for m, vals in results["models_5fold_oof"].items():
        print(f"  {m}: {vals}")

    # Conformal Prediction Reject Option on Tuned MLP
    conf_res = run_conformal_binary(oof_mlp, y_all)
    results["conformal_reject_option"] = conf_res
    print("\n=== CONFORMAL REJECT OPTION (TUNED MLP) ===")
    for k, v in conf_res.items():
        print(f"  {k}: {v}")

    # SHAP on Tuned MLP (Fold 5)
    print("\nComputing SHAP values for Tuned MLP...")
    bg = torch.tensor(last_scaler.transform(last_Xtr[:150]), dtype=torch.float32)
    ev = torch.tensor(last_scaler.transform(last_Xval[:200]), dtype=torch.float32)

    # Wrap model to return 2D (N, 1) for SHAP GradientExplainer
    class WrapperMLP(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
        def forward(self, x):
            return torch.sigmoid(self.base(x)).unsqueeze(-1)

    explainer = shap.GradientExplainer(WrapperMLP(last_model), bg)
    sv = explainer.shap_values(ev)
    if isinstance(sv, list):
        sv = sv[0]
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    mean_abs_sv = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs_sv)[::-1][:12]

    top_shap = []
    for i in top_idx:
        sname = last_snps[i]
        info = snp_info.get(sname, {})
        top_shap.append({
            "snp": sname,
            "chrom": int(info.get("chrom", -1)),
            "pos": int(info.get("pos", -1)),
            "mean_abs_shap": round(float(mean_abs_sv[i]), 5)
        })
    results["top_12_shap_snps"] = top_shap
    print("\nTop 8 SHAP SNPs on Canine Eye Color:")
    for item in top_shap[:8]:
        print(" ", item)

    # Plot 1: SHAP Top 12 Canine SNPs
    plt.figure(figsize=(9.5, 5.2))
    labels = [f"{item['snp']} (Chr{item['chrom']})" for item in top_shap][::-1]
    vals = [item["mean_abs_shap"] for item in top_shap][::-1]
    colors = ["#C51230" if item["chrom"] == 18 else "#003366" for item in top_shap][::-1]
    plt.barh(labels, vals, color=colors)
    plt.xlabel("Mean |SHAP value| (Tác động tới xác suất Mắt Xanh)", fontsize=10)
    plt.title("Top 12 SNPs Quan Trọng Nhất - Màu Mắt Chó (Đỏ = NST 18 / Vùng Gen ALX4)", fontsize=11.5, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "shap_top12_dog_eye.png"), dpi=200)
    plt.close()

    # Plot 2: Model Comparison PR-AUC & Best F1
    fig, ax = plt.subplots(figsize=(8, 4.5))
    m_names = ["Logistic Regression", "Random Forest", "Tuned MLP (pos_weight)"]
    m_keys = ["Logistic_Regression", "Random_Forest", "Tuned_MLP_Weighted"]
    pr_aucs = [results["models_5fold_oof"][k]["pr_auc"] for k in m_keys]
    f1s = [results["models_5fold_oof"][k]["best_f1"] for k in m_keys]
    x = np.arange(len(m_names))
    w = 0.34
    b1 = ax.bar(x - w/2, pr_aucs, width=w, color="#003366", label="PR-AUC (5-Fold OOF)")
    b2 = ax.bar(x + w/2, f1s, width=w, color="#C51230", label="F1-Score (5-Fold OOF)")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Kết Quả 5-Fold Trên Dữ Liệu Chó Chuẩn (2,769 mẫu - 3.9% Mắt Xanh)", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", (rect.get_x() + rect.get_width()/2, h), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "dog_models_comparison.png"), dpi=200)
    plt.close()

    # Save JSON
    out_json = os.path.join(OUT_DIR, "dog_experiment_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDone in {time.time()-t0:.2f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
