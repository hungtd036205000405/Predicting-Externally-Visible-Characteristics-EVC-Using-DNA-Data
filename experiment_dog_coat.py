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
    precision_score, recall_score, accuracy_score, brier_score_loss
)
import shap

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR = os.path.join("outputs", "dog_coat_experiments")
os.makedirs(OUT_DIR, exist_ok=True)


class CoatMLP(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def select_top_k_snps_train_only(X_tr, y_tr, k=100):
    yc = y_tr - y_tr.mean()
    yss = np.sqrt(np.sum(yc ** 2))
    Xc = X_tr - X_tr.mean(axis=0)
    xss = np.sqrt(np.sum(Xc ** 2, axis=0))
    valid = xss > 1e-8
    r = np.zeros(X_tr.shape[1], dtype=np.float64)
    r[valid] = np.abs(np.dot(yc, Xc[:, valid]) / (yss * xss[valid]))
    return np.argsort(r)[::-1][:k]


def train_mlp_fold(X_tr, y_tr, X_val, pos_weight_val, epochs=50, lr=1.2e-3):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    model = CoatMLP(X_tr.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)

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
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_val_s, dtype=torch.float32)).numpy()
        probs = 1.0 / (1.0 + np.exp(-logits))
    return model, scaler, logits, probs


def eval_binary(y_true, probs):
    preds = (probs >= 0.5).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds)), 4),
        "recall": round(float(recall_score(y_true, preds)), 4),
    }


def run_conformal_calibrated(oof_logits, y_true, alphas=(0.20, 0.15, 0.10, 0.05)):
    oof_raw_probs = 1.0 / (1.0 + np.exp(-oof_logits))
    base = eval_binary(y_true, oof_raw_probs)
    res = {
        "baseline": {
            "acceptance_rate": 1.0,
            "accuracy": base["accuracy"],
            "f1": base["f1"],
            "precision": base["precision"],
            "recall": base["recall"],
        }
    }
    n = len(y_true)
    brier_raw = brier_score_loss(y_true, oof_raw_probs)
    brier_platt_list = []

    for alpha in alphas:
        covs, acc_rates, accs, f1s, precs, recs = [], [], [], [], [], []
        for s in range(15):
            idx_cal_all, idx_eval = train_test_split(
                np.arange(n), test_size=0.5, stratify=y_true, random_state=SEED + s
            )
            idx_platt, idx_conf = train_test_split(
                idx_cal_all, test_size=0.5, stratify=y_true[idx_cal_all], random_state=SEED + s + 100
            )
            platt = LogisticRegression(C=1.0, solver="lbfgs")
            platt.fit(oof_logits[idx_platt].reshape(-1, 1), y_true[idx_platt])

            p_conf = platt.predict_proba(oof_logits[idx_conf].reshape(-1, 1))[:, 1]
            p_eval = platt.predict_proba(oof_logits[idx_eval].reshape(-1, 1))[:, 1]
            if alpha == 0.20:
                brier_platt_list.append(brier_score_loss(y_true[idx_eval], p_eval))

            p2_conf = np.column_stack([1.0 - p_conf, p_conf])
            p2_eval = np.column_stack([1.0 - p_eval, p_eval])
            y_conf, y_eval = y_true[idx_conf], y_true[idx_eval]

            scores = 1.0 - p2_conf[np.arange(len(y_conf)), y_conf]
            q_level = min(np.ceil((len(scores) + 1) * (1 - alpha)) / len(scores), 1.0)
            q_hat = np.quantile(scores, q_level, method="higher")

            pred_sets = (1.0 - p2_eval) <= q_hat
            covs.append(np.mean(pred_sets[np.arange(len(y_eval)), y_eval]))

            singleton = pred_sets.sum(axis=1) == 1
            acc_rates.append(np.mean(singleton))
            if singleton.sum() > 0:
                sel_pred = np.argmax(pred_sets[singleton], axis=1)
                sel_y = y_eval[singleton]
                accs.append(accuracy_score(sel_y, sel_pred))
                f1s.append(f1_score(sel_y, sel_pred, zero_division=0))
                precs.append(precision_score(sel_y, sel_pred, zero_division=0))
                recs.append(recall_score(sel_y, sel_pred, zero_division=0))

        res[f"alpha_{alpha:.2f}"] = {
            "target_coverage": round(1.0 - alpha, 2),
            "empirical_coverage": round(float(np.mean(covs)), 4),
            "acceptance_rate": round(float(np.mean(acc_rates)), 4),
            "rejected_rate": round(float(1.0 - np.mean(acc_rates)), 4),
            "accepted_accuracy": round(float(np.mean(accs)) if accs else 0.0, 4),
            "accepted_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
            "accepted_precision": round(float(np.mean(precs)) if precs else 0.0, 4),
            "accepted_recall": round(float(np.mean(recs)) if recs else 0.0, 4),
        }

    return {
        "brier_raw": round(float(brier_raw), 4),
        "brier_platt": round(float(np.mean(brier_platt_list)), 4),
        "levels": res
    }


def run_coat_trait(df, snp_cols, snp_meta, trait_col, trait_label):
    print(f"\n================ TRAIT: {trait_label} ({trait_col}) ================")
    X_all = df[snp_cols].values.astype(np.float32)
    y_all = df[trait_col].values.astype(int)
    pos_weight_val = float((len(y_all) - y_all.sum()) / y_all.sum())

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_lr = np.zeros(len(y_all))
    oof_rf = np.zeros(len(y_all))
    oof_mlp = np.zeros(len(y_all))
    oof_logits = np.zeros(len(y_all))

    last_model, last_scaler, last_Xtr, last_Xval, last_snps = None, None, None, None, None

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        X_tr_f, y_tr = X_all[tr_idx], y_all[tr_idx]
        X_val_f = X_all[val_idx]

        top100 = select_top_k_snps_train_only(X_tr_f, y_tr, k=100)
        X_tr, X_val = X_tr_f[:, top100], X_val_f[:, top100]
        fold_snps = [snp_cols[i] for i in top100]

        sc = StandardScaler()
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.05, random_state=SEED + fold)
        lr.fit(sc.fit_transform(X_tr), y_tr)
        oof_lr[val_idx] = lr.predict_proba(sc.transform(X_val))[:, 1]

        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED + fold, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        oof_rf[val_idx] = rf.predict_proba(X_val)[:, 1]

        mlp_m, mlp_sc, val_logits, val_probs = train_mlp_fold(X_tr, y_tr, X_val, pos_weight_val)
        oof_logits[val_idx] = val_logits
        oof_mlp[val_idx] = val_probs

        if fold == 4:
            last_model, last_scaler, last_Xtr, last_Xval, last_snps = mlp_m, mlp_sc, X_tr, X_val, fold_snps

    res = {
        "n_dogs": int(len(y_all)),
        "n_positive": int(y_all.sum()),
        "positive_ratio": round(float(y_all.mean()), 4),
        "models_5fold_oof": {
            "Logistic_Regression": eval_binary(y_all, oof_lr),
            "Random_Forest": eval_binary(y_all, oof_rf),
            "Tuned_MLP": eval_binary(y_all, oof_mlp),
        }
    }
    print("5-Fold OOF Results:")
    for k, v in res["models_5fold_oof"].items():
        print(f"  {k}: {v}")

    # Conformal Prediction + Platt Scaling
    conf = run_conformal_calibrated(oof_logits, y_all)
    res["conformal_platt"] = conf
    print(f"Conformal + Platt (Brier: {conf['brier_raw']} -> {conf['brier_platt']}):")
    for k, v in conf["levels"].items():
        print(f"  {k}: {v}")

    # SHAP on Tuned MLP
    class WrapperMLP(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
        def forward(self, x):
            return torch.sigmoid(self.base(x)).unsqueeze(-1)

    bg = torch.tensor(last_scaler.transform(last_Xtr[:150]), dtype=torch.float32)
    ev = torch.tensor(last_scaler.transform(last_Xval[:200]), dtype=torch.float32)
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
        info = snp_meta.get(sname, {})
        top_shap.append({
            "snp": sname,
            "chrom": int(info.get("chrom", -1)),
            "pos": int(info.get("pos", -1)),
            "mean_abs_shap": round(float(mean_abs_sv[i]), 5)
        })
    res["top_12_shap_snps"] = top_shap
    print("Top 6 SHAP SNPs:")
    for item in top_shap[:6]:
        print(" ", item)

    # Plot SHAP Top 12
    key_chroms = {5, 11, 16, 24}
    plt.figure(figsize=(9.5, 5.2))
    labels = [f"{item['snp']} (Chr{item['chrom']})" for item in top_shap][::-1]
    vals = [item["mean_abs_shap"] for item in top_shap][::-1]
    colors = ["#C51230" if item["chrom"] in key_chroms else "#003366" for item in top_shap][::-1]
    plt.barh(labels, vals, color=colors)
    plt.xlabel("Mean |SHAP value| (Tác động tới dự đoán)", fontsize=10)
    plt.title(f"Top 12 SNPs Quan Trọng Nhất - {trait_label}\n(Đỏ = NST sắc tố kinh điển: Chr5 MC1R / Chr16 CBD103 / Chr24 ASIP / Chr11 TYRP1)", fontsize=10.5, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"shap_top12_{trait_col}.png"), dpi=200)
    plt.close()

    return res


def plot_summary_charts(all_res):
    # 1. Model Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    m_keys = ["Logistic_Regression", "Random_Forest", "Tuned_MLP"]
    m_names = ["Logistic Reg.", "Random Forest", "Tuned MLP"]
    for ax, (tcol, ttitle) in zip(axes, [("black_coat", "Màu Lông Đen (54.8%)"), ("red_brown_tan_coat", "Màu Lông Đỏ / Nâu / Vàng Đất (48.5%)")]):
        pr_aucs = [all_res[tcol]["models_5fold_oof"][k]["pr_auc"] for k in m_keys]
        roc_aucs = [all_res[tcol]["models_5fold_oof"][k]["roc_auc"] for k in m_keys]
        x = np.arange(len(m_names))
        w = 0.34
        b1 = ax.bar(x - w/2, pr_aucs, width=w, color="#003366", label="PR-AUC")
        b2 = ax.bar(x + w/2, roc_aucs, width=w, color="#C51230", label="ROC-AUC")
        ax.set_xticks(x)
        ax.set_xticklabels(m_names, fontweight="bold")
        ax.set_ylim(0.5, 1.0)
        ax.set_title(ttitle, fontweight="bold", fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", (rect.get_x() + rect.get_width()/2, h), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    plt.suptitle("So Sánh 5-Fold OOF Trên Dữ Liệu Màu Lông Chó (Darwin's Ark, N=1,930)", fontweight="bold", fontsize=12.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "coat_models_comparison.png"), dpi=200)
    plt.close()

    # 2. Conformal Tradeoff
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    keys = ["baseline", "alpha_0.20", "alpha_0.15", "alpha_0.10", "alpha_0.05"]
    xlabels = ["Baseline\n(100%)", "α=0.20", "α=0.15", "α=0.10", "α=0.05"]
    for ax, (tcol, ttitle) in zip(axes, [("black_coat", "Màu Lông Đen (Black Coat)"), ("red_brown_tan_coat", "Màu Lông Đỏ/Nâu (Red/Brown/Tan)")]):
        lv = all_res[tcol]["conformal_platt"]["levels"]
        accs = [lv["baseline"]["accuracy"] * 100 if k == "baseline" else lv[k]["accepted_accuracy"] * 100 for k in keys]
        covs = [100.0 if k == "baseline" else lv[k]["acceptance_rate"] * 100 for k in keys]
        x = np.arange(len(keys))
        ax2 = ax.twinx()
        ax.plot(x, accs, marker="o", color="#C51230", linewidth=2.2, label="Accuracy (%) trên ca chấp nhận")
        ax2.bar(x, covs, alpha=0.25, color="#003366", width=0.45, label="Tỷ lệ chấp nhận kết luận (%)")
        ax.set_title(ttitle, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.set_ylabel("Accuracy (%)", color="#C51230")
        ax2.set_ylabel("Acceptance Rate (%)", color="#003366")
        ax.set_ylim(65, 102)
        ax2.set_ylim(0, 110)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for xi, yi in zip(x, accs):
            ax.annotate(f"{yi:.1f}%", (xi, yi), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#C51230")
    plt.suptitle("Conformal Prediction (Reject Option) Trên Bài Toán Màu Lông Chó", fontweight="bold", fontsize=12.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "coat_conformal_tradeoff.png"), dpi=200)
    plt.close()


def main():
    t0 = time.time()
    df = pd.read_csv("data_dog_coat/canine_coat_gwas_candidates.csv")
    meta_df = pd.read_csv("data_dog_coat/canine_coat_snp_meta.csv")
    snp_meta = meta_df.set_index("snp")[["chrom", "pos"]].to_dict("index")
    snp_cols = [c for c in df.columns if c not in ["dog_id", "black_coat", "red_brown_tan_coat"]]

    all_res = {
        "black_coat": run_coat_trait(df, snp_cols, snp_meta, "black_coat", "Màu Lông Đen (Black Coat)"),
        "red_brown_tan_coat": run_coat_trait(df, snp_cols, snp_meta, "red_brown_tan_coat", "Màu Lông Đỏ/Nâu (Red/Brown/Tan)"),
    }
    plot_summary_charts(all_res)

    out_json = os.path.join(OUT_DIR, "dog_coat_experiment_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)
    print(f"\nAll coat experiments finished in {time.time()-t0:.2f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
