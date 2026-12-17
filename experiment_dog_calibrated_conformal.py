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
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, brier_score_loss
)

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
    yc = y_tr - y_tr.mean()
    yss = np.sqrt(np.sum(yc ** 2))
    Xc = X_tr - X_tr.mean(axis=0)
    xss = np.sqrt(np.sum(Xc ** 2, axis=0))
    valid = xss > 1e-8
    r = np.zeros(X_tr.shape[1], dtype=np.float64)
    r[valid] = np.abs(np.dot(yc, Xc[:, valid]) / (yss * xss[valid]))
    return np.argsort(r)[::-1][:k]


def train_tuned_mlp_logits(X_tr, y_tr, X_val, pos_weight_val, epochs=60, lr=1.5e-3):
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
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(torch.tensor(X_val_s, dtype=torch.float32)).numpy()
    return val_logits


def eval_prediction_sets(pred_sets, probs_2d, y_eval):
    cov_all = float(np.mean(pred_sets[np.arange(len(y_eval)), y_eval]))
    cov_0 = float(np.mean(pred_sets[y_eval == 0, 0]))
    cov_1 = float(np.mean(pred_sets[y_eval == 1, 1]))

    singleton = pred_sets.sum(axis=1) == 1
    acc_rate = float(np.mean(singleton))
    if singleton.sum() > 0:
        # Predicted class is the unique class in prediction set
        sel_pred = np.argmax(pred_sets[singleton], axis=1)
        sel_y = y_eval[singleton]
        acc = float(accuracy_score(sel_y, sel_pred))
        f1 = float(f1_score(sel_y, sel_pred, zero_division=0))
        prec = float(precision_score(sel_y, sel_pred, zero_division=0))
        rec = float(recall_score(sel_y, sel_pred, zero_division=0))
    else:
        acc, f1, prec, rec = 0.0, 0.0, 0.0, 0.0
    return {
        "cov_all": cov_all, "cov_0": cov_0, "cov_1": cov_1,
        "acc_rate": acc_rate, "acc": acc, "f1": f1, "prec": prec, "rec": rec
    }


def main():
    t0 = time.time()
    csv_path = r"c:\Users\Admin\FDP-EVC\data_dog\canine_eye_gwas_filtered.csv"
    df = pd.read_csv(csv_path)
    meta_cols = ["anonymous_id", "blue_eyes", "haplotype_count", "breed"]
    snp_cols = [c for c in df.columns if c not in meta_cols]

    X_all = df[snp_cols].values.astype(np.float32)
    y_all = df["blue_eyes"].values.astype(int)
    pos_weight_val = float((len(y_all) - y_all.sum()) / y_all.sum())

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_logits = np.zeros(len(y_all), dtype=np.float64)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        X_tr_full, y_tr = X_all[tr_idx], y_all[tr_idx]
        X_val_full = X_all[val_idx]
        top52 = select_top_k_snps_train_only(X_tr_full, y_tr, k=52)
        oof_logits[val_idx] = train_tuned_mlp_logits(
            X_tr_full[:, top52], y_tr, X_val_full[:, top52], pos_weight_val
        )

    oof_raw_probs = 1.0 / (1.0 + np.exp(-oof_logits))
    print(f"OOF logits computed in {time.time() - t0:.2f}s. Raw Brier Score: {brier_score_loss(y_all, oof_raw_probs):.4f}")

    # Baseline (optimal F1 threshold on raw probs)
    best_f1, best_t = 0.0, 0.5
    for t in np.linspace(0.1, 0.95, 86):
        f1 = f1_score(y_all, (oof_raw_probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    base_preds = (oof_raw_probs >= best_t).astype(int)
    baseline = {
        "acceptance_rate": 1.0,
        "accuracy": round(float(accuracy_score(y_all, base_preds)), 4),
        "precision_blue": round(float(precision_score(y_all, base_preds, zero_division=0)), 4),
        "recall_blue": round(float(recall_score(y_all, base_preds, zero_division=0)), 4),
        "f1_blue": round(float(f1_score(y_all, base_preds, zero_division=0)), 4),
    }

    alphas = [0.05, 0.10, 0.15, 0.20]
    methods = ["standard_raw", "platt_calibrated", "mondrian_calibrated"]
    summary = {m: {} for m in methods}
    brier_platt_list = []

    n = len(y_all)
    for alpha in alphas:
        agg = {m: [] for m in methods}
        for s in range(15):
            # Split into Platt-fit (25%), Conformal-cal (25%), Eval (50%) -> zero leakage
            idx_calib_all, idx_eval = train_test_split(
                np.arange(n), test_size=0.5, stratify=y_all, random_state=SEED + s
            )
            idx_platt, idx_conf = train_test_split(
                idx_calib_all, test_size=0.5, stratify=y_all[idx_calib_all], random_state=SEED + s + 100
            )

            # Fit Platt Scaling (Logistic Regression on raw logits)
            platt = LogisticRegression(C=1.0, solver="lbfgs")
            platt.fit(oof_logits[idx_platt].reshape(-1, 1), y_all[idx_platt])

            p_raw_conf = oof_raw_probs[idx_conf]
            p_raw_eval = oof_raw_probs[idx_eval]
            p_cal_conf = platt.predict_proba(oof_logits[idx_conf].reshape(-1, 1))[:, 1]
            p_cal_eval = platt.predict_proba(oof_logits[idx_eval].reshape(-1, 1))[:, 1]

            if alpha == 0.05:
                brier_platt_list.append(brier_score_loss(y_all[idx_eval], p_cal_eval))

            y_conf = y_all[idx_conf]
            y_eval = y_all[idx_eval]

            # 1. Standard Raw Conformal
            p2_raw_conf = np.column_stack([1.0 - p_raw_conf, p_raw_conf])
            p2_raw_eval = np.column_stack([1.0 - p_raw_eval, p_raw_eval])
            sc_raw = 1.0 - p2_raw_conf[np.arange(len(y_conf)), y_conf]
            q_raw = np.quantile(sc_raw, min(np.ceil((len(sc_raw) + 1) * (1 - alpha)) / len(sc_raw), 1.0), method="higher")
            ps_raw = (1.0 - p2_raw_eval) <= q_raw
            agg["standard_raw"].append(eval_prediction_sets(ps_raw, p2_raw_eval, y_eval))

            # 2. Platt-Calibrated Standard Conformal
            p2_cal_conf = np.column_stack([1.0 - p_cal_conf, p_cal_conf])
            p2_cal_eval = np.column_stack([1.0 - p_cal_eval, p_cal_eval])
            sc_cal = 1.0 - p2_cal_conf[np.arange(len(y_conf)), y_conf]
            q_cal = np.quantile(sc_cal, min(np.ceil((len(sc_cal) + 1) * (1 - alpha)) / len(sc_cal), 1.0), method="higher")
            ps_cal = (1.0 - p2_cal_eval) <= q_cal
            agg["platt_calibrated"].append(eval_prediction_sets(ps_cal, p2_cal_eval, y_eval))

            # 3. Mondrian (Class-Conditional) Conformal on Platt-Calibrated Probs
            sc0 = 1.0 - p2_cal_conf[y_conf == 0, 0]
            sc1 = 1.0 - p2_cal_conf[y_conf == 1, 1]
            q0 = np.quantile(sc0, min(np.ceil((len(sc0) + 1) * (1 - alpha)) / len(sc0), 1.0), method="higher")
            q1 = np.quantile(sc1, min(np.ceil((len(sc1) + 1) * (1 - alpha)) / len(sc1), 1.0), method="higher")
            ps_mon = np.column_stack([
                (1.0 - p2_cal_eval[:, 0]) <= q0,
                (1.0 - p2_cal_eval[:, 1]) <= q1
            ])
            agg["mondrian_calibrated"].append(eval_prediction_sets(ps_mon, p2_cal_eval, y_eval))

        for m in methods:
            df_m = pd.DataFrame(agg[m])
            summary[m][f"alpha_{alpha:.2f}"] = {k: round(float(df_m[k].mean()), 4) for k in df_m.columns}

    output = {
        "brier_raw": round(float(brier_score_loss(y_all, oof_raw_probs)), 4),
        "brier_platt": round(float(np.mean(brier_platt_list)), 4),
        "baseline_raw_mlp": baseline,
        "conformal_comparison": summary
    }
    print(f"\nBrier Score (Calibration Error): Raw MLP = {output['brier_raw']} -> Platt Scaled = {output['brier_platt']}")
    print("Baseline Tuned MLP:", baseline)
    for m in methods:
        print(f"\n--- Method: {m} ---")
        for a, vals in summary[m].items():
            print(f"  {a}: {vals}")

    # Plot Comparison: Precision, Recall, F1, Acceptance Rate across alphas
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    a_labels = ["α=0.05", "α=0.10", "α=0.15", "α=0.20"]
    a_keys = [f"alpha_{a:.2f}" for a in alphas]
    x = np.arange(len(alphas))

    configs = [
        ("standard_raw", "Standard Conformal (Raw MLP)", "#6C757D", "--", "s"),
        ("platt_calibrated", "Platt Scaling + Conformal", "#003366", "-", "o"),
        ("mondrian_calibrated", "Platt + Mondrian (Class-Cond.)", "#C51230", "-", "^"),
    ]

    metrics_to_plot = [
        ("prec", "Precision (Lớp Mắt Xanh)", axes[0]),
        ("f1", "F1-Score (Lớp Mắt Xanh)", axes[1]),
        ("acc_rate", "Tỷ lệ chấp nhận kết luận (Acceptance)", axes[2]),
    ]

    for mkey, mtitle, ax in metrics_to_plot:
        for method_id, label, color, ls, marker in configs:
            vals = [summary[method_id][ak][mkey] for ak in a_keys]
            ax.plot(x, vals, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.2, markersize=7)
        if mkey in ["prec", "f1"]:
            base_v = baseline["precision_blue"] if mkey == "prec" else baseline["f1_blue"]
            ax.axhline(base_v, color="green", linestyle=":", linewidth=1.6, label=f"Baseline MLP ({base_v:.3f})")
        ax.set_title(mtitle, fontweight="bold", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(a_labels, fontsize=9.5)
        ax.set_ylim(0.3, 1.03)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="lower left")

    plt.suptitle("So Sánh Hiệu Quả Platt Scaling & Mondrian Conformal Trên Dữ Liệu Chó Siêu Lệch Lớp (3.9%)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "conformal_calibrated_comparison.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()

    json_path = os.path.join(OUT_DIR, "dog_calibrated_conformal_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved calibrated results to {json_path}")


if __name__ == "__main__":
    main()
