#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BATADAL – GNN-CNN (GCN over features + Temporal 1D-CNN) — ready-to-run + debug
- Label: ATT_FLAG (0/1)
- Time: DATETIME (sorting)
- Robust scaling, sliding window (≥1 attack in a window -> 1)
- Time-ordered split (train/val/test)
- Graph: feature-as-node, k-NN (by |corr|) from TRAIN ONLY
- Model: GCN (spatial) -> global node pooling -> 1D-CNN (temporal) -> FC
- Class weights (balanced); early-best by val F1
- Saves: metrics CSV, ROC/PR PNG, model .pt
"""

import os, sys, random, warnings
from io import StringIO
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import RobustScaler, MinMaxScaler, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve, classification_report)

# =========================
# CONFIG (yalnızca burayı düzenle)
# =========================
CONFIG = {
    "BATADAL_PATH": r"C:/Users/Asus/Downloads/batadal.csv",  # <-- kendi yolun
    "TIME_COL": "DATETIME",
    "LABEL_COL": "ATT_FLAG",

    # Pencereleme
    "WINDOW": 256,
    "STRIDE": 64,

    # Split
    "TEST_RATIO": 0.2,
    "VAL_RATIO": 0.2,

    # Ölçekleyici
    "SCALER": "robust",  # robust|minmax|standard

    # Grafik kurulum (train verisinden)
    "GRAPH_K": 8,              # her düğüm için en güçlü k kenar
    "GRAPH_SELF_LOOP": True,   # I ekle
    "GRAPH_EPS": 1e-6,         # nümerik

    # GCN + Temporal CNN hiperparametreleri
    "GCN_HIDDEN": 64,
    "GCN_LAYERS": 2,           # 1 veya 2
    "DROP_GCN": 0.1,

    "TEMP_CNN_CH": 128,
    "DROP_TEMP": 0.2,

    # Eğitim hiperparametreleri
    "EPOCHS": 15,
    "BATCH": 128,
    "LR": 1e-3,
    "WEIGHT_DECAY": 1e-4,
    "CLASS_WEIGHT": "balanced",  # None | "balanced"

    "SEED": 42
}
# =========================

# ---- Out dir: script’in yanına /reports (Spyder/runfile uyumlu) ----
def _script_dir():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        return os.getcwd()

OUT_DIR = os.path.join(_script_dir(), "reports")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Seeds ----
np.random.seed(CONFIG["SEED"])
random.seed(CONFIG["SEED"])

# ---------- Güvenli CSV okuma ----------
def read_csv_any(path):
    encodings = ["utf-8", "utf-8-sig", "cp1254", "iso-8859-9", "latin1"]
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, engine="python")
        except Exception:
            continue
    with open(path, "rb") as f:
        raw = f.read()
    txt = raw.decode("latin1", errors="replace")
    return pd.read_csv(StringIO(txt), engine="python")

# ---------- Yardımcılar ----------
def make_scaler(name):
    if name == "robust":  return RobustScaler()
    if name == "minmax":  return MinMaxScaler()
    return StandardScaler()

def windowize(X, y, win=256, stride=64):
    Xw, yw = [], []
    T = len(X)
    for s in range(0, T - win + 1, stride):
        e = s + win
        Xw.append(X[s:e])
        yw.append(int(np.max(y[s:e])))
    if not Xw:
        return np.empty((0, win, X.shape[1])), np.empty((0,), dtype=int)
    return np.stack(Xw), np.array(yw, dtype=int)

def time_split(X, y, test_ratio=0.2, val_ratio=0.2):
    T = len(X)
    test_n = int(T * test_ratio)
    trainval = T - test_n
    val_n = int(trainval * val_ratio)
    Xtr, ytr = X[:trainval - val_n], y[:trainval - val_n]
    Xva, yva = X[trainval - val_n:trainval], y[trainval - val_n:trainval]
    Xte, yte = X[trainval:], y[trainval:]
    return Xtr, ytr, Xva, yva, Xte, yte

def eval_metrics(y_true, y_score, thr=0.5):
    y_pred = (y_score >= thr).astype(int)
    out = {
        "acc":  float(accuracy_score(y_true, y_pred)),
        "prec": float(precision_score(y_true, y_pred, zero_division=0)),
        "rec":  float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":   float(f1_score(y_true, y_pred, zero_division=0))
    }
    try: out["auroc"] = float(roc_auc_score(y_true, y_score))
    except: out["auroc"] = float("nan")
    try: out["aupr"]  = float(average_precision_score(y_true, y_score))
    except: out["aupr"]  = float("nan")
    return out

def plot_curves(y_true, y_score, prefix):
    if len(np.unique(y_true)) < 2:
        print(f"[plot] '{prefix}': test set tek sınıf — ROC/PR çizilmedi.")
        return []
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)

    roc_path = os.path.join(OUT_DIR, f"{prefix}_ROC.png")
    pr_path  = os.path.join(OUT_DIR, f"{prefix}_PR.png")

    plt.figure()
    plt.plot(fpr, tpr, linewidth=2)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"{prefix} ROC")
    plt.grid(True); plt.savefig(roc_path, dpi=150); plt.close()

    plt.figure()
    plt.plot(rec, prec, linewidth=2)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{prefix} PR")
    plt.grid(True); plt.savefig(pr_path, dpi=150); plt.close()

    return [roc_path, pr_path]

# ---------- Graph inşa: train verisinden k-NN corr ----------
def build_graph_knn_corr(X_train_full, k=8, self_loop=True, eps=1e-6):
    """
    X_train_full: np.ndarray shape (T, F) — train pencerelemeden ÖNCE, ölçeklenmiş
    1) |corr| matrisi
    2) her düğüm için en güçlü k komşu
    3) simetrik A, sonra A_hat = D^{-1/2} (A + I?) D^{-1/2}
    """
    F = X_train_full.shape[1]
    C = np.corrcoef(X_train_full, rowvar=False)    # (F,F)
    C = np.nan_to_num(C, nan=0.0)
    W = np.abs(C)
    np.fill_diagonal(W, 0.0)

    # k en büyük komşu
    A = np.zeros_like(W)
    idx = np.argsort(-W, axis=1)[:, :min(k, F-1)]
    rows = np.arange(F)[:, None]
    A[rows, idx] = W[rows, idx]

    # simetrikleştir
    A = np.maximum(A, A.T)
    if self_loop:
        A[np.arange(F), np.arange(F)] = 1.0

    # normalize: A_hat = D^{-1/2} A D^{-1/2}
    d = A.sum(axis=1) + eps
    D_inv_sqrt = np.diag(1.0 / np.sqrt(d))
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt
    return A_hat.astype(np.float32)

# =========================
# PyTorch: Basit GCN katmanı (torch_geometric yok)
# =========================
def make_model_and_graph(n_features, A_hat_np):
    import torch
    import torch.nn as nn

    A_hat = torch.tensor(A_hat_np)  # (F,F)

    class SimpleGCN(nn.Module):
        def __init__(self, in_dim, out_dim, A_norm):
            super().__init__()
            self.A = A_norm  # (F,F)
            self.lin = nn.Linear(in_dim, out_dim, bias=False)
            self.act = nn.ReLU()
        def forward(self, H):  # H: (B, W, F, d_in) veya (B, F, d_in)
            # vektörize: her zaman adımı bağımsız; A @ H (node-dim) -> (B, W, F, d_in)
            if H.dim() == 4:
                # (F,F) x (B,W,F,d) -> (B,W,F,d)
                H_mixed = torch.einsum("ij,bwjd->bw id", self.A, H)  # (B,W,F,d)
            else:
                H_mixed = torch.einsum("ij,bjd->bid", self.A, H)     # (B,F,d)
            Z = self.lin(H_mixed)                                     # projeksiyon
            return self.act(Z)

    class GNNCNN(nn.Module):
        def __init__(self, n_feat, A_norm, gcn_hidden=64, gcn_layers=2,
                     temp_ch=128, drop_gcn=0.1, drop_temp=0.2):
            super().__init__()
            self.A = A_norm
            self.gcn_layers = gcn_layers

            # GCN giriş: her node özelliği skalar -> d_in=1
            self.gcn1 = SimpleGCN(1, gcn_hidden, self.A)
            self.drop1 = nn.Dropout(drop_gcn)
            if gcn_layers == 2:
                self.gcn2 = SimpleGCN(gcn_hidden, gcn_hidden, self.A)
                self.drop2 = nn.Dropout(drop_gcn)
            else:
                self.gcn2 = None

            # Temporal CNN — node'larda global pooling (mean) sonrası
            self.temp = nn.Sequential(
                nn.Conv1d(gcn_hidden, temp_ch, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.BatchNorm1d(temp_ch),
                nn.Conv1d(temp_ch, temp_ch, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Dropout(drop_temp),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(temp_ch, 2)
            )

        def forward(self, x):  # x: (B, W, F)  ölçeklenmiş pencere
            B, W, F = x.shape
            # d_in=1 ekle -> (B,W,F,1)
            H = x.unsqueeze(-1)
            H = self.gcn1(H)         # (B,W,F,h)
            H = self.drop1(H)
            if self.gcn2 is not None:
                H = self.gcn2(H)     # (B,W,F,h)
                H = self.drop2(H)

            # Node pooling (mean over F): (B,W,h)
            Hp = H.mean(dim=2)
            # Temporal CNN için (B, C=h, T=W)
            Ht = Hp.permute(0,2,1).contiguous()
            logits = self.temp(Ht)   # (B,2)
            return logits

    model = GNNCNN(
        n_feat=n_features,
        A_norm=A_hat,
        gcn_hidden=CONFIG["GCN_HIDDEN"],
        gcn_layers=CONFIG["GCN_LAYERS"],
        temp_ch=CONFIG["TEMP_CNN_CH"],
        drop_gcn=CONFIG["DROP_GCN"],
        drop_temp=CONFIG["DROP_TEMP"]
    )
    return model, A_hat
# =========================

def main():
    # --- Torch kontrol ---
    try:
        import torch
        from torch.utils.data import TensorDataset, DataLoader
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception:
        print("ERROR: PyTorch yok. Kur: pip install torch torchvision torchaudio")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("PyTorch device:", device)

    # --- Veri yükleme ---
    path = CONFIG["BATADAL_PATH"]
    if not os.path.exists(path):
        print("ERROR: Dosya bulunamadı:", path)
        sys.exit(1)

    print("CSV yükleniyor:", path)
    df = read_csv_any(path)
    print("Veri boyutu:", df.shape)
    print("İlk sütunlar:", df.columns.tolist()[:20])

    # Zaman sırası
    tcol = CONFIG["TIME_COL"]
    if tcol in df.columns:
        try:
            df[tcol] = pd.to_datetime(df[tcol], errors="coerce")
            df = df.sort_values(tcol).reset_index(drop=True)
        except Exception:
            pass

    # Etiket
    ycol = CONFIG["LABEL_COL"]
    if ycol not in df.columns:
        print(f"ERROR: Etiket sütunu '{ycol}' yok! Sütunlar:", df.columns.tolist())
        sys.exit(1)

    # Sayısal + label
    df_num = df.select_dtypes(include=[np.number]).copy()
    if ycol not in df_num.columns:
        df_num[ycol] = df[ycol].astype(int)

    y = df_num[ycol].astype(int).values
    X = df_num.drop(columns=[ycol]).fillna(method="ffill").fillna(method="bfill").fillna(0).values
    feat_names = df_num.drop(columns=[ycol]).columns.to_numpy()
    print("Sayısal X şekli:", X.shape, " y şekli:", y.shape, " #feat:", len(feat_names))

    if X.shape[0] < CONFIG["WINDOW"]:
        print("ERROR: Veri pencere uzunluğundan küçük. WINDOW değerini küçült.")
        sys.exit(1)

    # Ölçekleme
    scaler = make_scaler(CONFIG["SCALER"])
    Xs = scaler.fit_transform(X)

    # --- Pencereleme ---
    W, S = CONFIG["WINDOW"], CONFIG["STRIDE"]
    print(f"Pencereleme: window={W}, stride={S}")
    Xw, yw = windowize(Xs, y, win=W, stride=S)
    print("Pencere sayısı:", len(Xw), "Sınıf dağılımı:", np.bincount(yw) if len(yw) else [])

    # --- Split ---
    Xtr, ytr, Xva, yva, Xte, yte = time_split(Xw, yw, test_ratio=CONFIG["TEST_RATIO"], val_ratio=CONFIG["VAL_RATIO"])
    print("Split -> train:", Xtr.shape, "val:", Xva.shape, "test:", Xte.shape)
    if len(Xte) == 0:
        print("ERROR: Test set boş.")
        sys.exit(1)

    # --- Graph inşa: train tam seriden (pencere öncesi) — sızıntı yok ---
    #   Train indeksleri penceresiz olarak: ilk (len(Xs) - test_len*stride?) yerine
    #   pratik yaklaşım: pencere sonrası train pencerelerinin kapsadığı ilk segmentleri baz al
    #   Basit ve sızıntısız yol: split öncesi seri uzunluğunun ilk % (1-TEST_RATIO) kısmını al
    T = Xs.shape[0]
    T_train = int((1.0 - CONFIG["TEST_RATIO"]) * T)
    X_train_full = Xs[:T_train, :]  # (T_train, F)
    A_hat = build_graph_knn_corr(X_train_full, k=CONFIG["GRAPH_K"],
                                 self_loop=CONFIG["GRAPH_SELF_LOOP"],
                                 eps=CONFIG["GRAPH_EPS"])

    # --- Torch tensörleri (B, W, F)
    import torch
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    yva_t = torch.tensor(yva, dtype=torch.long)
    yte_t = torch.tensor(yte, dtype=torch.long)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr_t, ytr_t),
        batch_size=CONFIG["BATCH"], shuffle=True
    )
    val_loader   = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xva_t, yva_t),
        batch_size=CONFIG["BATCH"], shuffle=False
    )
    test_loader  = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xte_t, yte_t),
        batch_size=CONFIG["BATCH"], shuffle=False
    )

    # --- Model ---
    n_features = Xtr.shape[2]
    model, A_hat_t = make_model_and_graph(n_features, A_hat)
    model = model.to(device)
    # A_hat tensor'ı modele zaten kopyalandı; device'ta matmul için taşıyalım:
    for m in model.modules():
        if hasattr(m, "A"):
            m.A = A_hat_t.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["LR"], weight_decay=CONFIG["WEIGHT_DECAY"])

    # Class weights
    weight = None
    if CONFIG["CLASS_WEIGHT"] == "balanced":
        n0 = max(1, int((ytr == 0).sum()))
        n1 = max(1, int((ytr == 1).sum()))
        N  = n0 + n1
        w0 = N / (2.0 * n0)
        w1 = N / (2.0 * n1)
        weight = torch.tensor([w0, w1], dtype=torch.float32, device=device)
        print(f"Class weights -> w0={w0:.3f}, w1={w1:.3f}")

    import torch.nn as nn
    criterion = nn.CrossEntropyLoss(weight=weight)

    # ---- Eğitim + en iyi val F1 seçimi ----
    from sklearn.metrics import f1_score

    def forward_logits_and_probs(m, xb):
        xb = xb.to(device)           # (B, W, F)
        logits = m(xb)               # (B,2)
        probs  = torch.softmax(logits, dim=1)[:, 1]
        return logits, probs

    best_f1, best_state = -1.0, None
    for ep in range(1, CONFIG["EPOCHS"]+1):
        model.train()
        for xb, yb in train_loader:
            logits, _ = forward_logits_and_probs(model, xb)
            loss = criterion(logits, yb.to(device))
            opt.zero_grad(); loss.backward(); opt.step()

        # validation
        model.eval()
        if len(yva_t) > 0 and len(np.unique(yva)) > 1:
            ys, ysco = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    _, probs = forward_logits_and_probs(model, xb)
                    ysco.append(probs.cpu().numpy())
                    ys.append(yb.numpy())
            yv = np.concatenate(ys) if ys else np.array([])
            sv = np.concatenate(ysco) if ysco else np.array([])
            if yv.size > 0:
                f1v = f1_score(yv, (sv >= 0.5).astype(int), zero_division=0)
                if f1v > best_f1:
                    best_f1 = f1v
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        print(f"[Epoch {ep:02d}] best_val_f1={best_f1:.4f}")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # ---- Test ----
    model.eval()
    ys, ysco = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            _, probs = forward_logits_and_probs(model, xb)
            ysco.append(probs.cpu().numpy())
            ys.append(yb.numpy())
    y_true  = np.concatenate(ys)
    y_score = np.concatenate(ysco)

    metrics = eval_metrics(y_true, y_score, thr=0.5)
    print("\n=== TEST METRİKLERİ (BATADAL - GNN_CNN) ===")
    for k, v in metrics.items():
        print(f"{k:>8s}: {v:.4f}")
    print("\nClassification Report (thr=0.5):\n",
          classification_report(y_true, (y_score>=0.5).astype(int), zero_division=0))

    # ---- Kayıtlar ----
    metrics_path = os.path.join(OUT_DIR, "metrics_batadal_gnncnn.csv")
    pd.DataFrame([{"dataset":"BATADAL","model":"GNN_CNN", **metrics}]).to_csv(metrics_path, index=False)
    figs = plot_curves(y_true, y_score, "BATADAL_GNN_CNN")

    model_path = os.path.join(OUT_DIR, "batadal_gnncnn_state.pt")
    try:
        import torch
        torch.save(model.state_dict(), model_path)
    except Exception as e:
        print("Model kaydetme hatası:", e)

    # --- Final: oluşan dosyaları yazdır ve klasörü aç ---
    print("\n=== OLUŞAN DOSYALAR ===")
    created = [p for p in [metrics_path, *figs, model_path] if os.path.exists(p)]
    if created:
        for p in created: print("✔", p)
    else:
        print("⚠ Hiçbir çıktı bulunamadı. Logları yukarıda kontrol et.")

    try:
        os.startfile(OUT_DIR)  # Windows
        print("Klasör açıldı ->", OUT_DIR)
    except Exception:
        print("Klasör yolu:", OUT_DIR)

if __name__ == "__main__":
    main()
