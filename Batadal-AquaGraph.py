#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BATADAL – AquaGraph-TConv v3 (Multi-scale Temporal Graph Convolution) — fixed & ready-to-run
- Girdi CSV: ... , ATT_FLAG (0/1). DATETIME varsa zaman sıralaması yapılır.
- Pipeline: ölçekle -> sliding window (≥1 saldırı -> 1) -> time-ordered split
- Graph: feature-as-node, |corr| k-NN (YALNIZCA TRAIN) -> A_hat
- Model: 1. blok GraphMix + MS Dilated TConv, diğer bloklar sadece MS Dilated TConv
- Class weights (balanced) + best-by-val F1
- Çıktılar: ./reports/ altında metrics CSV, ROC/PR PNG, model .pt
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
# CONFIG — sadece burayı düzenle
# =========================
CONFIG = {
    "BATADAL_PATH": r"C:/Users/Asus/Downloads/batadal.csv",  # <-- KENDİ YOLUN
    "TIME_COL": "DATETIME",
    "LABEL_COL": "ATT_FLAG",

    # Pencereleme
    "WINDOW": 256,
    "STRIDE": 64,

    # Split (time-ordered)
    "TEST_RATIO": 0.20,
    "VAL_RATIO": 0.20,

    # Ölçekleyici
    "SCALER": "robust",   # robust|minmax|standard

    # Graph (TRAIN ONLY)
    "GRAPH_K": 8,
    "GRAPH_SELF_LOOP": True,
    "GRAPH_EPS": 1e-6,

    # AquaGraph-TConv mimarisi
    "LAYERS": 3,
    "HIDDEN": 128,
    "DROP_GRAPH": 0.10,
    "DROP_TEMP": 0.20,
    "DILATIONS": [1, 2, 4, 8],
    "KERNEL": 3,

    # Eğitim
    "EPOCHS": 15,
    "BATCH": 128,
    "LR": 1e-3,
    "WEIGHT_DECAY": 1e-4,
    "CLASS_WEIGHT": "balanced",   # None | "balanced"

    "SEED": 42
}

# ---- Output folder ----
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

# ---------- CSV okuma ----------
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

    plt.figure(); plt.plot(fpr, tpr, linewidth=2)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"{prefix} ROC")
    plt.grid(True); plt.savefig(roc_path, dpi=150); plt.close()

    plt.figure(); plt.plot(rec, prec, linewidth=2)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{prefix} PR")
    plt.grid(True); plt.savefig(pr_path, dpi=150); plt.close()

    return [roc_path, pr_path]

# ---------- Graph inşa (TRAIN ONLY) ----------
def build_graph_knn_corr(X_train_full, k=8, self_loop=True, eps=1e-6):
    F = X_train_full.shape[1]
    C = np.corrcoef(X_train_full, rowvar=False)    # (F,F)
    C = np.nan_to_num(C, nan=0.0)
    W = np.abs(C)
    np.fill_diagonal(W, 0.0)
    # k en güçlü komşu
    A = np.zeros_like(W)
    idx = np.argsort(-W, axis=1)[:, :min(k, F-1)]
    rows = np.arange(F)[:, None]
    A[rows, idx] = W[rows, idx]
    # simetrikleştir
    A = np.maximum(A, A.T)
    if self_loop:
        A[np.arange(F), np.arange(F)] = 1.0
    # normalize A_hat = D^{-1/2} A D^{-1/2}
    d = A.sum(axis=1) + eps
    D_inv_s = np.diag(1.0 / np.sqrt(d))
    A_hat = D_inv_s @ A @ D_inv_s
    return A_hat.astype(np.float32)

# =========================
# AquaGraph-TConv Model
# =========================
def make_aquagraph_tconv(n_features, A_hat_np, hidden=128, layers=3,
                         dilations=(1,2,4,8), ksize=3, drop_g=0.1, drop_t=0.2):
    import torch
    import torch.nn as nn

    A_hat = torch.tensor(A_hat_np)  # (F,F)

    class GraphMix(nn.Module):
        """
        Basit GCN-like karışım:  H' = σ( A_hat @ H @ W )
        H: (B,W,F,C) veya (B,F,C) — C girişte 1.
        """
        def __init__(self, in_ch, out_ch, A_norm):
            super().__init__()
            self.A = A_norm
            self.lin = nn.Linear(in_ch, out_ch, bias=False)
            self.act = nn.ReLU()
        def forward(self, H):
            F = self.A.shape[0]
            if H.dim() == 4:   # (B,W,F,C)
                assert H.shape[2] == F, f"Feature mismatch: H.shape[2]={H.shape[2]} vs A={F}"
                Hmix = torch.einsum("ij,bwjd->bwid", self.A, H)  # (B,W,F,C)  << düzeltildi
            else:              # (B,F,C)
                assert H.shape[1] == F, f"Feature mismatch: H.shape[1]={H.shape[1]} vs A={F}"
                Hmix = torch.einsum("ij,bjd->bid", self.A, H)    # (B,F,C)
            return self.act(self.lin(Hmix))

    class MS_TConv(nn.Module):
        """
        Çok ölçekli (dilated) temporal konvolüsyonlar + residual.
        Girdi: (B,T,C) -> Çıktı: (B,T,C)
        """
        def __init__(self, ch, dilations, ksize, drop):
            super().__init__()
            self.branches = nn.ModuleList()
            for d in dilations:
                self.branches.append(
                    nn.Sequential(
                        nn.Conv1d(ch, ch, kernel_size=ksize, dilation=d,
                                  padding=((ksize-1)//2)*d, bias=True),
                        nn.ReLU(),
                        nn.BatchNorm1d(ch),
                    )
                )
            self.mix = nn.Sequential(
                nn.Conv1d(ch*len(dilations), ch, kernel_size=1),
                nn.ReLU(),
                nn.Dropout(drop)
            )
        def forward(self, x):  # (B,T,C)
            xt = x.permute(0,2,1).contiguous()    # (B,C,T)
            outs = [b(xt) for b in self.branches] # [(B,C,T), ...]
            cat = torch.cat(outs, dim=1)          # (B,C*branches,T)
            y = self.mix(cat)                     # (B,C,T)
            y = y.permute(0,2,1).contiguous()     # (B,T,C)
            return x + y                          # residual

    class AquaBlock(nn.Module):
        """
        first_layer=True  -> GraphMix + node-mean + MS_TConv
        first_layer=False -> sadece MS_TConv (giriş zaten (B,W,hidden))
        """
        def __init__(self, n_feat, ch, A_norm, dilations, ksize, drop_g, drop_t, first_layer: bool):
            super().__init__()
            self.first = first_layer
            if self.first:
                self.gmix = GraphMix(1, ch, A_norm)
                self.drop_g = nn.Dropout(drop_g)
            else:
                self.gmix = None
                self.drop_g = None
            self.tconv = MS_TConv(ch, dilations, ksize, drop_t)

        def forward(self, x):
            if self.first:
                # x: (B,W,F)
                z = x.unsqueeze(-1)   # (B,W,F,1)
                z = self.gmix(z)      # (B,W,F,ch)
                z = self.drop_g(z)
                z = z.mean(dim=2)     # node pooling -> (B,W,ch)
                z = self.tconv(z)     # (B,W,ch)
                return z
            else:
                # x: (B,W,ch) — doğrudan temporal konv
                return self.tconv(x)

    class Head(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(ch, ch, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Dropout(0.1),
                nn.Linear(ch, 2)
            )
        def forward(self, z):   # (B,W,ch)
            zt = z.permute(0,2,1).contiguous()  # (B,ch,W)
            return self.net(zt)                 # (B,2)

    class AquaGraphTConv(nn.Module):
        def __init__(self, n_feat, A_norm, ch, layers, dilations, ksize, drop_g, drop_t):
            super().__init__()
            self.A = A_norm
            blocks = []
            # 1. blok: GraphMix + TConv
            blocks.append(AquaBlock(n_feat, ch, self.A, dilations, ksize, drop_g, drop_t, first_layer=True))
            # Sonraki bloklar: sadece TConv
            for _ in range(max(0, layers-1)):
                blocks.append(AquaBlock(n_feat, ch, self.A, dilations, ksize, drop_g, drop_t, first_layer=False))
            self.blocks = nn.ModuleList(blocks)
            self.head = Head(ch)
        def forward(self, x):  # x: (B,W,F)
            z = x
            for b in self.blocks:
                z = b(z)       # ilk blok (B,W,F)->(B,W,ch), sonra (B,W,ch)->(B,W,ch)
            logits = self.head(z)
            return logits

    model = AquaGraphTConv(
        n_feat=n_features,
        A_norm=A_hat,
        ch=hidden,
        layers=layers,
        dilations=dilations,
        ksize=ksize,
        drop_g=drop_g,
        drop_t=drop_t
    )
    return model, A_hat

# =========================
# Ana akış
# =========================
def main():
    # --- Torch kontrol ---
    try:
        import torch
        from torch.utils.data import TensorDataset, DataLoader
        import torch.nn as nn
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
    print("Sayısal X:", X.shape, "  y:", y.shape)

    if X.shape[0] < CONFIG["WINDOW"]:
        print("ERROR: Veri pencere uzunluğundan küçük. WINDOW küçült.")
        sys.exit(1)

    # Ölçekleme
    scaler = make_scaler(CONFIG["SCALER"])
    Xs = scaler.fit_transform(X)

    # --- Pencereleme ---
    W, S = CONFIG["WINDOW"], CONFIG["STRIDE"]
    print(f"Pencereleme: window={W}, stride={S}")
    Xw, yw = windowize(Xs, y, win=W, stride=S)
    print("Pencere sayısı:", len(Xw), "  Sınıf dağılımı:", np.bincount(yw) if len(yw) else [])

    # --- Split ---
    Xtr, ytr, Xva, yva, Xte, yte = time_split(Xw, yw, test_ratio=CONFIG["TEST_RATIO"], val_ratio=CONFIG["VAL_RATIO"])
    print("Split -> train:", Xtr.shape, "  val:", Xva.shape, "  test:", Xte.shape)
    if len(Xte) == 0:
        print("ERROR: Test set boş.")
        sys.exit(1)

    # --- Graph inşa (TRAIN ONLY, leakage yok) ---
    T = Xs.shape[0]
    T_train = int((1.0 - CONFIG["TEST_RATIO"]) * T)
    X_train_full = Xs[:T_train, :]  # (T_train, F)
    A_hat = build_graph_knn_corr(
        X_train_full,
        k=CONFIG["GRAPH_K"],
        self_loop=CONFIG["GRAPH_SELF_LOOP"],
        eps=CONFIG["GRAPH_EPS"]
    )

    # --- Torch tensörleri (B, W, F) ---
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
    model, A_hat_t = make_aquagraph_tconv(
        n_features, A_hat,
        hidden=CONFIG["HIDDEN"],
        layers=CONFIG["LAYERS"],
        dilations=tuple(CONFIG["DILATIONS"]),
        ksize=CONFIG["KERNEL"],
        drop_g=CONFIG["DROP_GRAPH"],
        drop_t=CONFIG["DROP_TEMP"]
    )
    model = model.to(device)
    # A_hat'ı device'a taşı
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
        xb = xb.to(device)                  # (B, W, F)
        logits = m(xb)                      # (B,2)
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
                    ysco.append(probs.cpu().numpy()); ys.append(yb.numpy())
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
            ysco.append(probs.cpu().numpy()); ys.append(yb.numpy())
    y_true  = np.concatenate(ys)
    y_score = np.concatenate(ysco)

    metrics = eval_metrics(y_true, y_score, thr=0.5)
    print("\n=== TEST METRİKLERİ (BATADAL - AquaGraph_TConv v3) ===")
    for k, v in metrics.items():
        print(f"{k:>8s}: {v:.4f}")
    print("\nClassification Report (thr=0.5):\n",
          classification_report(y_true, (y_score>=0.5).astype(int), zero_division=0))

    # ---- Kayıtlar ----
    metrics_path = os.path.join(OUT_DIR, "metrics_batadal_aquagraph_tconv.csv")
    pd.DataFrame([{"dataset":"BATADAL","model":"AquaGraph_TConv", **metrics}]).to_csv(metrics_path, index=False)
    figs = plot_curves(y_true, y_score, "BATADAL_AquaGraph_TConv")

    model_path = os.path.join(OUT_DIR, "batadal_aquagraph_tconv_state.pt")
    try:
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
