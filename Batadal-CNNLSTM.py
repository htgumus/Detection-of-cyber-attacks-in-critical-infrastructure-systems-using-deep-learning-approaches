#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BATADAL – CNN-LSTM (PyTorch) — v2 fixed (ready-to-run + debug)
- Label: ATT_FLAG (0/1)
- Time: DATETIME (sıralama)
- Robust scaling, sliding window (≥1 saldırı -> 1)
- Time-ordered split (train/val/test)
- CNN(1D) + LSTM; class weights (balanced); early-best by val F1
- Saves: metrics CSV, ROC/PR PNG, model .pt
- Debug: oluşan dosyaları listeler ve klasörü Windows’ta açar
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

# -----------------------
# CONFIG (yalnızca burayı düzenle)
# -----------------------
CONFIG = {
    "BATADAL_PATH": r"C:/Users/Asus/Downloads/batadal.csv",  # <-- kendi yolun
    "TIME_COL": "DATETIME",
    "LABEL_COL": "ATT_FLAG",

    # pencereleme
    "WINDOW": 256,
    "STRIDE": 64,

    # split
    "TEST_RATIO": 0.2,
    "VAL_RATIO": 0.2,

    # ölçekleyici
    "SCALER": "robust",     # robust|minmax|standard

    # eğitim hiperparametreleri
    "EPOCHS": 15,
    "BATCH": 128,
    "LR": 1e-3,
    "WEIGHT_DECAY": 1e-4,
    "DROP_CNN": 0.2,
    "CLASS_WEIGHT": "balanced",  # None|"balanced"

    # LSTM ayarları
    "LSTM_HIDDEN": 128,
    "LSTM_LAYERS": 1,
    "LSTM_BIDIR": True,

    "SEED": 42
}
# -----------------------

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

# ---------- PyTorch Model: CNN + LSTM ----------
def build_cnn_lstm(n_features, drop_cnn=0.2, lstm_hidden=128, lstm_layers=1, bidir=True):
    import torch         # <-- v2 fix: torch burada da import
    import torch.nn as nn
    class CNNLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            # CNN blokları zaman ekseninde (input: B,C=features,T)
            k1 = 5; p1 = k1 // 2
            k2 = 5; p2 = k2 // 2
            self.cnn = nn.Sequential(
                nn.Conv1d(n_features, 64, kernel_size=k1, padding=p1),
                nn.ReLU(),
                nn.BatchNorm1d(64),
                nn.Conv1d(64, 64, kernel_size=k2, padding=p2),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),  # T -> T/2

                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm1d(128),
                nn.Dropout(drop_cnn),

                nn.Conv1d(128, 128, kernel_size=3, padding=1),
                nn.ReLU()
            )
            # LSTM: input_size = CNN çıkış kanalı (128)
            self.lstm = nn.LSTM(
                input_size=128,
                hidden_size=lstm_hidden,
                num_layers=lstm_layers,
                batch_first=True,
                bidirectional=bidir
            )
            out_dim = lstm_hidden * (2 if bidir else 1)
            self.head = nn.Sequential(
                nn.Linear(out_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 2)
            )
        def forward(self, x):  # x: (B, F, W)
            z = self.cnn(x)          # (B, 128, T')
            z = z.permute(0, 2, 1)   # (B, T', 128)
            lstm_out, (h_n, c_n) = self.lstm(z)
            # Son layer'ın h'sini kullan (bidirectional ise iki yönü birleştir)
            if self.lstm.bidirectional:
                h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (B, 2H)
            else:
                h_last = h_n[-1]                                # (B, H)
            logits = self.head(h_last)                          # (B,2)
            return logits
    return CNNLSTM()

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
    print("Sayısal X şekli:", X.shape, " y şekli:", y.shape)

    if X.shape[0] < CONFIG["WINDOW"]:
        print("ERROR: Veri pencere uzunluğundan küçük. WINDOW değerini küçült.")
        sys.exit(1)

    # Ölçekleme
    scaler = make_scaler(CONFIG["SCALER"])
    Xs = scaler.fit_transform(X)

    # Pencereleme
    W, S = CONFIG["WINDOW"], CONFIG["STRIDE"]
    print(f"Pencereleme: window={W}, stride={S}")
    Xw, yw = windowize(Xs, y, win=W, stride=S)
    print("Pencere sayısı:", len(Xw), "Sınıf dağılımı:", np.bincount(yw) if len(yw) else [])

    # Split
    Xtr, ytr, Xva, yva, Xte, yte = time_split(Xw, yw, test_ratio=CONFIG["TEST_RATIO"], val_ratio=CONFIG["VAL_RATIO"])
    print("Split -> train:", Xtr.shape, "val:", Xva.shape, "test:", Xte.shape)
    if len(Xte) == 0:
        print("ERROR: Test set boş.")
        sys.exit(1)

    # Tensörler (B, W, F) -> CNN girişinde (B, F, W)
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

    # Model
    n_features = Xtr.shape[2]
    model = build_cnn_lstm(
        n_features,
        drop_cnn=CONFIG["DROP_CNN"],
        lstm_hidden=CONFIG["LSTM_HIDDEN"],
        lstm_layers=CONFIG["LSTM_LAYERS"],
        bidir=CONFIG["LSTM_BIDIR"]
    ).to(device)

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
        # xb: (B, W, F) -> (B, F, W)
        xb = xb.permute(0,2,1).to(device)
        logits = m(xb)                         # (B,2)
        probs  = torch.softmax(logits, dim=1)[:,1]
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
    print("\n=== TEST METRİKLERİ (BATADAL - CNN_LSTM v2) ===")
    for k, v in metrics.items():
        print(f"{k:>8s}: {v:.4f}")
    print("\nClassification Report (thr=0.5):\n",
          classification_report(y_true, (y_score>=0.5).astype(int), zero_division=0))

    # ---- Kayıtlar ----
    metrics_path = os.path.join(OUT_DIR, "metrics_batadal_cnnlstm.csv")
    pd.DataFrame([{"dataset":"BATADAL","model":"CNN_LSTM", **metrics}]).to_csv(metrics_path, index=False)
    figs = plot_curves(y_true, y_score, "BATADAL_CNN_LSTM")

    model_path = os.path.join(OUT_DIR, "batadal_cnnlstm_state.pt")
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
