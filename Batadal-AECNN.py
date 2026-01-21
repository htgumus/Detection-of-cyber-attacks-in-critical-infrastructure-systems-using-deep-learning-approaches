#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BATADAL – AE-CNN (Conv1D Autoencoder + CNN Classifier) — ready-to-run + debug
- Label: ATT_FLAG (0/1)
- Time: DATETIME (sorting)
- Robust scaling, sliding window (≥1 attack -> 1)
- Time-ordered split (train/val/test)
- STAGE-1: Conv1D Autoencoder (sadece normal pencerelerde MSE ile eğitim)
- STAGE-2: Dondurulmuş Encoder + CNN sınıflayıcı (class weights) eğitimi
- (opsiyonel) STAGE-3: Encoder + Classifier kısa ortak ince ayar (kapalı)
- Final skor: alpha*ClassifierProb + (1-alpha)*NormReconError
- Kaydeder: metrics CSV, ROC/PR PNG, model .pt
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

    # AE eğitim hiperparametreleri
    "AE_EPOCHS": 20,
    "AE_BATCH": 256,
    "AE_LR": 1e-3,
    "AE_WEIGHT_DECAY": 1e-5,

    # Classifier hiperparametreleri
    "CLF_EPOCHS": 15,
    "CLF_BATCH": 128,
    "CLF_LR": 1e-3,
    "CLF_WEIGHT_DECAY": 1e-4,
    "CLASS_WEIGHT": "balanced",  # None|"balanced"

    # Model boyutları
    "ENC_CHANNELS": [64, 128],   # encoder conv kanalları
    "LATENT_DROPOUT": 0.2,
    "LSTM_FINE_TUNE": False,     # bu betikte LSTM yok; isim miras kaldı, etkisiz

    # Skor birleştirme (final = alpha*clf + (1-alpha)*recon)
    "ALPHA": 0.6,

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

# =========================
# PyTorch Modelleri
# =========================
def build_conv_ae(n_features, enc_channels=(64,128), dropout=0.2):
    import torch
    import torch.nn as nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            c1, c2 = enc_channels
            k1 = 5; p1 = k1//2
            k2 = 5; p2 = k2//2
            self.net = nn.Sequential(
                nn.Conv1d(n_features, c1, kernel_size=k1, padding=p1),
                nn.ReLU(),
                nn.BatchNorm1d(c1),
                nn.Conv1d(c1, c1, kernel_size=k2, padding=p2),
                nn.ReLU(),
                nn.MaxPool1d(2),           # T -> T/2

                nn.Conv1d(c1, c2, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm1d(c2),
                nn.Dropout(dropout),

                nn.Conv1d(c2, c2, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool1d(2)            # T/2 -> T/4
            )
        def forward(self, x):    # x: (B, F, W)
            return self.net(x)   # (B, C2, W/4)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            c1, c2 = enc_channels
            self.up1 = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
            self.up2 = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
            self.dec = nn.Sequential(
                nn.Conv1d(c2, c2, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(c2, c1, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm1d(c1),
                nn.Conv1d(c1, c1, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.Conv1d(c1, n_features, kernel_size=5, padding=2)
            )
        def forward(self, z):    # z: (B, C2, W/4)
            z = self.up1(z)      # (B, C2, W/2)
            z = self.up2(z)      # (B, C2, W)
            x_hat = self.dec(z)  # (B, F, W)
            return x_hat

    class ClfHead(nn.Module):
        def __init__(self, c2):
            super().__init__()
            self.head = nn.Sequential(
                nn.Conv1d(c2, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Dropout(0.1),
                nn.Linear(128, 2)
            )
        def forward(self, z):  # z: (B, C2, W/4)
            return self.head(z)

    enc = Encoder()
    dec = Decoder()
    clf = ClfHead(enc_channels[-1])
    return enc, dec, clf

# =========================
# Ana Akış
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

    # Tensörler
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    yva_t = torch.tensor(yva, dtype=torch.long)
    yte_t = torch.tensor(yte, dtype=torch.long)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr_t, ytr_t),
        batch_size=CONFIG["AE_BATCH"], shuffle=True
    )
    val_loader   = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xva_t, yva_t),
        batch_size=CONFIG["AE_BATCH"], shuffle=False
    )
    test_loader  = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xte_t, yte_t),
        batch_size=CONFIG["AE_BATCH"], shuffle=False
    )

    # Model kur
    n_features = Xtr.shape[2]
    enc, dec, clf = build_conv_ae(
        n_features,
        enc_channels=tuple(CONFIG["ENC_CHANNELS"]),
        dropout=CONFIG["LATENT_DROPOUT"]
    )
    enc, dec, clf = enc.to(device), dec.to(device), clf.to(device)

    # =========================
    # STAGE-1: Autoencoder (yalnızca normal train pencereleriyle)
    # =========================
    normal_mask = (ytr == 0)
    if normal_mask.sum() == 0:
        print("Uyarı: Train içinde normal pencere yok; AE eğitimi tüm train ile yapılacak (ideal değil).")
        tr_ae = Xtr_t
    else:
        tr_ae = Xtr_t[normal_mask]

    ae_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(tr_ae),
        batch_size=CONFIG["AE_BATCH"], shuffle=True
    )

    opt_ae = torch.optim.AdamW(
        list(enc.parameters()) + list(dec.parameters()),
        lr=CONFIG["AE_LR"], weight_decay=CONFIG["AE_WEIGHT_DECAY"]
    )
    mse = torch.nn.MSELoss()

    def ae_forward(x):
        x = x.permute(0, 2, 1).to(device)   # (B, F, W)
        z = enc(x)                          # (B, C2, W/4)
        x_hat = dec(z)                      # (B, F, W)
        return x, x_hat, z

    print("\n[STAGE-1] Autoencoder eğitimi başlıyor...")
    for ep in range(1, CONFIG["AE_EPOCHS"]+1):
        enc.train(); dec.train()
        total = 0.0
        for (xb,) in ae_loader:
            x, x_hat, _ = ae_forward(xb)
            loss = mse(x_hat, x)
            opt_ae.zero_grad(); loss.backward(); opt_ae.step()
            total += loss.item() * len(xb)
        avg = total / len(tr_ae)
        print(f"[AE-Epoch {ep:02d}] recon_mse={avg:.6f}")

    # =========================
    # STAGE-2: CNN Classifier (Encoder frozen)
    # =========================
    for p in enc.parameters():
        p.requires_grad = False

    # DataLoader’ları CLF için yeniden (ilgili batch)
    train_loader_clf = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr_t, ytr_t),
        batch_size=CONFIG["CLF_BATCH"], shuffle=True
    )
    val_loader_clf   = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xva_t, yva_t),
        batch_size=CONFIG["CLF_BATCH"], shuffle=False
    )
    test_loader_clf  = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xte_t, yte_t),
        batch_size=CONFIG["CLF_BATCH"], shuffle=False
    )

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
    ce = torch.nn.CrossEntropyLoss(weight=weight)

    opt_clf = torch.optim.AdamW(
        clf.parameters(), lr=CONFIG["CLF_LR"], weight_decay=CONFIG["CLF_WEIGHT_DECAY"]
    )

    from sklearn.metrics import f1_score

    def enc_logits_and_probs(xb):
        # xb: (B, W, F) -> (B, F, W)
        x = xb.permute(0,2,1).to(device)
        with torch.no_grad():
            z = enc(x)           # (B, C2, W/4)  encoder frozen
        logits = clf(z)          # (B, 2)
        probs  = torch.softmax(logits, dim=1)[:, 1]
        return logits, probs, z, x

    best_f1, best_state = -1.0, None
    print("\n[STAGE-2] CNN sınıflayıcı eğitimi (encoder frozen) başlıyor...")
    for ep in range(1, CONFIG["CLF_EPOCHS"]+1):
        clf.train()
        for xb, yb in train_loader_clf:
            logits, _, _, _ = enc_logits_and_probs(xb)
            loss = ce(logits, yb.to(device))
            opt_clf.zero_grad(); loss.backward(); opt_clf.step()

        # val
        clf.eval()
        ys, ysco = [], []
        if len(yva_t) > 0 and len(np.unique(yva)) > 1:
            with torch.no_grad():
                for xb, yb in val_loader_clf:
                    _, probs, _, _ = enc_logits_and_probs(xb)
                    ysco.append(probs.cpu().numpy()); ys.append(yb.numpy())
            yv = np.concatenate(ys) if ys else np.array([])
            sv = np.concatenate(ysco) if ysco else np.array([])
            if yv.size > 0:
                f1v = f1_score(yv, (sv >= 0.5).astype(int), zero_division=0)
                if f1v > best_f1:
                    best_f1 = f1v
                    best_state = {
                        "enc": {k: v.cpu() for k, v in enc.state_dict().items()},
                        "clf": {k: v.cpu() for k, v in clf.state_dict().items()}
                    }
        print(f"[CLF-Epoch {ep:02d}] best_val_f1={best_f1:.4f}")

    if best_state is not None:
        enc.load_state_dict({k: v.to(device) for k, v in best_state["enc"].items()})
        clf.load_state_dict({k: v.to(device) for k, v in best_state["clf"].items()})

    # =========================
    # Test: hem sınıflayıcı olasılığı hem de yeniden-üretim hatası
    # =========================
    enc.eval(); dec.eval(); clf.eval()
    ys, p_clf, recon_errs = [], [], []
    with torch.no_grad():
        for xb, yb in test_loader_clf:
            logits, probs, z, x = enc_logits_and_probs(xb)   # encoder frozen
            # AE rekonstrüksiyon hatası:
            x_hat = dec(z)                                   # (B,F,W)
            se = (x_hat - x).pow(2).mean(dim=(1,2))          # (B,) MSE
            ys.append(yb.numpy())
            p_clf.append(probs.cpu().numpy())
            recon_errs.append(se.cpu().numpy())

    y_true  = np.concatenate(ys)
    p_clf   = np.concatenate(p_clf)
    rerr    = np.concatenate(recon_errs)

    # rekonstrüksiyon hatasını [0,1] normalle
    rerr_norm = (rerr - rerr.min()) / (rerr.max() - rerr.min() + 1e-9)

    alpha = float(CONFIG["ALPHA"])
    y_score = alpha * p_clf + (1.0 - alpha) * rerr_norm

    metrics = eval_metrics(y_true, y_score, thr=0.5)
    print("\n=== TEST METRİKLERİ (BATADAL - AE_CNN) ===")
    for k, v in metrics.items():
        print(f"{k:>8s}: {v:.4f}")
    print("\nClassification Report (thr=0.5):\n",
          classification_report(y_true, (y_score>=0.5).astype(int), zero_division=0))

    # ---- Kayıtlar ----
    metrics_path = os.path.join(OUT_DIR, "metrics_batadal_aecnn.csv")
    pd.DataFrame([{"dataset":"BATADAL","model":"AE_CNN", **metrics}]).to_csv(metrics_path, index=False)
    figs = plot_curves(y_true, y_score, "BATADAL_AE_CNN")

    model_path = os.path.join(OUT_DIR, "batadal_aecnn_state.pt")
    try:
        import torch
        torch.save({
            "encoder": enc.state_dict(),
            "decoder": dec.state_dict(),
            "classifier": clf.state_dict(),
            "config": CONFIG
        }, model_path)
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
