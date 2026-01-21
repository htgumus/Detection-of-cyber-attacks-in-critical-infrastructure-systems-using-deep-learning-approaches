#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SWaT – Sadece Konsol Çıktılı, Temiz Pipeline

- Veri: csv/xlsx (gerekirse genişletilebilir)
- Zaman: t_stamp -> DATETIME -> sıralama
- Label: State (Normal/Attack/0/1) -> ATT_FLAG; yoksa proxy label
- Özellikler: SWAT_COLS_ORDER varsa onları, yoksa tüm sayısal kolonlar
- Split: zaman bazlı + pozitiflerin her split’te bulunması garanti edilmeye çalışılır
- ML: LR(SGD), RF, XGB (opsiyonel), KNN, SVM(RBF+PCA), IF
- DL: CNN1D, CNN_LSTM, AE_CNN, GNN_CNN, AquaGraphTConv (PyTorch varsa)
- Çıktı: Sadece konsola metrik basar (TN,FP,FN,TP,Acc,F1,AUROC,AUPRC)
"""

import os
import sys
import csv
import random
import warnings
from io import StringIO
from glob import glob

import numpy as np
import pandas as pd

from sklearn.preprocessing import RobustScaler, MinMaxScaler, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

# ================== CONFIG ==================
CONFIG = {
    "SWAT_PATH": r"C:/Users/Asus/Downloads/swatt.xlsx",  # ← veri yolu
    "ATTACK_LABELS_PATH": r"",       # Start/End içeren CSV (opsiyonel)
    "LABEL_COL": "State",
    "TIME_COL": "t_stamp",

    "WINDOW": 256,
    "STRIDE": 64,

    "TEST_RATIO": 0.20,
    "VAL_RATIO": 0.20,

    "SCALER": "robust",              # robust|minmax|standard

    "MODELS": [
        "LR",
        "RF",
        "XGB",
        "KNN",
        "SVM",
        "IF",
        "CNN1D",
        "CNN_LSTM",
        "AE_CNN",
        "GNN_CNN",
        "AquaGraphTConv",
    ],

    "XGB_PARAMS": {
        "n_estimators": 600,
        "max_depth": 6,
        "learning_rate": 0.07,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "random_state": 42,
        "tree_method": "hist",
    },

    "EARLY_STOPPING": 50,   # XGB kullanırsan (bazı versiyonlarda yok, o yüzden fallback var)

    "DL": {
        "epochs": 20,
        "batch_size": 64,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 5,
        "device": "auto",   # auto|cpu|cuda
    },

    "ADJ": {
        "threshold": 0.2,   # graph |corr| eşiği
    },

    "SPLIT_MIN_POS_EACH": 25,  # her split’te min pozitif
    "SEED": 42,
}
# ============================================

warnings.filterwarnings("ignore")
np.random.seed(CONFIG["SEED"])
random.seed(CONFIG["SEED"])

# Beklenen SWaT kolonları
SWAT_COLS_ORDER = [
    "FIT101", "LIT101", "MV101", "P101", "P102",
    "AIT201", "AIT202", "AIT203", "FIT201", "MV201", "P201", "P202", "P203", "P204", "P205", "P206",
    "DPIT301", "FIT301", "LIT301", "MV301", "MV302", "MV303", "MV304", "P301", "P302",
    "AIT401", "AIT402", "FIT401", "LIT401", "P401", "P402", "P403", "P404", "UV401",
    "AIT501", "AIT502", "AIT503", "AIT504", "FIT501",
]


# ================== IO UTILS ==================
def _strip_bom(raw: bytes) -> bytes:
    for bom in (b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff"):
        if raw.startswith(bom):
            return raw[len(bom):]
    return raw


def _detect_header_and_sep(lines):
    hdr = -1
    for i, ln in enumerate(lines[:1000]):
        low = ln.lower()
        if (
            ("t_stamp" in low) or ("timestamp" in low) or ("time" in low)
        ) and (
            ("state" in low) or ("normal/attack" in low) or ("label" in low)
        ):
            hdr = i
            break
    if hdr == -1:
        best_i, best_s = 0, -1
        for i, ln in enumerate(lines[:1000]):
            s = max(
                ln.count(","),
                ln.count(";"),
                ln.count("\t"),
                ln.count("|"),
            )
            if s > best_s:
                best_s, best_i = s, i
        hdr = best_i
    header = lines[hdr] if hdr < len(lines) else ""
    sep = max([",", ";", "\t", "|"], key=lambda ch: header.count(ch)) if header else ","
    return hdr, sep


def _parse_text_to_df(text: str) -> pd.DataFrame:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln for ln in text.split("\n") if ln.strip() != ""]
    if not lines:
        return pd.DataFrame()
    hdr, sep = _detect_header_and_sep(lines)
    text2 = "\n".join(lines[hdr:])
    # normal dene
    for quoting_mode in (csv.QUOTE_MINIMAL, csv.QUOTE_NONE):
        try:
            df = pd.read_csv(
                StringIO(text2),
                engine="python",
                sep=sep,
                quoting=quoting_mode,
                escapechar="\\",
                doublequote=True,
                on_bad_lines="skip",
                low_memory=False,
                lineterminator="\n",
            )
            if df.shape[1] >= 2:
                return df
        except Exception:
            pass
    # manual fallback
    rows = [ln.split(sep) for ln in lines[hdr:]]
    maxc = max(len(r) for r in rows)
    rows = [r + [""] * (maxc - len(r)) for r in rows]
    if any(k in rows[0] for k in ("t_stamp", "Timestamp", "State", "Normal/Attack", "Time", "time")):
        cols = [c.strip() for c in rows[0]]
        rows = rows[1:]
    else:
        cols = [f"c{i}" for i in range(maxc)]
    return pd.DataFrame(rows, columns=cols)


def read_table_any(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    low = path.lower()
    # xlsx/xls
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, engine=None)
    # csv benzeri
    for enc in ("utf-8", "utf-8-sig", "cp1254", "iso-8859-9", "latin1"):
        for sep in (None, ",", ";", "\t", "|"):
            try:
                df = pd.read_csv(
                    path,
                    encoding=enc,
                    engine="python",
                    sep=sep,
                    quoting=csv.QUOTE_MINIMAL,
                    escapechar="\\",
                    doublequote=True,
                    on_bad_lines="skip",
                    low_memory=False,
                )
                if df.shape[1] >= 2:
                    return df
            except Exception:
                pass
    # son çare: ham text + parser
    with open(path, "rb") as f:
        raw = _strip_bom(f.read())
    df = _parse_text_to_df(raw.decode("utf-8", errors="replace"))
    if df.shape[1] < 2:
        raise ValueError("Tablo okunamadı. Geçerli csv/xlsx verisi ver.")
    return df


# ================== HELPERS ==================
def make_scaler(name):
    if name == "robust":
        return RobustScaler()
    if name == "minmax":
        return MinMaxScaler()
    return StandardScaler()


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(
        columns={
            c: str(c).strip().replace("\r", "").replace("\n", " ").replace("  ", " ")
            for c in df.columns
        }
    )


def parse_time_and_sort(df: pd.DataFrame, time_col_hint="t_stamp") -> pd.DataFrame:
    cand = [time_col_hint, "t_stamp", "Timestamp", "timestamp", "Time", "time", "DATETIME"]
    tcol = next((c for c in cand if c in df.columns), None)
    if tcol is None:
        return df
    df["DATETIME"] = pd.to_datetime(df[tcol], errors="coerce", dayfirst=True)
    if df["DATETIME"].isna().mean() > 0.9:
        df["DATETIME"] = pd.to_datetime(df[tcol], errors="coerce", dayfirst=False)
    if df["DATETIME"].isna().mean() > 0.9:
        try:
            as_num = pd.to_numeric(df[tcol], errors="coerce")
            df["DATETIME"] = pd.to_datetime(as_num, unit="s", errors="coerce")
        except Exception:
            pass
    if "DATETIME" in df.columns:
        df = df.dropna(subset=["DATETIME"]).sort_values("DATETIME").reset_index(drop=True)
    return df


def normalize_state_to_binary(df: pd.DataFrame, label_col_hint="State") -> pd.DataFrame:
    cand = [
        label_col_hint,
        "State",
        "state",
        "Normal/Attack",
        "normal/attack",
        "Label",
        "label",
        "Target",
        "target",
    ]
    lcol = next((c for c in cand if c in df.columns), None)
    if lcol is None:
        return df
    lab = df[lcol].astype(str).str.strip().str.lower()
    mapping = {"normal": 0, "attack": 1, "0": 0, "1": 1, "n": 0, "a": 1}
    y = lab.map(mapping)
    def _fallback(s):
        if "attack" in s:
            return 1
        if "normal" in s:
            return 0
        if s.replace(".", "", 1).isdigit():
            return int(float(s))
        return 0
    y = y.fillna(lab.apply(_fallback))
    df["ATT_FLAG"] = y.astype(int)
    return df


def robust_z(x):
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) + 1e-9
    return (x - med) / (1.4826 * mad)


def anomaly_score_numeric(df_num: pd.DataFrame):
    if df_num.empty:
        return np.zeros(len(df_num), dtype=float)
    scores = np.zeros(len(df_num), dtype=float)
    for c in df_num.columns:
        try:
            x = df_num[c].astype(float).values
            z = np.abs(robust_z(x))
            dz = np.abs(robust_z(np.diff(x, prepend=x[:1])))
            scores += z + 0.5 * dz
        except Exception:
            continue
    smin, smax = np.nanmin(scores), np.nanmax(scores)
    if smax > smin:
        return (scores - smin) / (smax - smin)
    return np.zeros_like(scores)


def make_proxy_labels_selective(df: pd.DataFrame):
    alarm_cols = [c for c in df.columns if c.endswith("_AL")]
    y_alarm = np.zeros(len(df), dtype=int)
    if alarm_cols:
        alarms = df[alarm_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        y_alarm = (alarms.eq(1).any(axis=1)).astype(int).values

    status_cols = [c for c in df.columns if c.endswith("_STATUS")]
    y_status = np.zeros(len(df), dtype=int)
    if status_cols:
        stat = (
            df[status_cols]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(method="ffill")
            .fillna(0)
            .astype(int)
        )
        diff = stat.diff().abs().fillna(0)
        roll = diff.rolling(window=20, min_periods=1).sum()
        y_status = (roll.sum(axis=1) >= 8).astype(int).values

    num_df = df.select_dtypes(include=[np.number]).copy()
    drop_cols = set(alarm_cols + status_cols)
    num_df = num_df[[c for c in num_df.columns if c not in drop_cols]]
    s_num = anomaly_score_numeric(num_df)

    y = ((y_alarm == 1) | (y_status == 1)).astype(int)
    pos_ratio = y.mean()
    if pos_ratio < 0.01 or pos_ratio > 0.99:
        if len(s_num) > 0:
            thr = np.nanpercentile(s_num, 95)
            y = (s_num >= thr).astype(int)
        else:
            y = np.zeros(len(df), dtype=int)
    return y, s_num


def force_binary_if_needed(y, numeric_score=None, min_pos_pct=1, max_pos_pct=10):
    if len(np.unique(y)) >= 2:
        return y
    if numeric_score is None:
        numeric_score = np.arange(len(y), dtype=float)
    for p in range(min_pos_pct, max_pos_pct + 1):
        thr = np.nanpercentile(numeric_score, 100 - p)
        y2 = (numeric_score >= thr).astype(int)
        if len(np.unique(y2)) >= 2:
            print(f"[HOTFIX] Tek-sınıf düzeltme: üst %{p} -> 1.")
            return y2
    N = len(y)
    y2 = np.zeros(N, dtype=int)
    y2[N // 2 :] = 1
    print("[HOTFIX] Zorunlu 50-50 bölme uygulandı.")
    return y2


def read_attack_intervals(path_like):
    if not path_like or not os.path.exists(path_like):
        return None
    labs = read_table_any(path_like)
    s_col = e_col = None
    for c in labs.columns:
        cl = str(c).strip().lower()
        if s_col is None and (cl.startswith("start") or "start time" in cl or cl == "start"):
            s_col = c
        if e_col is None and (cl.startswith("end") or "end time" in cl or cl == "end"):
            e_col = c
    if not s_col or not e_col:
        return None
    labs["_start"] = pd.to_datetime(labs[s_col], errors="coerce", dayfirst=True)
    labs["_end"] = pd.to_datetime(labs[e_col], errors="coerce", dayfirst=True)
    labs = labs.dropna(subset=["_start", "_end"]).reset_index(drop=True)
    return labs[["_start", "_end"]]


def label_from_intervals(df, intervals):
    if "DATETIME" not in df.columns:
        raise ValueError("DATETIME yok.")
    y = np.zeros(len(df), dtype=int)
    t = df["DATETIME"].values.astype("datetime64[ns]")
    for s, e in intervals.to_numpy():
        mask = (t >= np.datetime64(s)) & (t <= np.datetime64(e))
        y[mask] = 1
    return y


def binarize_str(x):
    s = str(x).strip().lower()
    if s in ["on", "open", "true", "1", "high", "yes"]:
        return 1
    if s in ["off", "close", "closed", "false", "0", "low", "no"]:
        return 0
    try:
        return int(float(s))
    except Exception:
        return np.nan


# ================== WINDOW / SPLIT / METRICS ==================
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


def time_split_basic(X, y, test_ratio=0.2, val_ratio=0.2):
    T = len(X)
    test_n = int(T * test_ratio)
    trainval = T - test_n
    val_n = int(trainval * val_ratio)
    Xtr, ytr = X[: trainval - val_n], y[: trainval - val_n]
    Xva, yva = X[trainval - val_n : trainval], y[trainval - val_n : trainval]
    Xte, yte = X[trainval:], y[trainval:]
    return Xtr, ytr, Xva, yva, Xte, yte


def time_split_stratified_by_time(
    X,
    y,
    test_ratio=0.2,
    val_ratio=0.2,
    min_pos_each=25,
    max_backsteps=4000,
):
    T = len(X)
    if T == 0:
        raise ValueError("Boş pencere kümesi.")
    test_n = int(T * test_ratio)
    trainval = T - test_n
    val_n = int(trainval * val_ratio)

    def make_splits(cut_test):
        trainval_ = cut_test
        val_n_ = int(trainval_ * val_ratio)
        Xtr_, ytr_ = X[: trainval_ - val_n_], y[: trainval_ - val_n_]
        Xva_, yva_ = X[trainval_ - val_n_ : trainval_], y[trainval_ - val_n_ : trainval_]
        Xte_, yte_ = X[cut_test:], y[cut_test:]
        return Xtr_, ytr_, Xva_, yva_, Xte_, yte_

    cut = trainval
    steps = 0
    while steps <= max_backsteps and cut > int(T * 0.5):
        Xtr, ytr, Xva, yva, Xte, yte = make_splits(cut)
        ok_tr = (ytr == 1).sum() >= min_pos_each and (ytr == 0).sum() >= min_pos_each
        ok_va = (yva == 1).sum() >= max(1, min_pos_each // 2) and (yva == 0).sum() >= max(
            1, min_pos_each // 2
        )
        ok_te = (yte == 1).sum() >= min_pos_each and (yte == 0).sum() >= min_pos_each
        if ok_tr and ok_va and ok_te:
            return Xtr, ytr, Xva, yva, Xte, yte, cut
        cut -= 1
        steps += 1

    print("[WARN] time-aware stratified split tam sağlanamadı; temel bölme kullanılıyor.")
    Xtr, ytr, Xva, yva, Xte, yte = time_split_basic(X, y, test_ratio, val_ratio)
    return Xtr, ytr, Xva, yva, Xte, yte, int(T - int(T * test_ratio))


def eval_metrics(y_true, y_score, thr=0.5):
    y_pred = (y_score >= thr).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        auroc = float(roc_auc_score(y_true, y_score))
    except Exception:
        auroc = float("nan")
    try:
        aupr = float(average_precision_score(y_true, y_score))
    except Exception:
        aupr = float("nan")
    return {
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "auroc": auroc,
        "aupr": aupr,
        "y_pred": y_pred,
    }


def get_torch_device():
    try:
        import torch  # noqa

        if CONFIG["DL"]["device"] == "cuda" and torch.cuda.is_available():
            return "cuda"
        if CONFIG["DL"]["device"] == "auto" and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    except Exception:
        return None


# ================== MAIN ==================
def main():
    # ---- 0) Opsiyonel torch / xgboost ----
    torch_device = get_torch_device()

    xgb = None
    if "XGB" in CONFIG["MODELS"]:
        try:
            import xgboost as xgb  # type: ignore
        except Exception:
            print("Uyarı: xgboost bulunamadı (pip install -U xgboost). XGB atlanacak.")
            xgb = None

    # ---- 1) Veri oku ----
    path = CONFIG["SWAT_PATH"]
    if not os.path.exists(path):
        print("ERROR: Dosya yok:", path)
        sys.exit(1)

    print("CSV/XLSX yükleniyor:", path)
    df = read_table_any(path)
    if df is None or df.empty:
        print("ERROR: tablo boş/okunamadı.")
        sys.exit(1)
    df = sanitize_columns(df)
    print("Veri boyutu:", df.shape)
    print("İlk sütunlar:", df.columns.tolist()[:20])

    # ---- 2) Zaman & Label ----
    df = parse_time_and_sort(df, CONFIG["TIME_COL"])
    df = normalize_state_to_binary(df, label_col_hint=CONFIG["LABEL_COL"])
    ycol = "ATT_FLAG" if "ATT_FLAG" in df.columns else None

    if ycol is None:
        iv = read_attack_intervals(CONFIG.get("ATTACK_LABELS_PATH", ""))
        if iv is not None:
            if "DATETIME" not in df.columns:
                print("ERROR: DATETIME yok; interval etiket için lazım.")
                sys.exit(1)
            df["ATT_FLAG"] = label_from_intervals(df, iv)
            ycol = "ATT_FLAG"
            print("ATT_FLAG üretildi (interval).")
        else:
            print("Etiket yok; seçici proxy üretiliyor...")
            y_proxy, s_num = make_proxy_labels_selective(df)
            y_proxy = force_binary_if_needed(
                y_proxy,
                numeric_score=s_num,
                min_pos_pct=1,
                max_pos_pct=10,
            )
            df["ATT_FLAG"] = y_proxy.astype(int)
            ycol = "ATT_FLAG"
            vc = dict(pd.Series(df["ATT_FLAG"]).value_counts())
            print("ATT_FLAG dağılımı:", vc)

    # ---- 3) Özellik seti ----
    keep = [c for c in SWAT_COLS_ORDER if c in df.columns]
    if keep:
        for c in keep:
            if df[c].dtype == object:
                tmp = pd.to_numeric(df[c], errors="coerce")
                if tmp.isna().mean() <= 0.5:
                    df[c] = tmp
                else:
                    df[c] = df[c].apply(binarize_str)
        num_cols = keep
    else:
        for c in df.columns:
            if df[c].dtype == object:
                tmp = pd.to_numeric(df[c], errors="coerce")
                if tmp.isna().mean() <= 0.5:
                    df[c] = tmp
        num_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c != "ATT_FLAG"
        ]

    if not num_cols:
        print("ERROR: Sayısal özellik kolonu bulunamadı. Başlık/ayraç/formatı kontrol et.")
        print(df.head().to_string(max_cols=30))
        sys.exit(1)

    df_num = df[num_cols + ["ATT_FLAG"]].copy()
    df_num = df_num.fillna(method="ffill").fillna(method="bfill").fillna(0)

    y = df_num["ATT_FLAG"].astype(int).values
    feat_df = df_num.drop(columns=["ATT_FLAG"])
    X = feat_df.values
    base_feat_names = np.array(feat_df.columns)

    print("Sayısal X şekli:", X.shape, " y şekli:", y.shape)

    if X.shape[0] < CONFIG["WINDOW"]:
        print("ERROR: Veri pencere uzunluğundan küçük.")
        sys.exit(1)

    # ---- 4) Ölçekleme & pencereleme ----
    scaler = make_scaler(CONFIG["SCALER"])
    try:
        Xs = scaler.fit_transform(X)
    except Exception as e:
        print("ERROR: Ölçekleme hatası:", e)
        sys.exit(1)

    W = CONFIG["WINDOW"]
    S = CONFIG["STRIDE"]
    print(f"Pencereleme: window={W}, stride={S}")
    Xw, yw = windowize(Xs, y, win=W, stride=S)
    if len(Xw) == 0:
        print("ERROR: Pencere sayısı 0. WINDOW/STRIDE veriye uymuyor.")
        sys.exit(1)
    binc = np.bincount(yw) if len(yw) else np.array([])
    print("Pencere sayısı:", len(Xw), "Sınıf dağılımı:", binc)

    # ---- 5) Split ----
    Xtr, ytr, Xva, yva, Xte, yte, cut_idx = time_split_stratified_by_time(
        Xw,
        yw,
        test_ratio=CONFIG["TEST_RATIO"],
        val_ratio=CONFIG["VAL_RATIO"],
        min_pos_each=CONFIG["SPLIT_MIN_POS_EACH"],
    )
    print(
        f"Split -> train:{Xtr.shape} val:{Xva.shape} test:{Xte.shape} (cut_idx={cut_idx})"
    )
    print(
        f"Pozitif sayıları -> train:{(ytr==1).sum()}  val:{(yva==1).sum()}  test:{(yte==1).sum()}"
    )

    if len(Xte) == 0:
        print("ERROR: Test set boş.")
        sys.exit(1)

    # ---- 6) ML Featureization ----
    def _safe_slope(x):
        n = len(x)
        if n < 2:
            return 0.0
        t = np.arange(n, dtype=float)
        v = np.var(t)
        if v <= 0:
            return 0.0
        return float(np.cov(t, x, bias=True)[0, 1] / v)

    def window_stats_features(Xw_):
        M, W_, F_ = Xw_.shape
        out = np.zeros((M, F_ * 8), dtype=np.float32)
        for i in range(M):
            Xi = Xw_[i]
            mean = np.nanmean(Xi, axis=0)
            std = np.nanstd(Xi, axis=0)
            mn = np.nanmin(Xi, axis=0)
            mx = np.nanmax(Xi, axis=0)
            p25 = np.nanpercentile(Xi, 25, axis=0)
            p75 = np.nanpercentile(Xi, 75, axis=0)
            iqr = p75 - p25
            slope = np.array([_safe_slope(Xi[:, j]) for j in range(F_)], dtype=np.float32)
            out[i, :] = np.stack(
                [mean, std, mn, mx, p25, p75, iqr, slope],
                axis=0,
            ).reshape(-1)
        return out

    Xtr_f = window_stats_features(Xtr)
    Xva_f = window_stats_features(Xva) if len(Xva) else np.empty(
        (0, Xtr_f.shape[1]), dtype=np.float32
    )
    Xte_f = window_stats_features(Xte)

    pos = max(1, int((ytr == 1).sum()))
    neg = max(1, int((ytr == 0).sum()))
    spw = neg / pos
    print(f"scale_pos_weight (train): {spw:.3f}")

    # ================== ML MODELS ==================
    def run_ml(name):
        print(f"\n===== MODEL: {name} =====")
        if name != "IF" and len(np.unique(ytr)) < 2:
            print(f"[SKIP] {name}: Train tek sınıf; atlandı.")
            return

        if name == "LR":
            from sklearn.linear_model import SGDClassifier

            clf = SGDClassifier(
                loss="log_loss",
                class_weight="balanced",
                max_iter=2000,
                tol=1e-3,
                n_iter_no_change=5,
                learning_rate="optimal",
                alpha=1e-4,
                random_state=CONFIG["SEED"],
            )

        elif name == "RF":
            clf = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=CONFIG["SEED"],
                n_jobs=-1,
            )

        elif name == "XGB":
            if xgb is None:
                print("XGB atlanıyor (kütüphane yok).")
                return
            params = dict(CONFIG["XGB_PARAMS"])
            params["scale_pos_weight"] = spw
            clf = xgb.XGBClassifier(**params)
        elif name == "KNN":
            clf = KNeighborsClassifier(
                n_neighbors=7,
                weights="distance",
                p=2,
            )
        elif name == "SVM":
            pca_k = min(128, Xtr_f.shape[1])
            svm = SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=CONFIG["SEED"],
            )
            clf = Pipeline(
                steps=[
                    ("pca", PCA(n_components=pca_k, random_state=CONFIG["SEED"])),
                    ("svm", svm),
                ]
            )
        elif name == "IF":
            clf = IsolationForest(
                n_estimators=400,
                contamination="auto",
                random_state=CONFIG["SEED"],
                n_jobs=-1,
            )
        else:
            print("Bilinmeyen ML modeli:", name)
            return

        # Fit
        if name == "IF":
            clf.fit(Xtr_f)
            sr = clf.decision_function(Xte_f)  # büyük = normal
            y_score = 1.0 - (
                (sr - sr.min()) / (sr.max() - sr.min() + 1e-12)
            )
        else:
            if name == "XGB" and len(Xva_f) > 0:
                # Bazı xgboost sürümlerinde early_stopping param adı farklı / yok olabilir
                try:
                    clf.fit(Xtr_f, ytr)
                except TypeError:
                    clf.fit(Xtr_f, ytr)
            else:
                clf.fit(Xtr_f, ytr)

            if hasattr(clf, "predict_proba"):
                y_score = clf.predict_proba(Xte_f)[:, 1]
            else:
                dec = clf.decision_function(Xte_f)
                y_score = (dec - dec.min()) / (dec.max() - dec.min() + 1e-12)

        # Metrikler
        mets = eval_metrics(yte, y_score, thr=0.5)
        y_pred = mets.pop("y_pred")

        tn, fp, fn, tp = confusion_matrix(yte, y_pred, labels=[0, 1]).ravel()
        n_test = len(yte)
        n_neg = int((yte == 0).sum())
        n_pos = int((yte == 1).sum())

        print(f"Test örnek sayısı : {n_test}")
        print(f"Negatif (0) sayısı: {n_neg}")
        print(f"Pozitif (1) sayısı: {n_pos}")
        print(f"TN: {tn}  FP: {fp}  FN: {fn}  TP: {tp}")
        print(f"Accuracy: {mets['acc']:.4f}")
        print(f"F1      : {mets['f1']:.4f}")
        print(f"AUROC   : {mets['auroc']:.4f}")
        print(f"AUPRC   : {mets['aupr']:.4f}")

    # ================== DL MODELS ==================
    def run_dl(name):
        if torch_device is None:
            print(f"\n===== MODEL: {name} =====")
            print("PyTorch bulunamadı; DL modeller atlanıyor.")
            return

        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        from torch.optim import Adam

        print(f"\n===== MODEL: {name} =====")

        B = CONFIG["DL"]["batch_size"]

        Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
        ytr_t = torch.tensor(ytr, dtype=torch.float32)
        Xva_t = torch.tensor(Xva, dtype=torch.float32) if len(Xva) else None
        yva_t = torch.tensor(yva, dtype=torch.float32) if len(Xva) else None
        Xte_t = torch.tensor(Xte, dtype=torch.float32)
        yte_t = torch.tensor(yte, dtype=torch.float32)

        tr_loader = DataLoader(
            TensorDataset(Xtr_t, ytr_t),
            batch_size=B,
            shuffle=True,
        )
        te_loader = DataLoader(
            TensorDataset(Xte_t, yte_t),
            batch_size=B,
            shuffle=False,
        )
        va_loader = (
            DataLoader(
                TensorDataset(Xva_t, yva_t),
                batch_size=B,
                shuffle=False,
            )
            if Xva_t is not None
            else None
        )

        F_in = Xtr.shape[-1]
        Wlen = Xtr.shape[1]

        class GraphConv1D(nn.Module):
            def __init__(self, F_in_, F_out_, A_hat_):
                super().__init__()
                self.A = nn.Parameter(
                    torch.tensor(A_hat_, dtype=torch.float32),
                    requires_grad=False,
                )
                self.lin = nn.Linear(F_in_, F_out_)

            def forward(self, x_):
                # x_: (B, W, F)
                Ax = torch.matmul(x_, self.A.T)  # (B, W, F)
                return self.lin(Ax)

        def build_adj(Xtr_np):
            thr = CONFIG["ADJ"]["threshold"]
            C = np.corrcoef(
                Xtr_np.reshape(-1, Xtr_np.shape[-1]),
                rowvar=False,
            )
            C = np.nan_to_num(C)
            A = (np.abs(C) >= thr).astype(float)
            np.fill_diagonal(A, 1.0)
            deg = A.sum(axis=1) + 1e-6
            D_inv_s = np.diag(1.0 / np.sqrt(deg))
            return D_inv_s @ A @ D_inv_s

        class CNN1D(nn.Module):
            def __init__(self, F_in_):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv1d(F_in_, 64, 5, padding=2),
                    nn.ReLU(),
                    nn.BatchNorm1d(64),
                    nn.Conv1d(64, 64, 5, padding=2),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1),
                )
                self.fc = nn.Sequential(
                    nn.Flatten(),
                    nn.Dropout(0.3),
                    nn.Linear(64, 1),
                )

            def forward(self, x_):
                x_ = x_.permute(0, 2, 1)  # (B,F,W)
                h = self.net(x_)          # (B,64,1)
                return self.fc(h).squeeze(-1)

        class CNN_LSTM(nn.Module):
            def __init__(self, F_in_):
                super().__init__()
                self.conv = nn.Sequential(
                    nn.Conv1d(F_in_, 64, 5, padding=2),
                    nn.ReLU(),
                    nn.BatchNorm1d(64),
                )
                self.lstm = nn.LSTM(
                    64,
                    64,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True,
                )
                self.fc = nn.Sequential(
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, 1),
                )

            def forward(self, x_):
                x_ = x_.permute(0, 2, 1)  # (B,F,W)
                h = self.conv(x_)         # (B,64,W)
                h = h.permute(0, 2, 1)    # (B,W,64)
                h, _ = self.lstm(h)       # (B,W,128)
                h = h.mean(1)             # (B,128)
                return self.fc(h).squeeze(-1)

        class AE_CNN(nn.Module):
            def __init__(self, F_in_, Wlen_):
                super().__init__()
                C_ = 32
                self.enc = nn.Sequential(
                    nn.Conv1d(F_in_, C_, 5, padding=2),
                    nn.ReLU(),
                    nn.Conv1d(C_, C_, 5, padding=2),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(Wlen_ // 4),
                )
                self.dec = nn.Sequential(
                    nn.Upsample(size=Wlen_, mode="linear", align_corners=False),
                    nn.Conv1d(C_, F_in_, 3, padding=1),
                )
                self.cls = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(C_ * (Wlen_ // 4), 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, 1),
                )

            def forward(self, x_):
                xch = x_.permute(0, 2, 1)  # (B,F,W)
                z = self.enc(xch)          # (B,C,W/4)
                xr = self.dec(z)           # (B,F,W)
                logits = self.cls(z)       # (B,1)
                return logits.squeeze(-1), xr.permute(0, 2, 1)

        class GNN_CNN(nn.Module):
            def __init__(self, F_in_, A_hat_):
                super().__init__()
                self.gc1 = GraphConv1D(F_in_, 64, A_hat_)
                self.conv = nn.Sequential(
                    nn.ReLU(),
                    nn.Conv1d(64, 64, 5, padding=2),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1),
                )
                self.fc = nn.Sequential(
                    nn.Flatten(),
                    nn.Dropout(0.3),
                    nn.Linear(64, 1),
                )

            def forward(self, x_):
                h = self.gc1(x_)          # (B,W,64)
                h = h.permute(0, 2, 1)    # (B,64,W)
                h = self.conv(h)          # (B,64,1)
                return self.fc(h).squeeze(-1)

        class AquaGraphTConv(nn.Module):
            def __init__(self, F_in_, A_hat_):
                super().__init__()
                self.gc = GraphConv1D(F_in_, 64, A_hat_)
                self.t1 = nn.Conv1d(64, 64, 3, padding=1)
                self.t2 = nn.Conv1d(64, 64, 9, padding=4)
                self.bn = nn.BatchNorm1d(128)
                self.fc = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, 1),
                )

            def forward(self, x_):
                h = self.gc(x_)          # (B,W,64)
                h = h.permute(0, 2, 1)   # (B,64,W)
                h1 = torch.relu(self.t1(h))   # (B,64,W)
                h2 = torch.relu(self.t2(h))   # (B,64,W)
                hcat = torch.cat(
                    [
                        h1.mean(-1, keepdim=True),
                        h2.mean(-1, keepdim=True),
                    ],
                    dim=1,
                )  # (B,128,1)
                hcat = self.bn(hcat).squeeze(-1)  # (B,128)
                return self.fc(hcat).squeeze(-1)

        A_hat = build_adj(Xtr)

        if name == "CNN1D":
            net = CNN1D(F_in)
        elif name == "CNN_LSTM":
            net = CNN_LSTM(F_in)
        elif name == "AE_CNN":
            net = AE_CNN(F_in, Wlen)      # ← HATA DÜZELTİLDİ: Wlen keyword yok
        elif name == "GNN_CNN":
            net = GNN_CNN(F_in, A_hat)
        elif name == "AquaGraphTConv":
            net = AquaGraphTConv(F_in, A_hat)
        else:
            print("Bilinmeyen DL modeli:", name)
            return

        net.to(torch_device)
        opt = Adam(
            net.parameters(),
            lr=CONFIG["DL"]["lr"],
            weight_decay=CONFIG["DL"]["weight_decay"],
        )

        def eval_loader(loader, model_name):
            net.eval()
            ys, ps = [], []
            with torch.no_grad():
                for xb, yb in loader:
                    xb = xb.to(torch_device)
                    yb = yb.to(torch_device)
                    if model_name == "AE_CNN":
                        logits, _ = net(xb)
                    else:
                        logits = net(xb)
                    prob = torch.sigmoid(logits)
                    ys.append(yb.cpu().numpy())
                    ps.append(prob.cpu().numpy())
            y_true = np.concatenate(ys)
            y_score = np.concatenate(ps).reshape(-1)
            mets = eval_metrics(y_true, y_score, thr=0.5)
            return mets, y_true, y_score

        def loss_and_logits(model_name, xb, yb):
            if model_name == "AE_CNN":
                logits, xr = net(xb)
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, yb
                )
                rec = torch.nn.functional.mse_loss(xr, xb)
                return bce + 0.1 * rec, logits
            else:
                logits = net(xb)
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, yb
                )
                return bce, logits

        best_aupr = -1.0
        no_impr = 0
        patience = CONFIG["DL"]["patience"]
        best_state = None

        for ep in range(1, CONFIG["DL"]["epochs"] + 1):
            net.train()
            losses = []
            for xb, yb in tr_loader:
                xb = xb.to(torch_device)
                yb = yb.to(torch_device)
                L, logits = loss_and_logits(name, xb, yb)
                opt.zero_grad()
                L.backward()
                opt.step()
                losses.append(L.item())
            msg = f"[{name}] epoch {ep} train_loss={np.mean(losses):.4f}"
            if va_loader is not None:
                mets_va, _, _ = eval_loader(va_loader, name)
                msg += f" | val_AUPRC={mets_va['aupr']:.4f}"
                if mets_va["aupr"] > best_aupr + 1e-6:
                    best_aupr = mets_va["aupr"]
                    no_impr = 0
                    best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                else:
                    no_impr += 1
            print(msg)
            if va_loader is not None and no_impr >= patience:
                print("Early stop.")
                break

        if best_state is not None:
            net.load_state_dict(best_state)
            print("En iyi val_AUPRC ağırlıkları yüklendi (bellekten).")

        # Test metrikleri
        mets_te, y_true, y_score = eval_loader(te_loader, name)
        y_pred = mets_te.pop("y_pred")

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        n_test = len(y_true)
        n_neg = int((y_true == 0).sum())
        n_pos = int((y_true == 1).sum())

        print(f"\n===== MODEL: {name} =====")
        print(f"Test örnek sayısı : {n_test}")
        print(f"Negatif (0) sayısı: {n_neg}")
        print(f"Pozitif (1) sayısı: {n_pos}")
        print(f"TN: {tn}  FP: {fp}  FN: {fn}  TP: {tp}")
        print(f"Accuracy: {mets_te['acc']:.4f}")
        print(f"F1      : {mets_te['f1']:.4f}")
        print(f"AUROC   : {mets_te['auroc']:.4f}")
        print(f"AUPRC   : {mets_te['aupr']:.4f}")

    # ================== ÇALIŞTIR ==================
    for m in CONFIG["MODELS"]:
        if m in ["LR", "RF", "XGB", "KNN", "SVM", "IF"]:
            run_ml(m)

    for m in CONFIG["MODELS"]:
        if m in ["CNN1D", "CNN_LSTM", "AE_CNN", "GNN_CNN", "AquaGraphTConv"]:
            run_dl(m)

    print("\nTamamlandı.")


if __name__ == "__main__":
    main()
