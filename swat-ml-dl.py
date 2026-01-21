#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SWaT – All-in-One FAST v3 (from-scratch, robust)
- File formats: .csv/.txt, .xlsx/.xls, .zip (csv/xlsx inside), .gz/.bz2/.xz
- Time: t_stamp (or variants) -> DATETIME -> time-ordered
- Label: State (Normal/Attack/0/1) -> ATT_FLAG; else intervals; else selective proxy (+single-class hotfix)
- Features: preferred SWaT column set; fallback = all numeric
- Split: time-ordered + time-aware stratified (positives guaranteed in train/val/test)
- ML: LR(SGD), RF, XGB (optional), KNN, SVM(RBF+PCA), IF
- DL: CNN1D, CNN_LSTM, AE_CNN, GNN_CNN, AquaGraphTConv (optional if torch exists)
- Outputs: ROC/PR PNGs, feature importance (RF/XGB), best DL weights, metrics_swat_all.csv
"""

import os, sys, csv, io, re, zipfile, gzip, bz2, lzma, random, warnings
from io import StringIO, BytesIO
from glob import glob
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import RobustScaler, MinMaxScaler, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve, classification_report)
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

# ============== CONFIG ==============
CONFIG = {
    "SWAT_PATH": r"C:/Users/Asus/Downloads/swatt.xlsx",  # ← dosya yolunu ayarla (csv/xlsx/zip/gz/bz2/xz destekli)
    "ZIP_MEMBER_PATTERN": r"(?i)swat.*\.(csv|txt|xlsx)$",  # ZIP içinden öncelikli seçim
    "ATTACK_LABELS_PATH": r"",       # Start/End içeren CSV (opsiyonel)
    "LABEL_COL": "State",
    "TIME_COL": "t_stamp",
    "WINDOW": 256, "STRIDE": 64,
    "TEST_RATIO": 0.20, "VAL_RATIO": 0.20,
    "SCALER": "robust",              # robust|minmax|standard
    "MODELS": ["LR","RF","XGB","KNN","SVM","IF","CNN1D","CNN_LSTM","AE_CNN","GNN_CNN","AquaGraphTConv"],
    "XGB_PARAMS": {
        "n_estimators": 600, "max_depth": 6, "learning_rate": 0.07,
        "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0,
        "random_state": 42, "tree_method": "hist"
    },
    "EARLY_STOPPING": 50,
    "DL": {"epochs": 20, "batch_size": 64, "lr": 1e-3, "weight_decay": 1e-4, "patience": 5, "device": "auto"},
    "ADJ": {"threshold": 0.2},       # graph |corr| eşiği
    "SPLIT_MIN_POS_EACH": 25,        # her split’te min pozitif
    "OUT_DIR": "reports_swat",
    "SEED": 42
}
# ====================================

warnings.filterwarnings("ignore")
np.random.seed(CONFIG["SEED"]); random.seed(CONFIG["SEED"])
os.makedirs(CONFIG["OUT_DIR"], exist_ok=True)

# ------------ Beklenen SWaT kolonları ------------
SWAT_COLS_ORDER = [
    "FIT101","LIT101","MV101","P101","P102",
    "AIT201","AIT202","AIT203","FIT201","MV201","P201","P202","P203","P204","P205","P206",
    "DPIT301","FIT301","LIT301","MV301","MV302","MV303","MV304","P301","P302",
    "AIT401","AIT402","FIT401","LIT401","P401","P402","P403","P404","UV401",
    "AIT501","AIT502","AIT503","AIT504","FIT501"
]

# ------------ IO utils ------------
def _strip_bom(raw: bytes) -> bytes:
    for bom in (b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff"):
        if raw.startswith(bom): return raw[len(bom):]
    return raw

def _detect_header_and_sep(lines):
    # t_stamp/time + State/Normal/Attack içeren başlık; yoksa en çok ayraçlı satır
    hdr = -1
    for i, ln in enumerate(lines[:1000]):
        low = ln.lower()
        if (("t_stamp" in low) or ("timestamp" in low) or ("time" in low)) and (("state" in low) or ("normal/attack" in low) or ("label" in low)):
            hdr = i; break
    if hdr == -1:
        best_i, best_s = 0, -1
        for i, ln in enumerate(lines[:1000]):
            s = max(ln.count(","), ln.count(";"), ln.count("\t"), ln.count("|"))
            if s > best_s: best_s, best_i = s, i
        hdr = best_i
    header = lines[hdr] if hdr < len(lines) else ""
    sep = max([",",";","\t","|"], key=lambda ch: header.count(ch)) if header else ","
    return hdr, sep

def _parse_text_to_df(text: str) -> pd.DataFrame:
    text = text.replace("\r\n","\n").replace("\r","\n")
    lines = [ln for ln in text.split("\n") if ln.strip()!=""]
    if not lines: return pd.DataFrame()
    hdr, sep = _detect_header_and_sep(lines)
    text2 = "\n".join(lines[hdr:])
    # try normal, then QUOTE_NONE
    for quoting_mode in (csv.QUOTE_MINIMAL, csv.QUOTE_NONE):
        try:
            df = pd.read_csv(StringIO(text2), engine="python", sep=sep,
                             quoting=quoting_mode, escapechar="\\", doublequote=True,
                             on_bad_lines="skip", low_memory=False, lineterminator="\n")
            if df.shape[1] >= 2:
                return df
        except Exception:
            pass
    # manual split fallback
    rows = [ln.split(sep) for ln in lines[hdr:]]
    maxc = max(len(r) for r in rows)
    rows = [r + [""]*(maxc - len(r)) for r in rows]
    if any(k in rows[0] for k in ("t_stamp","Timestamp","State","Normal/Attack","Time","time")):
        cols = [c.strip() for c in rows[0]]; rows = rows[1:]
    else:
        cols = [f"c{i}" for i in range(maxc)]
    return pd.DataFrame(rows, columns=cols)

def read_table_any(path: str) -> pd.DataFrame:
    """Opens CSV/TXT, XLSX/XLS, ZIP (csv/xlsx), GZ/BZ2/XZ. Falls back to robust text parser."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    low = path.lower()
    # Fast path by extension
    if low.endswith((".xlsx",".xls")):
        try: return pd.read_excel(path, engine=None)
        except Exception: pass
    if low.endswith(".gz"):
        with gzip.open(path, "rb") as f: raw = _strip_bom(f.read())
        return _parse_text_to_df(raw.decode("utf-8", errors="replace"))
    if low.endswith(".bz2"):
        with bz2.open(path, "rb") as f: raw = _strip_bom(f.read())
        return _parse_text_to_df(raw.decode("utf-8", errors="replace"))
    if low.endswith((".xz",".lzma")):
        with lzma.open(path, "rb") as f: raw = _strip_bom(f.read())
        return _parse_text_to_df(raw.decode("utf-8", errors="replace"))
    if low.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            pattern = CONFIG.get("ZIP_MEMBER_PATTERN")
            if pattern:
                prefer = [n for n in names if re.search(pattern, n)]
                others = [n for n in names if n not in prefer]
                ordered = prefer + others
            else:
                ordered = names
            cand_csv = [n for n in ordered if n.lower().endswith((".csv",".txt"))]
            cand_xlsx = [n for n in ordered if n.lower().endswith((".xlsx",".xls"))]
            if cand_csv:
                with zf.open(cand_csv[0]) as f: raw = _strip_bom(f.read())
                return _parse_text_to_df(raw.decode("utf-8", errors="replace"))
            if cand_xlsx:
                with zf.open(cand_xlsx[0]) as f: data = f.read()
                return pd.read_excel(BytesIO(data), engine=None)
    # Magic bytes
    with open(path, "rb") as f: head = f.read(8)
    if head.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            pattern = CONFIG.get("ZIP_MEMBER_PATTERN")
            if pattern:
                prefer = [n for n in names if re.search(pattern, n)]
                others = [n for n in names if n not in prefer]
                ordered = prefer + others
            else:
                ordered = names
            cand_csv = [n for n in ordered if n.lower().endswith((".csv",".txt"))]
            cand_xlsx = [n for n in ordered if n.lower().endswith((".xlsx",".xls"))]
            if cand_csv:
                with zf.open(cand_csv[0]) as f: raw = _strip_bom(f.read())
                return _parse_text_to_df(raw.decode("utf-8", errors="replace"))
            if cand_xlsx:
                with zf.open(cand_xlsx[0]) as f: data = f.read()
                return pd.read_excel(BytesIO(data), engine=None)
    if head.startswith(b"\x1f\x8b"):  # gzip
        with gzip.open(path, "rb") as f: raw = _strip_bom(f.read())
        return _parse_text_to_df(raw.decode("utf-8", errors="replace"))
    if head.startswith(b"BZh"):       # bz2
        with bz2.open(path, "rb") as f: raw = _strip_bom(f.read())
        return _parse_text_to_df(raw.decode("utf-8", errors="replace"))
    if head.startswith(b"\xfd7zXZ\x00"):  # xz
        with lzma.open(path, "rb") as f: raw = _strip_bom(f.read())
        return _parse_text_to_df(raw.decode("utf-8", errors="replace"))
    # Direct CSV attempt
    for enc in ("utf-8","utf-8-sig","cp1254","iso-8859-9","latin1"):
        for sep in (None, ",",";","\t","|"):
            try:
                df = pd.read_csv(path, encoding=enc, engine="python", sep=sep,
                                 quoting=csv.QUOTE_MINIMAL, escapechar="\\", doublequote=True,
                                 on_bad_lines="skip", low_memory=False)
                if df.shape[1] >= 2:
                    return df
            except Exception:
                pass
    # Last resort: read as text and parse
    with open(path, "rb") as f: raw = _strip_bom(f.read())
    df = _parse_text_to_df(raw.decode("utf-8", errors="replace"))
    if df.shape[1] < 2:
        raise ValueError("Tablo okunamadı. Dosya ikili/bozuk olabilir. Geçerli CSV/XLSX/ZIP/GZ verin.")
    return df

# otomatik dosya bulucu (typo/uzantı farkına dayanıklı)
PREFER_EXT = (".csv",".txt",".xlsx",".xls",".gz",".bz2",".xz",".zip")
def resolve_swat_path(path_hint):
    if path_hint and os.path.exists(path_hint):
        return path_hint
    dl = r"C:/Users/Asus/Downloads"
    candidates = []
    for ext in PREFER_EXT:
        candidates += glob(os.path.join(dl, "swat*"+ext))
        candidates += glob(os.path.join(dl, "SWaT*"+ext))
    if not candidates:
        raise FileNotFoundError("SWaT dosyası bulunamadı. Örn: swat.csv / SWaT_*.xlsx / swat.csv.gz / swat.zip")
    def rank(p):
        ext = os.path.splitext(p)[1].lower()
        ext_rank = PREFER_EXT.index(ext) if ext in PREFER_EXT else 99
        size_rank = -os.path.getsize(p)
        return (ext_rank, size_rank)
    candidates.sort(key=rank)
    chosen = candidates[0]
    print(f"[AUTO] SWaT dosyası bulundu -> {chosen}")
    return chosen

# ------------ Helpers ------------
def make_scaler(name):
    return RobustScaler() if name=="robust" else (MinMaxScaler() if name=="minmax" else StandardScaler())

def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: str(c).strip().replace("\r","").replace("\n"," ").replace("  "," ")
                              for c in df.columns})

def parse_time_and_sort(df: pd.DataFrame, time_col_hint="t_stamp") -> pd.DataFrame:
    cand = [time_col_hint, "t_stamp","Timestamp","timestamp","Time","time","DATETIME"]
    tcol = next((c for c in cand if c in df.columns), None)
    if tcol is None: return df
    df["DATETIME"] = pd.to_datetime(df[tcol], errors="coerce", dayfirst=True)
    if df["DATETIME"].isna().mean() > 0.9:
        df["DATETIME"] = pd.to_datetime(df[tcol], errors="coerce", dayfirst=False)
    if df["DATETIME"].isna().mean() > 0.9:
        try:
            as_num = pd.to_numeric(df[tcol], errors="coerce")
            df["DATETIME"] = pd.to_datetime(as_num, unit="s", errors="coerce")
        except Exception: pass
    if "DATETIME" in df.columns:
        df = df.dropna(subset=["DATETIME"]).sort_values("DATETIME").reset_index(drop=True)
    return df

def normalize_state_to_binary(df: pd.DataFrame, label_col_hint="State") -> pd.DataFrame:
    cand = [label_col_hint,"State","state","Normal/Attack","normal/attack","Label","label","Target","target"]
    lcol = next((c for c in cand if c in df.columns), None)
    if lcol is None: return df
    lab = df[lcol].astype(str).str.strip().str.lower()
    mapping = {"normal":0,"attack":1,"0":0,"1":1,"n":0,"a":1}
    y = lab.map(mapping)
    y = y.fillna(lab.apply(lambda s: 1 if "attack" in s else (0 if "normal" in s else (int(float(s)) if s.replace('.','',1).isdigit() else 0))))
    df["ATT_FLAG"] = y.astype(int)
    return df

def robust_z(x):
    x=np.asarray(x,dtype=float); med=np.nanmedian(x); mad=np.nanmedian(np.abs(x-med))+1e-9
    return (x-med)/(1.4826*mad)

def anomaly_score_numeric(df_num: pd.DataFrame):
    if df_num.empty: return np.zeros(len(df_num),dtype=float)
    scores=np.zeros(len(df_num),dtype=float)
    for c in df_num.columns:
        try:
            x=df_num[c].astype(float).values
            z=np.abs(robust_z(x)); dz=np.abs(robust_z(np.diff(x,prepend=x[:1])))
            scores += z + 0.5*dz
        except Exception:
            continue
    smin,smax=np.nanmin(scores),np.nanmax(scores)
    return (scores-smin)/(smax-smin) if smax>smin else np.zeros_like(scores)

def make_proxy_labels_selective(df: pd.DataFrame):
    alarm_cols=[c for c in df.columns if c.endswith("_AL")]
    y_alarm=np.zeros(len(df),dtype=int)
    if alarm_cols:
        alarms=df[alarm_cols].apply(pd.to_numeric,errors="coerce").fillna(0)
        y_alarm=(alarms.eq(1).any(axis=1)).astype(int).values

    status_cols=[c for c in df.columns if c.endswith("_STATUS")]
    y_status=np.zeros(len(df),dtype=int)
    if status_cols:
        stat=df[status_cols].apply(pd.to_numeric,errors="coerce").fillna(method="ffill").fillna(0).astype(int)
        diff=stat.diff().abs().fillna(0); roll=diff.rolling(window=20,min_periods=1).sum()
        y_status=(roll.sum(axis=1)>=8).astype(int).values

    num_df=df.select_dtypes(include=[np.number]).copy()
    drop_cols=set(alarm_cols+status_cols); num_df=num_df[[c for c in num_df.columns if c not in drop_cols]]
    s_num=anomaly_score_numeric(num_df)

    y=((y_alarm==1)|(y_status==1)).astype(int)
    pos_ratio=y.mean()
    if pos_ratio<0.01 or pos_ratio>0.99:
        thr=np.nanpercentile(s_num,95) if len(s_num)>0 else 0.0
        y=(s_num>=thr).astype(int) if len(s_num)>0 else np.zeros(len(df),dtype=int)
    return y, s_num

def force_binary_if_needed(y, numeric_score=None, min_pos_pct=1, max_pos_pct=10):
    if len(np.unique(y))>=2: return y
    if numeric_score is None: numeric_score=np.arange(len(y),dtype=float)
    for p in range(min_pos_pct, max_pos_pct+1):
        thr=np.nanpercentile(numeric_score, 100-p)
        y2=(numeric_score>=thr).astype(int)
        if len(np.unique(y2))>=2:
            print(f"[HOTFIX] Tek-sınıf düzeltme: üst %{p} -> 1.")
            return y2
    N=len(y); y2=np.zeros(N,dtype=int); y2[N//2:]=1
    print("[HOTFIX] Zorunlu 50-50 bölme uygulandı.")
    return y2

def read_attack_intervals(path_like):
    if not path_like or not os.path.exists(path_like): return None
    labs=read_table_any(path_like); s_col=e_col=None
    for c in labs.columns:
        cl=str(c).strip().lower()
        if s_col is None and (cl.startswith("start") or "start time" in cl or cl=="start"): s_col=c
        if e_col is None and (cl.startswith("end") or "end time" in cl or cl=="end"): e_col=c
    if not s_col or not e_col: return None
    labs["_start"]=pd.to_datetime(labs[s_col],errors="coerce",dayfirst=True)
    labs["_end"]=pd.to_datetime(labs[e_col],errors="coerce",dayfirst=True)
    labs=labs.dropna(subset=["_start","_end"]).reset_index(drop=True)
    return labs[["_start","_end"]]

def label_from_intervals(df, intervals):
    if "DATETIME" not in df.columns: raise ValueError("DATETIME yok.")
    y=np.zeros(len(df),dtype=int); t=df["DATETIME"].values.astype("datetime64[ns]")
    for s,e in intervals.to_numpy():
        mask=(t>=np.datetime64(s))&(t<=np.datetime64(e)); y[mask]=1
    return y

def binarize_str(x):
    s=str(x).strip().lower()
    if s in ["on","open","true","1","high","yes"]: return 1
    if s in ["off","close","closed","false","0","low","no"]: return 0
    try: return int(float(s))
    except: return np.nan

# ------------ Window/Split/Metrics/Plots ------------
def windowize(X, y, win=256, stride=64):
    Xw, yw = [], []; T = len(X)
    for s in range(0, T - win + 1, stride):
        e = s + win; Xw.append(X[s:e]); yw.append(int(np.max(y[s:e])))
    if not Xw: return np.empty((0,win,X.shape[1])), np.empty((0,), dtype=int)
    return np.stack(Xw), np.array(yw, dtype=int)

def time_split_basic(X, y, test_ratio=0.2, val_ratio=0.2):
    T=len(X); test_n=int(T*test_ratio); trainval=T-test_n; val_n=int(trainval*val_ratio)
    Xtr, ytr = X[:trainval - val_n], y[:trainval - val_n]
    Xva, yva = X[trainval - val_n:trainval], y[trainval - val_n:trainval]
    Xte, yte = X[trainval:], y[trainval:]
    return Xtr, ytr, Xva, yva, Xte, yte

def time_split_stratified_by_time(X, y, test_ratio=0.2, val_ratio=0.2, min_pos_each=25, max_backsteps=4000):
    T = len(X)
    if T == 0: raise ValueError("Boş pencere kümesi.")
    test_n = int(T*test_ratio)
    trainval = T - test_n
    val_n = int(trainval*val_ratio)

    def make_splits(cut_test):
        trainval = cut_test
        val_n = int(trainval*val_ratio)
        Xtr, ytr = X[:trainval - val_n], y[:trainval - val_n]
        Xva, yva = X[trainval - val_n:trainval], y[trainval - val_n:trainval]
        Xte, yte = X[cut_test:], y[cut_test:]
        return Xtr,ytr,Xva,yva,Xte,yte

    cut = trainval; steps = 0
    while steps <= max_backsteps and cut > int(T*0.5):
        Xtr,ytr,Xva,yva,Xte,yte = make_splits(cut)
        ok_tr = (ytr==1).sum() >= min_pos_each and (ytr==0).sum() >= min_pos_each
        ok_va = (yva==1).sum() >= max(1, min_pos_each//2) and (yva==0).sum() >= max(1, min_pos_each//2)
        ok_te = (yte==1).sum() >= min_pos_each and (yte==0).sum() >= min_pos_each
        if ok_tr and ok_va and ok_te:
            return Xtr,ytr,Xva,yva,Xte,yte,cut
        cut -= 1; steps += 1

    print("[WARN] time-aware stratified split tam sağlanamadı; temel bölme.")
    Xtr,ytr,Xva,yva,Xte,yte = time_split_basic(X,y,test_ratio,val_ratio)
    return Xtr,ytr,Xva,yva,Xte,yte, int(T - int(T*test_ratio))

def eval_metrics(y_true, y_score, thr=0.5):
    y_pred=(y_score>=thr).astype(int)
    out = {
        "acc":  float(accuracy_score(y_true, y_pred)),
        "prec": float(precision_score(y_true, y_pred, zero_division=0)),
        "rec":  float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":   float(f1_score(y_true, y_pred, zero_division=0))
    }
    try: out["auroc"]=float(roc_auc_score(y_true, y_score))
    except: out["auroc"]=float("nan")
    try: out["aupr"]=float(average_precision_score(y_true, y_score))
    except: out["aupr"]=float("nan")
    return out

def plot_curves(y_true, y_score, prefix, out_dir):
    if len(np.unique(y_true))<2:
        print(f"[plot] '{prefix}' tek sınıf; ROC/PR atlandı."); return
    fpr,tpr,_=roc_curve(y_true,y_score)
    prec,rec,_=precision_recall_curve(y_true,y_score)
    plt.figure(); plt.plot(fpr,tpr,linewidth=2); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"{prefix} ROC"); plt.grid(True)
    plt.savefig(os.path.join(out_dir,f"{prefix}_ROC.png"),dpi=150); plt.close()
    plt.figure(); plt.plot(rec,prec,linewidth=2); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{prefix} PR"); plt.grid(True)
    plt.savefig(os.path.join(out_dir,f"{prefix}_PR.png"),dpi=150); plt.close()

def plot_feature_importance(importances, feat_names, prefix, out_dir, topk=20):
    if importances is None or len(importances)!=len(feat_names): return
    idx=np.argsort(importances)[::-1][:topk]
    plt.figure(figsize=(8,6)); plt.barh(range(len(idx)),importances[idx][::-1])
    plt.yticks(range(len(idx)),[feat_names[i] for i in idx][::-1]); plt.xlabel("Importance")
    plt.title(f"{prefix} Top-{topk} Feature Importance"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir,f"{prefix}_FeatureImportance.png"),dpi=150); plt.close()

# ------------ Torch device ------------
def get_torch_device():
    try:
        import torch
        if CONFIG["DL"]["device"]=="cuda" and torch.cuda.is_available(): return "cuda"
        if CONFIG["DL"]["device"]=="auto" and torch.cuda.is_available(): return "cuda"
        return "cpu"
    except Exception:
        return None

# ============== MAIN ==============
def main():
    torch_device=get_torch_device()
    # XGBoost opsiyonel
    xgb=None
    if "XGB" in CONFIG["MODELS"]:
        try:
            import xgboost as xgb
        except Exception:
            print("Uyarı: xgboost bulunamadı (pip install -U xgboost). XGB atlandı."); xgb=None

    # 1) Read
    try:
        path=resolve_swat_path(CONFIG["SWAT_PATH"])
    except Exception:
        path=CONFIG["SWAT_PATH"]
    if not os.path.exists(path):
        print("ERROR: Dosya yok:", path); sys.exit(1)
    print("CSV/XLSX yükleniyor:", path)
    df=read_table_any(path)
    if df is None or df.empty:
        print("ERROR: tablo boş/okunamadı."); sys.exit(1)
    df=sanitize_columns(df)
    print("Veri boyutu:", df.shape)
    print("İlk sütunlar:", df.columns.tolist()[:20])

    # 2) Time & Label
    df=parse_time_and_sort(df, CONFIG["TIME_COL"])
    df=normalize_state_to_binary(df, label_col_hint=CONFIG["LABEL_COL"])
    ycol = "ATT_FLAG" if "ATT_FLAG" in df.columns else None

    if ycol is None:
        iv=read_attack_intervals(CONFIG.get("ATTACK_LABELS_PATH",""))
        if iv is not None:
            if "DATETIME" not in df.columns:
                print("ERROR: DATETIME yok; interval etiket için lazım."); sys.exit(1)
            df["ATT_FLAG"]=label_from_intervals(df, iv); ycol="ATT_FLAG"
            print("ATT_FLAG üretildi (interval).")
        else:
            print("Etiket yok; seçici proxy üretiliyor...")
            y_proxy, s_num = make_proxy_labels_selective(df)
            y_proxy = force_binary_if_needed(y_proxy, numeric_score=s_num, min_pos_pct=1, max_pos_pct=10)
            df["ATT_FLAG"]=y_proxy.astype(int); ycol="ATT_FLAG"
            vc = dict(pd.Series(df["ATT_FLAG"]).value_counts())
            print("ATT_FLAG dağılımı:", vc)

    # 3) Feature set
    keep = [c for c in SWAT_COLS_ORDER if c in df.columns]
    if keep:
        for c in keep:
            if df[c].dtype==object:
                tmp=pd.to_numeric(df[c],errors="coerce")
                df[c]=tmp if tmp.isna().mean()<=0.5 else df[c].apply(binarize_str)
        num_cols = keep
    else:
        # fallback to all numeric except label
        for c in df.columns:
            if df[c].dtype==object:
                tmp=pd.to_numeric(df[c],errors="coerce")
                if tmp.isna().mean()<=0.5:
                    df[c]=tmp
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c!="ATT_FLAG"]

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
        print("ERROR: Veri pencere uzunluğundan küçük."); sys.exit(1)

    # 4) Scale & window
    scaler=make_scaler(CONFIG["SCALER"])
    try:
        Xs=scaler.fit_transform(X)
    except Exception as e:
        print("ERROR: Ölçekleme hatası:", e); sys.exit(1)

    W,S=CONFIG["WINDOW"], CONFIG["STRIDE"]
    print(f"Pencereleme: window={W}, stride={S}")
    Xw,yw=windowize(Xs,y,win=W,stride=S)
    if len(Xw)==0:
        print("ERROR: Pencere sayısı 0. WINDOW/STRIDE veriye uymuyor."); sys.exit(1)
    binc = np.bincount(yw) if len(yw) else np.array([])
    print("Pencere sayısı:", len(Xw), "Sınıf dağılımı:", binc)

    # 5) Split
    Xtr,ytr,Xva,yva,Xte,yte,cut_idx = time_split_stratified_by_time(
        Xw,yw,test_ratio=CONFIG["TEST_RATIO"], val_ratio=CONFIG["VAL_RATIO"],
        min_pos_each=CONFIG["SPLIT_MIN_POS_EACH"]
    )
    print(f"Split -> train:{Xtr.shape} val:{Xva.shape} test:{Xte.shape} (cut_idx={cut_idx})")
    print(f"Pozitif sayıları -> train:{(ytr==1).sum()} val:{(yva==1).sum()} test:{(yte==1).sum()}")

    if len(Xte)==0:
        print("ERROR: Test set boş."); sys.exit(1)

    # 6) ML featureization
    def _safe_slope(x):
        n = len(x)
        if n < 2: return 0.0
        t = np.arange(n, dtype=float)
        v = np.var(t)
        if v <= 0: return 0.0
        return float(np.cov(t, x, bias=True)[0,1] / v)

    def window_stats_features(Xw):
        M, W_, F = Xw.shape
        out = np.zeros((M, F*8), dtype=np.float32)
        for i in range(M):
            Xi = Xw[i]
            mean = np.nanmean(Xi, axis=0); std  = np.nanstd(Xi, axis=0)
            mn   = np.nanmin(Xi, axis=0);  mx  = np.nanmax(Xi, axis=0)
            p25  = np.nanpercentile(Xi, 25, axis=0); p75 = np.nanpercentile(Xi, 75, axis=0)
            iqr  = p75 - p25
            slope = np.array([_safe_slope(Xi[:,j]) for j in range(F)], dtype=np.float32)
            out[i,:] = np.stack([mean,std,mn,mx,p25,p75,iqr,slope], axis=0).reshape(-1)
        return out

    Xtr_f=window_stats_features(Xtr)
    Xva_f=window_stats_features(Xva) if len(Xva) else np.empty((0, Xtr_f.shape[1]), dtype=np.float32)
    Xte_f=window_stats_features(Xte)

    pos=max(1,int((ytr==1).sum())); neg=max(1,int((ytr==0).sum()))
    spw=neg/pos
    print(f"scale_pos_weight (train): {spw:.3f}")

    out_dir=CONFIG["OUT_DIR"]; rows_metrics=[]

    # 7) ML
    def run_ml(name):
        nonlocal rows_metrics
        print(f"\n===== MODEL: {name} =====")
        if name!="IF" and len(np.unique(ytr))<2:
            print(f"[SKIP] {name}: Train tek sınıf; atlandı."); return

        if name=="LR":
            from sklearn.linear_model import SGDClassifier
            clf = SGDClassifier(loss="log_loss", class_weight="balanced",
                                max_iter=2000, tol=1e-3, n_iter_no_change=5,
                                learning_rate="optimal", alpha=1e-4, random_state=CONFIG["SEED"])
        elif name=="RF":
            clf=RandomForestClassifier(n_estimators=300,class_weight="balanced",
                                       random_state=CONFIG["SEED"], n_jobs=-1)
        elif name=="XGB":
            if xgb is None: print("XGB atlandı."); return
            params=dict(CONFIG["XGB_PARAMS"]); params["scale_pos_weight"]=spw
            clf=xgb.XGBClassifier(**params, eval_metric="aucpr")
        elif name=="KNN":
            clf=KNeighborsClassifier(n_neighbors=7, weights="distance", p=2)
        elif name=="SVM":
            pca_k = min(128, Xtr_f.shape[1])
            svm = SVC(C=1.0,kernel="rbf",gamma="scale",probability=True,
                      class_weight="balanced",random_state=CONFIG["SEED"])
            clf = Pipeline(steps=[("pca", PCA(n_components=pca_k, random_state=CONFIG["SEED"])),
                                  ("svm", svm)])
        elif name=="IF":
            clf=IsolationForest(n_estimators=400,contamination="auto",
                                random_state=CONFIG["SEED"], n_jobs=-1)
        else:
            print("Bilinmeyen ML:", name); return

        if name=="IF":
            clf.fit(Xtr_f)
            sr=clf.decision_function(Xte_f)  # büyük=normal
            y_score=1.0 - ((sr - sr.min())/(sr.max()-sr.min()+1e-12))
        else:
            if name=="XGB" and len(Xva_f)>0:
                trained=False
                try:
                    clf.fit(Xtr_f,ytr,eval_set=[(Xtr_f,ytr),(Xva_f,yva)],verbose=False,
                            early_stopping_rounds=CONFIG["EARLY_STOPPING"])
                    trained=True; print("Fit: early stopping.")
                except TypeError:
                    print("Uyarı: XGB early_stopping yok, basit fit().")
                if not trained:
                    try: clf.fit(Xtr_f,ytr,verbose=False); print("Fit: uyumlu mod.")
                    except TypeError: clf.fit(Xtr_f,ytr); print("Fit: en uyumlu mod.")
            else:
                clf.fit(Xtr_f,ytr)

            if hasattr(clf,"predict_proba"): y_score=clf.predict_proba(Xte_f)[:,1]
            else:
                dec=clf.decision_function(Xte_f)
                y_score=(dec - dec.min())/(dec.max()-dec.min()+1e-12)

        metrics=eval_metrics(yte,y_score,thr=0.5)
        print("\n=== TEST (SWaT - %s) ===" % name)
        for k,v in metrics.items(): print(f"{k:>8s}: {v:.4f}")
        print("\nClassification Report (thr=0.5):\n",
              classification_report(yte,(y_score>=0.5).astype(int),zero_division=0))
        rows_metrics.append({"dataset":"SWaT","model":name, **metrics})

        prefix=f"SWAT_{name}"; plot_curves(yte,y_score,prefix,out_dir)

        # ---- FIX: importances isimlerini genişlet (8x istatistik) ----
        try:
            importances = getattr(clf, "feature_importances_", None)
            if importances is not None:
                stat_names = ["mean","std","min","max","p25","p75","iqr","slope"]
                expanded_names = []
                for stat in stat_names:
                    for base in base_feat_names:
                        expanded_names.append(f"{base}__{stat}")
                if len(importances) == len(expanded_names):
                    fi_df = pd.DataFrame({"feature": expanded_names, "importance": importances})
                    fi_path = os.path.join(out_dir, f"swat_{name.lower()}_feature_importance.csv")
                    fi_df.sort_values("importance", ascending=False).to_csv(fi_path, index=False)
                    plot_feature_importance(importances, np.array(expanded_names), prefix, out_dir, topk=20)
                    print("Özellik önemi ->", fi_path)
                else:
                    print(f"[INFO] Importances uzunluğu beklenenden farklı: {len(importances)} != {len(expanded_names)}; CSV/plot atlandı.")
        except Exception as e:
            print("Özellik önemi çıkarılamadı:", e)

    # 8) DL
    def run_dl(name):
        nonlocal rows_metrics, torch_device
        if torch_device is None:
            print(f"Uyarı: PyTorch yok. {name} atlandı."); return

        import torch, torch.nn as nn, torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
        from torch.optim import Adam

        print(f"\n===== MODEL: {name} =====")
        B=CONFIG["DL"]["batch_size"]
        Xtr_t=torch.tensor(Xtr,dtype=torch.float32); ytr_t=torch.tensor(ytr,dtype=torch.float32)
        Xva_t=torch.tensor(Xva,dtype=torch.float32) if len(Xva) else None
        yva_t=torch.tensor(yva,dtype=torch.float32) if len(Xva) else None
        Xte_t=torch.tensor(Xte,dtype=torch.float32); yte_t=torch.tensor(yte,dtype=torch.float32)

        tr_loader=DataLoader(TensorDataset(Xtr_t,ytr_t),batch_size=B,shuffle=True)
        te_loader=DataLoader(TensorDataset(Xte_t,yte_t),batch_size=B,shuffle=False)
        va_loader=DataLoader(TensorDataset(Xva_t,yva_t),batch_size=B,shuffle=False) if Xva_t is not None else None

        F_in=Xtr.shape[-1]; Wlen=Xtr.shape[1]

        class GraphConv1D(nn.Module):
            def __init__(self,F_in,F_out,A_hat):
                super().__init__()
                self.A=nn.Parameter(torch.tensor(A_hat,dtype=torch.float32),requires_grad=False)
                self.lin=nn.Linear(F_in,F_out)
            def forward(self,x):  # (B,W,F)
                Ax=torch.matmul(x,self.A.T); return self.lin(Ax)

        def build_adj(Xtr_np):
            thr=CONFIG["ADJ"]["threshold"]
            C=np.corrcoef(Xtr_np.reshape(-1,Xtr_np.shape[-1]),rowvar=False)
            C=np.nan_to_num(C); A=(np.abs(C)>=thr).astype(float); np.fill_diagonal(A,1.0)
            deg=A.sum(axis=1)+1e-6; D_inv_s=np.diag(1.0/np.sqrt(deg))
            return D_inv_s @ A @ D_inv_s

        class CNN1D(nn.Module):
            def __init__(self,F_in):
                super().__init__()
                self.net=nn.Sequential(
                    nn.Conv1d(F_in,64,5,padding=2), nn.ReLU(), nn.BatchNorm1d(64),
                    nn.Conv1d(64,64,5,padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(1)
                ); self.fc=nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64,1))
            def forward(self,x):
                x=x.permute(0,2,1); h=self.net(x); return self.fc(h).squeeze(-1)

        class CNN_LSTM(nn.Module):
            def __init__(self,F_in):
                super().__init__()
                self.conv=nn.Sequential(nn.Conv1d(F_in,64,5,padding=2), nn.ReLU(), nn.BatchNorm1d(64))
                self.lstm=nn.LSTM(64,64,1,batch_first=True,bidirectional=True)
                self.fc=nn.Sequential(nn.Linear(128,64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64,1))
            def forward(self,x):
                x=x.permute(0,2,1); h=self.conv(x); h=h.permute(0,2,1); h,_=self.lstm(h); h=h.mean(1); return self.fc(h).squeeze(-1)

        class AE_CNN(nn.Module):
            def __init__(self, F_in, Wlen):
                super().__init__(); C=32
                self.enc=nn.Sequential(
                    nn.Conv1d(F_in,C,5,padding=2), nn.ReLU(),
                    nn.Conv1d(C,C,5,padding=2), nn.ReLU(),
                    nn.AdaptiveAvgPool1d(Wlen//4)
                )
                self.dec=nn.Sequential(
                    nn.Upsample(size=Wlen,mode="linear",align_corners=False),
                    nn.Conv1d(C,F_in,3,padding=1)
                )
                self.cls=nn.Sequential(
                    nn.Flatten(), nn.Linear(C*(Wlen//4),64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64,1)
                )
            def forward(self,x):
                xch=x.permute(0,2,1); z=self.enc(xch); xr=self.dec(z); logits=self.cls(z)
                return logits.squeeze(-1), xr.permute(0,2,1)

        class GNN_CNN(nn.Module):
            def __init__(self,F_in,A_hat):
                super().__init__(); self.gc1=GraphConv1D(F_in,64,A_hat)
                self.conv=nn.Sequential(nn.ReLU(), nn.Conv1d(64,64,5,padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
                self.fc=nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64,1))
            def forward(self,x):
                h=self.gc1(x); h=h.permute(0,2,1); h=self.conv(h); return self.fc(h).squeeze(-1)

        class AquaGraphTConv(nn.Module):
            def __init__(self,F_in,A_hat):
                super().__init__(); self.gc=GraphConv1D(F_in,64,A_hat)
                self.t1=nn.Conv1d(64,64,3,padding=1); self.t2=nn.Conv1d(64,64,9,padding=4)
                self.bn=nn.BatchNorm1d(128); self.fc=nn.Sequential(nn.Flatten(), nn.Linear(128,64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64,1))
            def forward(self,x):
                h=self.gc(x); h=h.permute(0,2,1); h1=torch.relu(self.t1(h)); h2=torch.relu(self.t2(h))
                hcat=torch.cat([h1.mean(-1,keepdim=True), h2.mean(-1,keepdim=True)], dim=1)
                hcat=self.bn(hcat).squeeze(-1); return self.fc(hcat).squeeze(-1)

        A_hat=build_adj(Xtr)

        if name=="CNN1D": net=CNN1D(F_in)
        elif name=="CNN_LSTM": net=CNN_LSTM(F_in)
        elif name=="AE_CNN": net=AE_CNN(F_in, Wlen=Wlen)
        elif name=="GNN_CNN": net=GNN_CNN(F_in,A_hat)
        elif name=="AquaGraphTConv": net=AquaGraphTConv(F_in,A_hat)
        else: return

        net.to(torch_device)
        opt=Adam(net.parameters(), lr=CONFIG["DL"]["lr"], weight_decay=CONFIG["DL"]["weight_decay"])

        def eval_loader(loader, model_name):
            net.eval(); ys=[]; ps=[]
            with torch.no_grad():
                for xb,yb in loader:
                    xb=xb.to(torch_device); yb=yb.to(torch_device)
                    if model_name=="AE_CNN":
                        logits,_=net(xb)
                    else:
                        logits=net(xb)
                    prob=torch.sigmoid(logits)
                    ys.append(yb.cpu().numpy()); ps.append(prob.cpu().numpy())
            y_true=np.concatenate(ys); y_score=np.concatenate(ps).reshape(-1)
            return eval_metrics(y_true,y_score), y_true, y_score

        def loss_and_logits(model_name, xb, yb):
            if model_name=="AE_CNN":
                logits, xr = net(xb)
                bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, yb)
                rec = torch.nn.functional.mse_loss(xr, xb)
                return bce + 0.1*rec, logits
            else:
                logits = net(xb)
                return torch.nn.functional.binary_cross_entropy_with_logits(logits, yb), logits

        best_aupr=-1.0; no_impr=0; patience=CONFIG["DL"]["patience"]
        best_path=os.path.join(CONFIG["OUT_DIR"], f"swat_{name.lower()}_best.pt")

        for ep in range(1, CONFIG["DL"]["epochs"]+1):
            net.train(); losses=[]
            for xb,yb in tr_loader:
                xb=xb.to(torch_device); yb=yb.to(torch_device)
                L, logits = loss_and_logits(name, xb, yb)
                opt.zero_grad(); L.backward(); opt.step(); losses.append(L.item())
            msg=f"[{name}] epoch {ep} train_loss={np.mean(losses):.4f}"
            if va_loader is not None:
                mets_va,_,_=eval_loader(va_loader,name)
                msg+=f" | val_aupr={mets_va['aupr']:.4f}"
                if mets_va["aupr"]>best_aupr+1e-6:
                    best_aupr=mets_va["aupr"]; no_impr=0; import torch; torch.save(net.state_dict(),best_path)
                else:
                    no_impr+=1
            print(msg)
            if va_loader is not None and no_impr>=patience:
                print("Early stop."); break

        if os.path.exists(best_path):
            import torch
            net.load_state_dict(torch.load(best_path, map_location=torch_device))
            print("Best weights yüklendi ->", best_path)

        mets_te, y_true, y_score = eval_loader(te_loader,name)
        print("\n=== TEST (SWaT - %s) ===" % name)
        for k,v in mets_te.items(): print(f"{k:>8s}: {v:.4f}")
        print("\nClassification Report (thr=0.5):\n",
              classification_report(y_true.astype(int),(y_score>=0.5).astype(int),zero_division=0))
        rows_metrics.append({"dataset":"SWaT","model":name, **mets_te})
        plot_curves(y_true,y_score,f"SWAT_{name}",CONFIG["OUT_DIR"])

    # Run all
    for m in CONFIG["MODELS"]:
        if m in ["LR","RF","XGB","KNN","SVM","IF"]:
            run_ml(m)
    for m in CONFIG["MODELS"]:
        if m in ["CNN1D","CNN_LSTM","AE_CNN","GNN_CNN","AquaGraphTConv"]:
            run_dl(m)

    # Save metrics
    if rows_metrics:
        met_path=os.path.join(CONFIG["OUT_DIR"],"metrics_swat_all.csv")
        pd.DataFrame(rows_metrics).to_csv(met_path,index=False)
        print("\nKaydedildi ->", met_path)
    print("\nBitti. Çıktılar:", os.path.abspath(CONFIG["OUT_DIR"]))

if __name__=="__main__":
    main()
