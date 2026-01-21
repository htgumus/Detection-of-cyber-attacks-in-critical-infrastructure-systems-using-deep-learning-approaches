#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WADI – All-in-One STRAT v4
- Etiket: LABEL_COL -> ATTACK_LABELS_PATH -> seçici proxy (+tek-sınıf düzeltme)
- Yeni zaman-farkındalıklı *pozitif-dengeli* bölme (train/val/test her birinde pozitif & negatif garanti)
- ML (istatistik özellikleri): LR(SGD), RF, XGB, KNN, SVM(RBF+PCA), IF
- DL: CNN1D, CNN_LSTM, AE_CNN, GNN_CNN, AquaGraphTConv
- Çıktılar: ROC/PR, metrics_wadi_all.csv, (RF/XGB) feature importance, (DL) *_best.pt
"""

import os, sys, random, warnings
from io import StringIO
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

# ================= CONFIG =================
CONFIG = {
    "WADI_PATH": r"C:/Users/Asus/Downloads/wadi.csv",
    "ATTACK_LABELS_PATH": r"",       # Start/End içeren CSV (opsiyonel)
    "LABEL_COL": None,               # CSV’de gerçek etiket kolonu varsa (örn: "Attack")
    "TIME_COL": None,                # otomatik DATETIME; istersen "DATETIME"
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
    "ADJ": {"threshold": 0.2},       # graph için |corr| eşiği
    "SPLIT_MIN_POS_EACH": 25,       # her split’te en az bu kadar pozitif pencere hedefi
    "OUT_DIR": "reports",
    "SEED": 42
}
# ==========================================

warnings.filterwarnings("ignore")
np.random.seed(CONFIG["SEED"]); random.seed(CONFIG["SEED"])
os.makedirs(CONFIG["OUT_DIR"], exist_ok=True)

# ---------- IO ----------
def read_csv_any(path):
    encs = ["utf-8","utf-8-sig","cp1254","iso-8859-9","latin1"]
    for enc in encs:
        try: return pd.read_csv(path, encoding=enc, engine="python")
        except Exception: pass
    with open(path,"rb") as f: raw=f.read()
    txt = raw.decode("latin1", errors="replace")
    return pd.read_csv(StringIO(txt), engine="python")

def make_scaler(name):
    if name=="robust": return RobustScaler()
    if name=="minmax": return MinMaxScaler()
    return StandardScaler()

def ensure_datetime(df):
    if "DATETIME" not in df.columns and {"Date","Time"}.issubset(df.columns):
        df["DATETIME"] = pd.to_datetime(df["Date"].astype(str)+" "+df["Time"].astype(str),
                                        errors="coerce", dayfirst=True)
    elif "DATETIME" not in df.columns and "Date" in df.columns:
        try: df["DATETIME"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
        except Exception: pass
    return df

def auto_find_col(df, cands):
    for c in cands:
        if c in df.columns: return c
    return None

# ---------- pencere/split/metrics/plots ----------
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

def time_split_stratified_by_time(X, y, test_ratio=0.2, val_ratio=0.2,
                                  min_pos_each=25, max_backsteps=100000):
    """
    Zaman sıralı kalır. Kesim noktaları pozitif yoğunluğuna göre seçilir:
      1) Test kesimi (cut_test): sondan başlayıp >=min_pos_each pozitif kalacak şekilde bulunur.
      2) Val kesimi (cut_val): trainval bölümünün sonundan sola doğru, val içinde >=min_pos_each//2 pozitif olacak şekilde bulunur.
    Olmazsa min_pos_each kademeli düşürülür. Hiçbiri sağlanamazsa klasik bölmeye düşülür.
    """
    T = len(X)
    if T == 0:
        raise ValueError("Boş pencere kümesi.")

    y = np.asarray(y, dtype=int)
    if (y==1).sum()==0 or (y==0).sum()==0:
        print("[WARN] y tek sınıf; klasik bölme.")
        return time_split_basic(X, y, test_ratio, val_ratio) + (int(T - int(T*test_ratio)),)

    # --- TEST kesimi: sondan itibaren yeterli pozitif olacak bir suffix bırak
    def find_test_cut(required_pos):
        pos_suffix = 0
        cut = T - 1
        for i in range(T-1, -1, -1):
            if y[i] == 1:
                pos_suffix += 1
            # yeterli pozitif kaldı ve test boyutu da çok küçük değilse kabul
            if pos_suffix >= required_pos and (T - i) >= max(100, int(0.03*T)):
                cut = i
                break
        return max(cut, int(T*0.5))  # test en az zamanın ikinci yarısında başlasın

    # --- VAL kesimi: trainval içinde sonda, yeterli pozitif olacak şekilde
    def find_val_cut(cut_test, required_pos_val):
        prefix_pos = np.cumsum((y[:cut_test] == 1).astype(int))
        min_val_len = max(100, int(0.02*cut_test))
        for cut_val in range(cut_test - min_val_len, 0, -1):
            pos_in_val = prefix_pos[cut_test-1] - (prefix_pos[cut_val-1] if cut_val>0 else 0)
            if pos_in_val >= required_pos_val:
                return cut_val
        return max(0, cut_test - min_val_len)

    req = int(min_pos_each)
    while req >= 1:
        cut_test = find_test_cut(req)
        Xte, yte = X[cut_test:], y[cut_test:]
        req_val = max(1, req // 2)
        cut_val = find_val_cut(cut_test, req_val)
        Xtr, ytr = X[:cut_val], y[:cut_val]
        Xva, yva = X[cut_val:cut_test], y[cut_val:cut_test]

        ok_tr = (ytr==1).sum() >= req and (ytr==0).sum() >= req
        ok_va = (yva==1).sum() >= req_val and (yva==0).sum() >= req_val
        ok_te = (yte==1).sum() >= req and (yte==0).sum() >= req
        if ok_tr and ok_va and ok_te:
            return Xtr,ytr,Xva,yva,Xte,yte,cut_test
        req -= 1

    print("[WARN] Pozitif dengeli kesim bulunamadı; klasik bölme.")
    Xtr,ytr,Xva,yva,Xte,yte = time_split_basic(X, y, test_ratio, val_ratio)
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
    plt.figure(); plt.plot(fpr,tpr,linewidth=2); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"{prefix} ROC")
    plt.grid(True); plt.savefig(os.path.join(out_dir,f"{prefix}_ROC.png"),dpi=150); plt.close()
    plt.figure(); plt.plot(rec,prec,linewidth=2); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{prefix} PR")
    plt.grid(True); plt.savefig(os.path.join(out_dir,f"{prefix}_PR.png"),dpi=150); plt.close()

def plot_feature_importance(importances, feat_names, prefix, out_dir, topk=20):
    idx=np.argsort(importances)[::-1][:topk]
    plt.figure(figsize=(8,6)); plt.barh(range(len(idx)),importances[idx][::-1])
    plt.yticks(range(len(idx)),[feat_names[i] for i in idx][::-1]); plt.xlabel("Importance")
    plt.title(f"{prefix} Top-{topk} Feature Importance"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir,f"{prefix}_FeatureImportance.png"),dpi=150); plt.close()

# ---------- attack interval ----------
def read_attack_intervals(path_like):
    if not path_like or not os.path.exists(path_like): return None
    labs=read_csv_any(path_like); s_col=e_col=None
    for c in labs.columns:
        cl=c.strip().lower()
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

# ---------- HOTFIX: proxy + ikili sınıf güvencesi ----------
def robust_z(x):
    x=np.asarray(x,dtype=float); med=np.nanmedian(x); mad=np.nanmedian(np.abs(x-med))+1e-9
    return (x-med)/(1.4826*mad)

def anomaly_score_numeric(df_num):
    if df_num.empty: return np.zeros(len(df_num),dtype=float)
    scores=np.zeros(len(df_num),dtype=float)
    for c in df_num.columns:
        x=df_num[c].astype(float).values
        z=np.abs(robust_z(x)); dz=np.abs(robust_z(np.diff(x,prepend=x[:1])))
        scores += z + 0.5*dz
    smin,smax=np.nanmin(scores),np.nanmax(scores)
    if smax>smin: scores=(scores-smin)/(smax-smin)
    else: scores=np.zeros_like(scores)
    return scores

def make_proxy_labels_selective(df):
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
        thr=np.nanpercentile(s_num,95)  # istersen 90 yapıp daha fazla 1 üretebilirsin
        y=(s_num>=thr).astype(int)
    return y, s_num

def force_binary_if_needed(y, numeric_score=None, min_pos_pct=1, max_pos_pct=10):
    if len(np.unique(y))>=2: return y
    if numeric_score is None: numeric_score=np.arange(len(y),dtype=float)
    for p in range(min_pos_pct, max_pos_pct+1):
        thr=np.nanpercentile(numeric_score, 100-p)
        y2=(numeric_score>=thr).astype(int)
        if len(np.unique(y2))>=2:
            print(f"[HOTFIX] Tek-sınıf düzeltme: üst %{p} -> 1."); return y2
    N=len(y); y2=np.zeros(N,dtype=int); y2[N//2:]=1
    print("[HOTFIX] Zorunlu 50-50 bölme uygulandı."); return y2

# ---------- ML için pencere-istatistik özellikleri ----------
def _safe_slope(x):
    n = len(x)
    if n < 2: return 0.0
    t = np.arange(n, dtype=float)
    v = np.var(t)
    if v <= 0: return 0.0
    return float(np.cov(t, x, bias=True)[0,1] / v)

def window_stats_features(Xw):
    """
    Xw: (M, W, F) -> (M, F*8)  [mean,std,min,max,p25,p75,iqr,slope]
    """
    M, W, F = Xw.shape
    out = np.zeros((M, F*8), dtype=np.float32)
    for i in range(M):
        Xi = Xw[i]
        mean = np.nanmean(Xi, axis=0)
        std  = np.nanstd(Xi, axis=0)
        mn   = np.nanmin(Xi, axis=0)
        mx   = np.nanmax(Xi, axis=0)
        p25  = np.nanpercentile(Xi, 25, axis=0)
        p75  = np.nanpercentile(Xi, 75, axis=0)
        iqr  = p75 - p25
        slope = np.array([_safe_slope(Xi[:,j]) for j in range(F)], dtype=np.float32)
        out[i,:] = np.stack([mean,std,mn,mx,p25,p75,iqr,slope], axis=0).reshape(-1)
    return out

# ---------- DL cihaz ----------
def get_torch_device():
    try:
        import torch
        if CONFIG["DL"]["device"]=="cuda" and torch.cuda.is_available(): return "cuda"
        if CONFIG["DL"]["device"]=="auto" and torch.cuda.is_available(): return "cuda"
        return "cpu"
    except Exception:
        return None

# ================= MAIN =================
def main():
    torch_device=get_torch_device()
    xgb=None
    if "XGB" in CONFIG["MODELS"]:
        try:
            import xgboost as xgb
        except Exception:
            print("Uyarı: xgboost yok (pip install -U xgboost). XGB atlandı."); xgb=None

    path=CONFIG["WADI_PATH"]
    if not os.path.exists(path):
        print("ERROR: Dosya yok:", path); sys.exit(1)

    print("CSV yükleniyor:", path)
    df=read_csv_any(path)
    print("Veri boyutu:", df.shape)
    print("İlk sütunlar:", df.columns.tolist()[:20])

    df=ensure_datetime(df)
    tcol=CONFIG["TIME_COL"] or ("DATETIME" if "DATETIME" in df.columns else None)
    if tcol and tcol in df.columns:
        try:
            df[tcol]=pd.to_datetime(df[tcol],errors="coerce")
            df=df.sort_values(tcol).reset_index(drop=True)
        except Exception: pass

    # --- Label belirle/üret ---
    ycol=CONFIG["LABEL_COL"] or auto_find_col(df, ["ATT_FLAG","Attack","ATTACK","attack","Normal/Attack","Label","label","Target"])
    if not ycol:
        iv=read_attack_intervals(CONFIG.get("ATTACK_LABELS_PATH",""))
        if iv is not None:
            if "DATETIME" not in df.columns:
                print("ERROR: DATETIME yok; interval etiket için lazım."); sys.exit(1)
            df["ATT_FLAG"]=label_from_intervals(df, iv); ycol="ATT_FLAG"
            print("ATT_FLAG üretildi (interval).")
        else:
            print("Etiket sütunu bulunamadı; seçici proxy ATT_FLAG üretiliyor...")
            y_proxy, s_num = make_proxy_labels_selective(df)
            y_proxy = force_binary_if_needed(y_proxy, numeric_score=s_num, min_pos_pct=1, max_pos_pct=10)
            df["ATT_FLAG"]=y_proxy.astype(int); ycol="ATT_FLAG"
            print("ATT_FLAG dağılımı:", dict(pd.Series(df["ATT_FLAG"]).value_counts()))

    # --- Sayısal + etiket ---
    df_num=df.select_dtypes(include=[np.number]).copy()
    if ycol not in df_num.columns: df_num[ycol]=df[ycol].astype(int)
    df_num=df_num.fillna(method="ffill").fillna(method="bfill").fillna(0)

    y=df_num[ycol].astype(int).values
    feat_df=df_num.drop(columns=[ycol])
    X=feat_df.values; feat_names=feat_df.columns.to_numpy()
    print("Sayısal X şekli:", X.shape, " y şekli:", y.shape)

    if X.shape[0]<CONFIG["WINDOW"]:
        print("ERROR: Veri pencere uzunluğundan küçük."); sys.exit(1)

    scaler=make_scaler(CONFIG["SCALER"]); Xs=scaler.fit_transform(X)

    W,S=CONFIG["WINDOW"], CONFIG["STRIDE"]
    print(f"Pencereleme: window={W}, stride={S}")
    Xw,yw=windowize(Xs,y,win=W,stride=S)
    print("Pencere sayısı:", len(Xw), "Sınıf dağılımı:", np.bincount(yw) if len(yw) else [])

    # --- Pozitif-dengeli zaman bölmesi ---
    Xtr,ytr,Xva,yva,Xte,yte,cut_idx = time_split_stratified_by_time(
        Xw,yw,test_ratio=CONFIG["TEST_RATIO"], val_ratio=CONFIG["VAL_RATIO"],
        min_pos_each=CONFIG["SPLIT_MIN_POS_EACH"]
    )
    print(f"Split -> train:{Xtr.shape} val:{Xva.shape} test:{Xte.shape} (cut_idx={cut_idx})")
    print(f"Pozitif sayıları -> train:{(ytr==1).sum()} val:{(yva==1).sum()} test:{(yte==1).sum()}")

    if len(Xte)==0:
        print("ERROR: Test set boş."); sys.exit(1)

    # --- ML için istatistik özellik matrisi ---
    Xtr_f=window_stats_features(Xtr)
    Xva_f=window_stats_features(Xva) if len(Xva) else np.empty((0, Xtr_f.shape[1]), dtype=np.float32)
    Xte_f=window_stats_features(Xte)

    pos=max(1,int((ytr==1).sum())); neg=max(1,int((ytr==0).sum()))
    spw=neg/pos
    print(f"scale_pos_weight (train): {spw:.3f}")

    out_dir=CONFIG["OUT_DIR"]; rows_metrics=[]

    # -------- ML --------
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
        print("\n=== TEST (WADI - %s) ===" % name)
        for k,v in metrics.items(): print(f"{k:>8s}: {v:.4f}")
        print("\nClassification Report (thr=0.5):\n",
              classification_report(yte,(y_score>=0.5).astype(int),zero_division=0))
        rows_metrics.append({"dataset":"WADI","model":name, **metrics})

        prefix=f"WADI_{name}"; plot_curves(yte,y_score,prefix,out_dir)

        try:
            importances=getattr(clf,"feature_importances_",None)
            if importances is not None:
                fi_df=pd.DataFrame({"feature":[f"f{i}" for i in range(len(importances))],
                                    "importance":importances})
                fi_path=os.path.join(out_dir,f"wadi_{name.lower()}_feature_importance.csv")
                fi_df.sort_values("importance",ascending=False).to_csv(fi_path,index=False)
                plot_feature_importance(importances, np.array([f"f{i}" for i in range(len(importances))]),
                                        prefix, out_dir, topk=20)
                print("Özellik önemi kaydedildi ->", fi_path)
        except Exception as e:
            print("Özellik önemi çıkarılamadı:", e)

    # -------- DL --------
    def run_dl(name):
        nonlocal rows_metrics, torch_device
        if torch_device is None:
            print(f"Uyarı: PyTorch bulunamadı. {name} atlandı."); return

        import torch, torch.nn as nn, torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
        from torch.optim import Adam

        print(f"\n===== MODEL: {name} =====")
        B=CONFIG["DL"]["batch_size"]
        Xtr_t=torch.tensor(Xtr,dtype=torch.float32); ytr_t=torch.tensor(ytr,dtype=torch.float32)
        Xte_t=torch.tensor(Xte,dtype=torch.float32); yte_t=torch.tensor(yte,dtype=torch.float32)
        if len(Xva): Xva_t=torch.tensor(Xva,dtype=torch.float32); yva_t=torch.tensor(yva,dtype=torch.float32)
        else: Xva_t=None; yva_t=None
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
            def __init__(self,F_in,W):
                super().__init__(); C=32
                self.enc=nn.Sequential(nn.Conv1d(F_in,C,5,padding=2), nn.ReLU(),
                                       nn.Conv1d(C,C,5,padding=2), nn.ReLU(),
                                       nn.AdaptiveAvgPool1d(W//4))
                self.dec=nn.Sequential(nn.Upsample(size=W,mode="linear",align_corners=False),
                                       nn.Conv1d(C,F_in,3,padding=1))
                self.cls=nn.Sequential(nn.Flatten(), nn.Linear(C*(W//4),64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64,1))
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
                h=self.gc(x); h=h.permute(0,2,1); h1=nn.functional.relu(self.t1(h)); h2=nn.functional.relu(self.t2(h))
                hcat=torch.cat([h1.mean(-1,keepdim=True), h2.mean(-1,keepdim=True)], dim=1)
                hcat=self.bn(hcat).squeeze(-1); return self.fc(hcat).squeeze(-1)

        A_hat=build_adj(Xtr)

        if name=="CNN1D": net=CNN1D(F_in)
        elif name=="CNN_LSTM": net=CNN_LSTM(F_in)
        elif name=="AE_CNN": net=AE_CNN(F_in,Wlen)
        elif name=="GNN_CNN": net=GNN_CNN(F_in,A_hat)
        elif name=="AquaGraphTConv": net=AquaGraphTConv(F_in,A_hat)
        else: return

        net.to(torch_device); opt=Adam(net.parameters(), lr=CONFIG["DL"]["lr"], weight_decay=CONFIG["DL"]["weight_decay"])

        def eval_loader(loader, model_name):
            net.eval(); ys=[]; ps=[]
            with torch.no_grad():
                for xb,yb in loader:
                    xb=xb.to(torch_device)
                    if model_name=="AE_CNN":
                        logits,_=net(xb)
                    else:
                        logits=net(xb)
                    prob=torch.sigmoid(logits)
                    ys.append(yb.numpy()); ps.append(prob.cpu().numpy())
            y_true=np.concatenate(ys); y_score=np.concatenate(ps).reshape(-1)
            return eval_metrics(y_true,y_score), y_true, y_score

        def loss_and_logits(model_name, xb, yb):
            if model_name=="AE_CNN":
                logits, xr = net(xb)
                bce = nn.functional.binary_cross_entropy_with_logits(logits, yb)
                rec = nn.functional.mse_loss(xr, xb)
                return bce + 0.1*rec, logits
            else:
                logits = net(xb)
                return nn.functional.binary_cross_entropy_with_logits(logits, yb), logits

        best_aupr=-1.0; patience=CONFIG["DL"]["patience"]; no_impr=0
        best_path=os.path.join(CONFIG["OUT_DIR"], f"wadi_{name.lower()}_best.pt")

        for ep in range(1, CONFIG["DL"]["epochs"]+1):
            net.train(); losses=[]
            for xb,yb in tr_loader:
                xb=xb.to(torch_device); yb=yb.to(torch_device)
                L, _ = loss_and_logits(name, xb, yb)
                opt.zero_grad(); L.backward(); opt.step(); losses.append(L.item())
            msg=f"[{name}] epoch {ep} train_loss={np.mean(losses):.4f}"
            if va_loader is not None:
                mets_va,_,_=eval_loader(va_loader,name)
                msg+=f" | val_aupr={mets_va['aupr']:.4f}"
                if mets_va["aupr"]>best_aupr+1e-6:
                    best_aupr=mets_va["aupr"]; no_impr=0; torch.save(net.state_dict(),best_path)
                else:
                    no_impr+=1
            print(msg)
            if va_loader is not None and no_impr>=patience:
                print("Early stop."); break

        if os.path.exists(best_path):
            net.load_state_dict(torch.load(best_path, map_location=torch_device))
            print("Best weights yüklendi ->", best_path)

        mets_te, y_true, y_score = eval_loader(te_loader,name)
        print("\n=== TEST (WADI - %s) ===" % name)
        for k,v in mets_te.items(): print(f"{k:>8s}: {v:.4f}")
        print("\nClassification Report (thr=0.5):\n",
              classification_report(y_true,(y_score>=0.5).astype(int),zero_division=0))
        rows_metrics.append({"dataset":"WADI","model":name, **mets_te})
        plot_curves(y_true,y_score,f"WADI_{name}",CONFIG["OUT_DIR"])

    # ---- çalıştır ----
    for m in CONFIG["MODELS"]:
        if m in ["LR","RF","XGB","KNN","SVM","IF"]:
            run_ml(m)
    for m in CONFIG["MODELS"]:
        if m in ["CNN1D","CNN_LSTM","AE_CNN","GNN_CNN","AquaGraphTConv"]:
            run_dl(m)

    if rows_metrics:
        met_path=os.path.join(CONFIG["OUT_DIR"],"metrics_wadi_all.csv")
        pd.DataFrame(rows_metrics).to_csv(met_path,index=False)
        print("\nKaydedildi ->", met_path)
    print("\nBitti. Çıktılar:", os.path.abspath(CONFIG["OUT_DIR"]))

if __name__=="__main__":
    main()
