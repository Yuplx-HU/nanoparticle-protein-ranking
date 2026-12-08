"""把本轮网格的「最终单模型」复现成可解释的模型对象（供 SHAP 使用）。

为什么需要这个脚本
------------------
`train_grid.py` 在内存里 fit 了最终模型、算了指标，但**没有落盘 model.joblib**，
只留下 `05_selected/<cond>/<split>/<set>/final_<model>.json`（超参 + 特征 + 指标）。
SHAP 需要一个真实的估计器对象，所以这里用记录下来的 `best_params` 在
outer_train 上再 `fit` 一次 —— 不重跑 TPE、不改特征、不换样本，秒级完成。

★ 硬校验：重训模型在 66 对独立测试集上的 ACC/MCC/AUROC 等 7 项必须与
  `final_<model>.json.clf` 逐位一致（1e-9）。对不上立即报错退出，
  绝不把口径不明的模型交给 SHAP。

与旧口径的关系
--------------
本脚本只读 `05_selected/` 与 `04_split/`，**完全不碰** `06_models/` 下任何
折模型或旧 final 模型。特征清单来自 `final_*.json.features`，因此换档（c08→c20）
后模型与特征自动对齐。

用法
----
python 07_interpretation/scripts/fit_shap_models.py --conds c08,c12,c16,c20 --models rf,xgb_noimp
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "lib"))
SEL = WS / "05_selected"
SPLIT, SET = "pair_key_strict", "set_3"
OUT = WS / "06_models" / "shap"
SEED, TRIALS = 1412, 30
NOIMP = {"xgb_noimp", "tabpfn_noimp"}
METRICS = ["acc", "prec", "rec", "f1w", "f1m", "mcc", "auc"]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_matrix(d: Path, part: str, noimp: bool):
    suf = "_noimp" if noimp else ""
    df = pd.read_csv(d / f"X_{part}_selected{suf}.csv",
                     encoding="utf-8-sig", low_memory=False)
    feats = [c for c in df.columns if c != "y"]
    return df[feats].to_numpy(float), df["y"].to_numpy(int), feats


def get_fixed(mp, model: str) -> dict:
    """复现 `01_train_models.make_searcher` 返回给 `fit_est` 的 fixed 参数。

    库函数返回 n_jobs=6，make_searcher 会在估计器支持时覆盖成 1；这一步必须一致，
    否则 RF/XGB 的随机性/并行行为不同，指标校验可能飘。
    """
    bm = model[:-len("_noimp")] if model.endswith("_noimp") else model
    fn = {"rf": mp.rf_parameters, "xgb": mp.xgb_parameters}[bm]
    fixed, _, _ = fn("classification", "bayes", SEED)
    probe = mp.create_estimator("classification", bm, **fixed)
    if "n_jobs" in probe.get_params():
        fixed = {**fixed, "n_jobs": 1}
    return fixed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="c08,c12,c16,c20")
    ap.add_argument("--models", default="rf,xgb_noimp")
    a = ap.parse_args()

    tg = load_module("tg", WS / "06_models" / "scripts" / "train_grid.py")
    t1, mp, _ = tg.load_t1()
    OUT.mkdir(parents=True, exist_ok=True)
    report = []

    for cond in a.conds.split(","):
        base = SEL / cond / SPLIT / SET
        for model in a.models.split(","):
            meta = json.loads((base / f"final_{model}.json").read_text(encoding="utf-8"))
            noimp = model in NOIMP
            X1, y1, _ = read_matrix(base / "fold_1", "train", noimp)
            X2, y2, _ = read_matrix(base / "fold_1", "val", noimp)
            Xo, yo = np.vstack([X1, X2]), np.r_[y1, y2]
            Xte, yte, feats = read_matrix(base / "fold_1", "test", noimp)
            assert feats == meta["features"], f"{cond}/{model} 特征清单与训练不一致"
            assert len(yo) == meta.get("n_outer_train", 264)

            scaler = None
            if not noimp:
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler().fit(Xo)
                Xo, Xte = scaler.transform(Xo), scaler.transform(Xte)

            bm = model[:-len("_noimp")] if model.endswith("_noimp") else model
            est = mp.create_estimator("classification", bm,
                                      **{**get_fixed(mp, model), **meta["best_params"]})
            est.fit(Xo, yo)
            p = tg.predict(est, Xte)
            cm = tg.clf_metrics(yte, p)

            ref = meta["clf"]
            diff = {k: abs(float(cm[k]) - float(ref[k])) for k in METRICS}
            ok = max(diff.values()) < 1e-9
            print(f"  {cond}/{model:11s} n_feat={len(feats):2d} "
                  f"acc={cm['acc']:.3f} mcc={cm['mcc']:+.3f} auc={cm['auc']:.3f} "
                  f"| 校验 {'✓' if ok else '✗ 最大差 ' + f'{max(diff.values()):.2e}'}")
            if not ok:
                raise SystemExit(f"[FATAL] {cond}/{model} 指标无法复现，停止：{diff}")

            d = OUT / cond / model
            d.mkdir(parents=True, exist_ok=True)
            joblib.dump(est, d / "model.joblib")
            if scaler is not None:
                joblib.dump(scaler, d / "scaler.joblib")
            # 原始（未标准化）测试特征，供 Δφ 案例写特征值
            Xraw, _, _ = read_matrix(base / "fold_1", "test", noimp)
            pd.DataFrame(Xraw, columns=feats).to_csv(
                d / "X_test_raw.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame({"p": p}).to_csv(d / "test_pred.csv", index=False,
                                          encoding="utf-8-sig")
            report.append({"cond": cond, "model": model, "n_feat": len(feats),
                           "n_outer_train": len(yo), "n_test": len(yte),
                           "verified": True, **{k: cm[k] for k in METRICS}})

    pd.DataFrame(report).to_csv(OUT / "verify.csv", index=False,
                                encoding="utf-8-sig")
    print(f"\n[out] {OUT}  （{len(report)} 个模型，全部通过逐位校验）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
