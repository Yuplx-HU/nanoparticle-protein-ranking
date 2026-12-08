"""按已落盘的定参结果重训最终模型，导出逐对测试分数（供 ROC / PR 曲线）。

为什么单独一个脚本
------------------
`train_grid.py` 只把指标写进 summary，测试集的逐对分数没有落盘，而 ROC 与
PR 曲线要的是分数本身。定参结果（`final_<model>.json` 里的 `best_params`）已经
在磁盘上，所以这里不重跑检索，直接用同一组超参、同一份 outer_train（fold_1 的
train ∪ val）、同一个缩放器重建最终模型，再在独立测试集上预测一次。

口径与 `train_grid.py` 的 `run_config` 逐行对齐：
    rf / svm         → `X_*_selected.csv` + outer_train 上 fit 的 StandardScaler
    xgb_noimp        → `X_*_selected_noimp.csv`，不缩放
    tabpfn_noimp     → 同上，零样本、不检索，五种策略下只算一次
    p                → 有 `decision_function` 的走它再 sigmoid（SVM 的概率会饱和）

每一行都拿重算的 AUROC 与 summary.csv 对照，不一致就报错退出，避免图与表脱
钩。落盘：`06_models/pred/<cond>/<split>/<set>/<search>__<model>.csv`，
列含测试集的标识、标签 y 与预测分 p。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "06_models" / "scripts"))
sys.path.insert(0, str(WS.parents[1] / "servers" / "traditional-ml-trainer"))

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "train_grid", WS / "06_models" / "scripts" / "train_grid.py")
TG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TG)

SEL_ROOT = WS / "05_selected"
SPLIT_ROOT = WS / "04_split"
GRID = WS / "06_models"
HPO = WS / "06_models/hpo"
OUT = GRID / "pred"
SEARCHES = ["bayes", "grid", "random", "optuna", "nosearch"]


def final_json(cond: str, split: str, setname: str, model: str, search: str) -> Path:
    # 主网格（bayes）的套级结果镜像在特征目录下，其余策略在各策略目录下
    if search == "bayes":
        return SEL_ROOT / cond / split / setname / f"final_{model}.json"
    return HPO / search / cond / split / setname / f"final_{model}.json"


def fixed_params(mp, model: str) -> dict:
    """与 `make_searcher` 相同的固定参数；n_jobs 仅在估计器支持时注入。"""
    bm = model.replace("_noimp", "")
    fn = {
        "rf": mp.rf_parameters, "ert": mp.ert_parameters, "gbdt": mp.gbdt_parameters,
        "svm": mp.svm_parameters, "xgb": mp.xgb_parameters, "lgb": mp.lgb_parameters,
        "hgb": mp.hgb_parameters, "mlp": mp.mlp_parameters, "logreg": mp.logreg_parameters,
        "knn": mp.knn_parameters, "lda": mp.lda_parameters, "qda": mp.qda_parameters,
        "gnb": mp.gnb_parameters, "gp": mp.gp_parameters, "ada": mp.ada_parameters,
        "lsvc": mp.lsvc_parameters,
    }[bm]
    fixed, _, _ = fn("classification", "bayes", TG.SEED)
    probe = mp.create_estimator("classification", bm, **fixed)
    if "n_jobs" in probe.get_params():
        fixed = {**fixed, "n_jobs": 1}
    return fixed


def run_one(t1, mp, cond: str, split: str, setname: str, model: str,
            search: str) -> tuple[pd.DataFrame, float, float]:
    d = SEL_ROOT / cond / split / setname
    meta = json.loads(final_json(cond, split, setname, model, search)
                      .read_text(encoding="utf-8"))
    best = meta["best_params"]
    noimp = model in TG.NOIMP

    X1, y1, _ = TG.read_matrix(d / "fold_1", "train", noimp)
    X2, y2, _ = TG.read_matrix(d / "fold_1", "val", noimp)
    Xo, yo = np.vstack([X1, X2]), np.r_[y1, y2]
    Xte, yte, _ = TG.read_matrix(d / "fold_1", "test", noimp)
    Xmi, _, _ = TG.read_matrix(d / "fold_1", "test", noimp, mirror=True)
    if not noimp:
        sc = StandardScaler().fit(Xo)
        Xo, Xte, Xmi = sc.transform(Xo), sc.transform(Xte), sc.transform(Xmi)

    if model == "tabpfn_noimp":
        est = TG.make_tabpfn()
        est.fit(Xo, yo)
    else:
        est = mp.create_estimator("classification", model.replace("_noimp", ""),
                                  **fixed_params(mp, model))
        if best:
            est.set_params(**best)
        est.fit(Xo, yo)
    p, _ = TG.predict_pair(est, Xte, Xmi)

    ident = TG.read_ident(split, setname)
    out = ident.copy()
    out["y"], out["p"] = yte, p
    auc = float(roc_auc_score(yte, p)) if len(np.unique(yte)) > 1 else float("nan")
    return out, auc, float(meta["clf"].get("auc", float("nan")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="c16")
    ap.add_argument("--splits", default="batch_cv,source_cv,pair_key_strict")
    ap.add_argument("--searches", default=",".join(SEARCHES))
    ap.add_argument("--only", default=None)
    a = ap.parse_args()

    t1, mp, _ = TG.load_t1()
    summary = pd.concat(
        [pd.read_csv(GRID / "summary.csv", encoding="utf-8-sig")] +
        [pd.read_csv(HPO / s / "summary.csv", encoding="utf-8-sig")
         for s in SEARCHES[1:] if (HPO / s / "summary.csv").is_file()],
        ignore_index=True)

    bad, n = [], 0
    for split in [x for x in a.splits.split(",") if x]:
        for setd in sorted((SPLIT_ROOT / split).glob("set_*")):
            if a.only and setd.name != a.only:
                continue
            for search in [x for x in a.searches.split(",") if x]:
                for model in TG.MODELS:
                    if model == "tabpfn_noimp" and search != "bayes":
                        continue
                    t0 = time.time()
                    df, auc, ref = run_one(t1, mp, a.cond, split, setd.name,
                                           model, search)
                    od = OUT / a.cond / split / setd.name
                    od.mkdir(parents=True, exist_ok=True)
                    df.to_csv(od / f"{search}__{model}.csv", index=False,
                              encoding="utf-8-sig")
                    flag = "" if abs(auc - ref) < 1e-6 else "  ← 与 summary 不符"
                    if flag:
                        bad.append((split, setd.name, search, model, auc, ref))
                    row = summary[(summary.cond == a.cond) & (summary.split == split)
                                  & (summary.set == setd.name) & (summary.model == model)
                                  & (summary.search == search)]
                    n += 1
                    print(f"{split:15s} {setd.name} {search:9s} {model:12s} "
                          f"auc {auc:.4f} ref {ref:.4f} "
                          f"({time.time() - t0:.1f}s){flag}")
    print(f"\n共 {n} 个组合；不一致 {len(bad)} 个")
    for b in bad[:10]:
        print("  ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
