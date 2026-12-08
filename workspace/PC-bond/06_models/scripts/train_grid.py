"""四模型 × 五折调参的完整训练与评估（三套泛化 × 四种特征共识）。

一次调用跑完的网格
------------------
    cond   ∈ c08 / c12 / c16 / c20        特征在完整训练集上筛一次，五折共用
    split  ∈ pair_key_strict（蛋白 1 套）/ batch_cv（5 套）/ source_cv（5 套）
    model  ∈ rf / svm / xgb_noimp / tabpfn_noimp      ← 论文那四个
    折     ∈ fold_1..5                    每个模型在每折上各检一次超参

单个「套 × 共识」= 4 模型 × 5 折 = **20 个组合**，与论文口径逐字对齐。

口径（不要改，改了数字就不能并表）
----------------------------------
1. 特征：`05_selected/<cond>/<split>/<set>/` 已落盘，只在 outer_train 上筛一次。
2. 超参：每折在 **fold_val** 上检索（bayes = OptunaSearchCV + 无 torch 的高斯过程采样器，
   optuna = TPE，各 30 trials，目标 AUROC），
   与 `train_models.py` 共用同一个 `make_searcher`（PredefinedSplit 喂唯一一折）。
3. 定参：5 折各一组 → **取众数**；并列时取 fold_val 平均分最高者。
4. 定数据：用该超参在 **outer_train（fold_1 的 train ∪ val）** 上重训**一个**模型。
5. 评估：该模型在独立测试集上预测一次；同一模型在**逆位矩阵**上再预测一次，
   按净得分 $s_i=\\frac{1}{n-1}\\sum_j(p_{ij}-p_{ji})$ 排批内次序（唯一的聚合口径）。
6. 输入口径（与论文一致）：
      rf / svm         → `X_*_selected.csv`（已插补）+ 折内 StandardScaler
      xgb_noimp        → `X_*_selected_noimp.csv`（缺失保留 NaN）
      tabpfn_noimp     → 同上，且**不做超参检索**（论文里 TabPFN 是零样本，
                         调参变体实测净收益为负，已从论文口径移除）

落盘
----
    06_models/<cond>/<split>/<set>/fold_k/<model>.json   折级（best_params + val 指标）
    06_models/<cond>/<split>/<set>/final.json             套级（众数超参 + 测试集全部指标）
    06_models/summary.csv                                 一行一个 (cond, split, set, model)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "lib"))
import rank_metrics_local as R  # noqa: E402

SEL_ROOT = WS / "05_selected"
SPLIT_ROOT = WS / "04_split"
OUT = WS / "06_models"
UNITS = WS / "00_raw" / "units.csv"
TARGET = "y"
SEED = 1412
TRIALS = 30
MODELS = ["rf", "ert", "gbdt", "xgb_noimp", "lgb_noimp", "hgb_noimp", "svm",
          "mlp", "logreg", "knn", "lda", "qda", "gnb", "gp", "ada", "lsvc",
          "tabpfn_noimp"]
# 原生支持 NaN 的走 noimp；其余读已插补表再标准化
NOIMP = {"xgb_noimp", "lgb_noimp", "hgb_noimp", "tabpfn_noimp"}
UNITS_DF = pd.read_csv(UNITS, encoding="utf-8-sig", low_memory=False)
TRUTH = R.unit_truth(UNITS_DF)
IDENT = ["paper_doi", "sid", "unit_index_a", "unit_index_b"]


# ── 复用论文的训练库与搜索器（不重写搜索空间）────────────────────────────
def load_t1():
    spec = importlib.util.spec_from_file_location(
        "t1", WS / "06_models" / "scripts" / "train_models.py")
    t1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t1)
    mp, core = t1.load_lib()
    return t1, mp, core


def make_tabpfn():
    """零样本 TabPFN。本机是 2.1.2（参数式构造），权重由 `model_path="auto"` 解析到
    本地缓存 `%APPDATA%/tabpfn/*.ckpt`；不做任何超参检索，与论文口径一致。"""
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(model_path="auto", device="cpu", random_state=SEED)


# ── 矩阵读取 ───────────────────────────────────────────────────────────────
def read_matrix(d: Path, part: str, noimp: bool, mirror: bool = False):
    suf = "_noimp" if noimp else ""
    fn = (f"X_test_mirror_selected{suf}.csv" if mirror
          else f"X_{part}_selected{suf}.csv")
    df = pd.read_csv(d / fn, encoding="utf-8-sig", low_memory=False)
    feats = [c for c in df.columns if c != TARGET]
    return df[feats].to_numpy(float), df[TARGET].to_numpy(int), feats


def read_ident(split: str, setname: str) -> pd.DataFrame:
    """测试集的 ident 行，与 X_test 逐行对齐。"""
    f = SPLIT_ROOT / split / setname / "fold_1" / "test.csv"
    if not f.is_file():
        f = SPLIT_ROOT / split / setname / "test.csv"
    d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
    return d[IDENT].reset_index(drop=True)


# ── 排序：净得分 ──────────────────────────────────────────────────────
def rank_table(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (doi, sid), g in P.groupby(["paper_doi", "sid"], sort=False):
        ids = sorted(set(g.unit_index_a) | set(g.unit_index_b))
        t = {i: TRUTH[(doi, i)] for i in ids}
        m = R.batch_metrics(R.net_scores(g, "p", "p_mirror").to_dict(), t)
        m.update({"paper_doi": doi, "sid": sid})
        rows.append(m)
    return pd.DataFrame(rows)


def rank_summary(per: pd.DataFrame) -> dict:
    out = {}
    for scope, sub in (("", per), ("_n2", per[per.n == 2]), ("_n3", per[per.n >= 3])):
        if not len(sub):
            continue
        for c in ("top1", "down1", "kendall_b", "spearman_rho"):
            out[f"{c}{scope}"] = float(pd.to_numeric(sub[c], errors="coerce").mean())
        out[f"n_batch{scope}"] = int(len(sub))
        out[f"random_top1{scope}"] = float((1.0 / sub.n).mean())
    return out


def clf_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pred = (p > 0.5).astype(int)
    m = {"acc": float(accuracy_score(y, pred)),
         "prec": float(precision_score(y, pred, zero_division=0)),
         "rec": float(recall_score(y, pred, zero_division=0)),
         "f1w": float(f1_score(y, pred, average="weighted", zero_division=0)),
         "f1m": float(f1_score(y, pred, average="macro", zero_division=0)),
         "mcc": float(matthews_corrcoef(y, pred))}
    if len(np.unique(y)) > 1:
        m["auc"] = float(roc_auc_score(y, p))
    return m


# ── 单折调参 ───────────────────────────────────────────────────────────────
def tune_fold(t1, mp, model: str, X_tr, y_tr, X_va, y_va, trials: int,
              search: str = "bayes"):
    """在 fold_val 上检索；返回 (best_params, val_auc, fixed_params)。tabpfn 不检索。"""
    if model == "tabpfn_noimp":
        est = make_tabpfn()
        est.fit(X_tr, y_tr)
        p = predict(est, X_va)
        return {}, (float(roc_auc_score(y_va, p)) if len(np.unique(y_va)) > 1 else 0.5), {}
    X_all = np.vstack([X_tr, X_va])
    y_all = np.r_[y_tr, y_va]
    searcher, fixed, _ = t1.make_searcher(mp, model, X_all, len(y_va), search,
                                          trials, SEED)
    if search == "nosearch":
        # 库对 nosearch 返回 `_IdentitySearch`：它不跑 CV，best_score_ 为 None。
        # 直接用默认超参在 fold_train 上拟合、在 fold_val 上评分，与其余策略同口径
        # （若把它喂 X_all，val 会被并进训练，评分虚高）。
        est = searcher.estimator
        est.fit(X_tr, y_tr)
        p_va = predict(est, X_va)
        vsc = (float(roc_auc_score(y_va, p_va))
               if len(np.unique(y_va)) > 1 else 0.5)
        return {}, vsc, fixed
    searcher.fit(X_all, y_all)
    best = {k: (v.item() if hasattr(v, "item") else v)
            for k, v in dict(searcher.best_params_).items()}
    return best, float(searcher.best_score_), fixed


def hashable(v):
    if isinstance(v, (list, tuple)):
        return tuple(hashable(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, hashable(x)) for k, x in v.items()))
    return v


def pick_mode(results: list[tuple[dict, float]]) -> tuple[dict, str]:
    """5 折超参取众数；并列时取 fold_val 平均分最高者。"""
    key = lambda p: tuple(sorted((k, hashable(v)) for k, v in p.items()))
    c = Counter(key(p) for p, _ in results)
    top = c.most_common(1)[0][1]
    cand = [k for k, v in c.items() if v == top]
    if len(cand) == 1:
        chosen = cand[0]
        how = f"众数 {top}/{len(results)}"
    else:
        chosen = max(cand, key=lambda k: max(a for p, a in results if key(p) == k))
        how = f"并列 {len(cand)} 组，取 val 最高"
    return dict(next(p for p, _ in results if key(p) == chosen)), how


def fit_est(t1, mp, model: str, best: dict, fixed: dict,
            X: np.ndarray, y: np.ndarray):
    if model == "tabpfn_noimp":
        est = make_tabpfn()
    else:
        # best 里可能有嵌套键（如 gp 的 kernel__k1__k2__length_scale），
        # 不能当构造参数传，必须先建估计器再 set_params
        est = mp.create_estimator("classification", t1.base_model(model), **fixed)
        if best:
            est.set_params(**best)
    est.fit(X, y)
    return est


def predict(est, X):
    """单矩阵评分（折内选 val AUC 用）；见 `predict_pair` 的说明。"""
    if hasattr(est, "decision_function"):
        z = np.asarray(est.decision_function(X), dtype=float)
        z = z / (np.std(z) or 1.0)
        return 1.0 / (1.0 + np.exp(-z))
    return est.predict_proba(X)[:, 1]


def predict_pair(est, X, Xm):
    """原方向 + 逆方向一起预测，返回 (p, p_mirror)。

    ★ SVC(probability=True) 的 Platt 概率会在决策分数上饱和（论文口径已实测
    80–90% 对子并列），所以凡有 `decision_function` 的一律走它，再 sigmoid 压到
    (0,1)。两个方向必须用**同一个缩放因子**（合并后的标准差），否则 p 与 p_mirror
    的量纲不一致，净得分会被系统偏移污染。

    ★ 不缩放会出事：调参后的 SVC 决策分数可达 ±50，sigmoid 直接饱和到 0/1，
    净得分仍是 ±1 还能排序；饱和还会让原、逆两个方向的预测几乎相同，净得分只剩
    浮点残差，这类并列由 `rank_metrics_local.batch_metrics` 按 1e-12 容差处理。
    """
    if hasattr(est, "decision_function"):
        z1 = np.asarray(est.decision_function(X), dtype=float)
        z2 = np.asarray(est.decision_function(Xm), dtype=float)
        s = float(np.std(np.r_[z1, z2])) or 1.0
        return (1.0 / (1.0 + np.exp(-z1 / s)),
                1.0 / (1.0 + np.exp(-z2 / s)))
    return est.predict_proba(X)[:, 1], est.predict_proba(Xm)[:, 1]


# ── 一个「套 × 共识」= 20 组合 ─────────────────────────────────────────────
def run_config(t1, mp, split: str, setname: str, cond: str, trials: int,
               search: str = "bayes", out: Path | None = None,
               done: set | None = None) -> list[dict]:
    d = SEL_ROOT / cond / split / setname
    od = (out or OUT) / cond / split / setname
    sel = json.loads((d / "selected.json").read_text(encoding="utf-8"))
    feats = sel["selected"]
    ident = read_ident(split, setname)
    print(f"\n══ {cond}/{split}/{setname} ══ {len(feats)} 特征 / "
          f"outer {sel['n_outer_train']} / test {len(ident)}")

    rows = []
    for model in MODELS:
        # TabPFN 零样本、不检索：只在 bayes 这一档跑一次，其余策略跳过（与论文口径一致）
        if model == "tabpfn_noimp" and search != "bayes":
            continue
        if done and (cond, split, setname, search, model) in done:
            continue
        noimp = model in NOIMP
        per_fold, t0 = [], time.time()
        for k in range(1, 6):
            fd = d / f"fold_{k}"
            X_tr, y_tr, _ = read_matrix(fd, "train", noimp)
            X_va, y_va, _ = read_matrix(fd, "val", noimp)
            if not noimp:                       # 标准化只在 fold_train 上 fit
                sc = StandardScaler().fit(X_tr)
                X_tr, X_va = sc.transform(X_tr), sc.transform(X_va)
            best, vsc, fixed = tune_fold(t1, mp, model, X_tr, y_tr, X_va, y_va,
                                         trials, search)
            per_fold.append({"fold": k, "best_params": best, "val_auc": vsc,
                             "fixed": fixed})

        best, how = pick_mode([(f["best_params"], f["val_auc"]) for f in per_fold])
        fixed = per_fold[0].pop("fixed")
        for f in per_fold[1:]:
            f.pop("fixed", None)

        # outer_train = fold_1 的 train ∪ val
        X1, y1, _ = read_matrix(d / "fold_1", "train", noimp)
        X2, y2, _ = read_matrix(d / "fold_1", "val", noimp)
        Xo = np.vstack([X1, X2])
        yo = np.r_[y1, y2]
        Xte, yte, _ = read_matrix(d / "fold_1", "test", noimp)
        Xmi, ymi, _ = read_matrix(d / "fold_1", "test", noimp, mirror=True)
        assert (ymi == 1 - yte).all(), "逆位矩阵的 y 未取反"
        if not noimp:
            sc = StandardScaler().fit(Xo)       # 最终模型：在 outer_train 上 fit
            Xo, Xte, Xmi = sc.transform(Xo), sc.transform(Xte), sc.transform(Xmi)

        est = fit_est(t1, mp, model, best, fixed, Xo, yo)
        p_te, p_mi = predict_pair(est, Xte, Xmi)

        P = ident.copy()
        P["p"], P["p_mirror"] = p_te, p_mi
        rk = rank_summary(rank_table(P))
        cm = clf_metrics(yte, p_te)
        row = {"cond": cond, "split": split, "set": setname, "model": model,
               "search": search, "trials": trials,
               "n_feat": len(feats), "param_rule": how,
               "best_params": json.dumps(best, ensure_ascii=False, default=str),
               "n_outer_train": int(len(yo)), "n_test": int(len(yte)),
               "sec": round(time.time() - t0, 1), **cm, **rk}
        rows.append(row)
        body = json.dumps(
            {"cond": cond, "split": split, "set": setname, "model": model,
             "search": search, "trials": trials,
             "features": feats, "best_params": best, "param_rule": how,
             "per_fold": per_fold, "clf": cm, "rank": rk},
            ensure_ascii=False, indent=2, default=str)
        # 规范位置：按策略分目录落盘，多策略并存时互不覆盖
        od.mkdir(parents=True, exist_ok=True)
        (od / f"final_{model}.json").write_text(body, encoding="utf-8")
        # 主网格（bayes）额外镜像到特征目录：`fit_shap_models.py` 从这里重建模型
        if (out or OUT) == OUT:
            (d / f"final_{model}.json").write_text(body, encoding="utf-8")
        print(f"  {model:12s} auc {cm.get('auc', float('nan')):.3f} acc {cm['acc']:.3f} "
              f"mcc {cm['mcc']:+.3f} | top1 {rk['top1']:.3f} τb {rk['kendall_b']:+.3f} "
              f"| n3 τb {rk.get('kendall_b_n3', float('nan')):+.3f} | {row['sec']}s")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="四模型 × 五折调参 × 多共识 × 三套泛化")
    ap.add_argument("--conds", default="c08,c12,c16,c20")
    ap.add_argument("--splits", default="pair_key_strict,batch_cv,source_cv")
    ap.add_argument("--only", default=None, help="只跑某一套，如 set_1")
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--search", default="bayes",
                    help="五种检索策略：nosearch / random / grid / bayes / optuna")
    ap.add_argument("--out", default="06_models")
    ap.add_argument("--resume", action="store_true",
                    help="读入 out/summary.csv 已有结果，跳过已跑过的 (套×策略×模型)")
    a = ap.parse_args()

    out = WS / a.out
    out.mkdir(parents=True, exist_ok=True)
    t1, mp, _ = load_t1()

    rows = []
    if a.resume and (out / "summary.csv").is_file():
        rows = pd.read_csv(out / "summary.csv", encoding="utf-8-sig").to_dict("records")
        print(f"[resume] 已有 {len(rows)} 行")
    done = {(r["cond"], r["split"], r["set"], r["search"], r["model"]) for r in rows}
    for cond in [x for x in a.conds.split(",") if x]:
        for split in [x for x in a.splits.split(",") if x]:
            for s in sorted(p.name for p in (SPLIT_ROOT / split).iterdir()
                            if p.is_dir() and p.name.startswith("set_")):
                if a.only and s != a.only:
                    continue
                for search in [x for x in a.search.split(",") if x]:
                    rows.extend(run_config(t1, mp, split, s, cond, a.trials,
                                           search, out, done))
                pd.DataFrame(rows).to_csv(out / "summary.csv", index=False,
                                          encoding="utf-8-sig")   # 边跑边落

    d = pd.DataFrame(rows)
    d.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    print(f"\n[out] {out/'summary.csv'}  {len(d)} 行")
    return 0


if __name__ == "__main__":
    sys.exit(main())
