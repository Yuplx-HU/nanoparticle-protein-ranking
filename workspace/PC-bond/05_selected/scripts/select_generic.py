"""在两套泛化划（batch_cv / source_cv）上做整套训练集的共识特征筛选。

与 `02_select_global.py` 同口径，差别只有三处：

    1. 数据源是 `04_split/<split>/set_i/fold_k/` 的三份表；外层训练集由任一折的
       train + val 拼出（各折并集相同），不另行重切折。
    2. 四个筛选器在本机实现（lasso / svm_rfe / rf / xgboost），不再经 8761 网关。
    3. 特征数收紧：投票窗口仍取前 20（与论文口径一致），但票数门槛从 2 提到 3，
       平均名次门槛从 25 收到 15，并加一道硬上限 12（默认）作为兜底。外层训练集
       只有约 278 行，四套共识在旧门槛下会命中 30 个左右，等于没有筛选。

筛选只用外层训练集，测试集不参与。四筛选器在 outer_train 上各排一次名，共识规则为
「进入前 k 名的票数 >= 票数门槛 或平均名次 <= 阈值」，超上限时按 (票数降序, 平均名次升序) 截断。

产物
----
    05_selected/<split>/set_i/
        selected.json            入选特征、四法名次、共识依据
        consensus_ranking.csv    全特征的四法名次与票数
        fold_k/X_train|val|test_selected.csv
        fold_k/X_train|val|test_selected_noimp.csv

用法
----
    python 05_selected/scripts/select_generic.py --split batch_cv
    python 05_selected/scripts/select_generic.py --split source_cv --top-k 10 --max-features 10
"""
from __future__ import annotations
# --- 共享模块在 scripts/lib/，本文件已在子目录中，先把 lib 加入搜索路径
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "lib"))

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from fold_transform import FoldTransform

warnings.filterwarnings("ignore")

WS = Path(__file__).resolve().parents[2]
SPLIT_ROOT = WS / "04_split"
SPEC_PATH = WS / "02_screen" / "construct_spec.json"
OUT = WS / "05_selected"

TARGET = "y"
IDENTITY = ["paper_doi", "sid", "group", "unit_index_a", "unit_index_b",
            "protein_a", "protein_b"]
MAX_MISSING = 0.60
RANDOM_STATE = 1412


# ── 四个筛选器（本机实现，排名 1 = 最重要）──────────────────────────────
def rank_lasso(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """按入模点排名：C 由小到大（正则由强到弱），第一次系数非零的位置即名次。

    与 `02_select_global.lasso_ranking` 同一口径，只是这里直接扫 C 而不读系数路径表。
    """
    Cs = np.logspace(-3, 1, 20)
    p = X.shape[1]
    first = np.full(p, len(Cs))
    for i, C in enumerate(Cs):
        m = LogisticRegression(penalty="l1", solver="liblinear", C=C,
                               max_iter=3000, random_state=RANDOM_STATE)
        m.fit(X, y)
        nz = np.abs(m.coef_).ravel() > 1e-12
        first[(first == len(Cs)) & nz] = i
    order = np.argsort(first, kind="stable")
    rank = np.empty(p)
    rank[order] = np.arange(1, p + 1)
    return rank


def rank_svm_rfe(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = RFECV(LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_STATE),
              step=0.1, cv=5, scoring="roc_auc", min_features_to_select=1, n_jobs=1)
    m.fit(X, y)
    return m.ranking_.astype(float)


def rank_rf(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1)
    m.fit(X, y)
    return _rank_by_importance(m.feature_importances_)


def rank_xgb(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                      subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                      eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=4)
    m.fit(X, y)
    return _rank_by_importance(m.feature_importances_)


def _rank_by_importance(imp: np.ndarray) -> np.ndarray:
    order = np.argsort(-imp, kind="stable")
    rank = np.empty(len(imp))
    rank[order] = np.arange(1, len(imp) + 1)
    return rank


RANKERS = {"lasso": rank_lasso, "svm_rfe": rank_svm_rfe,
           "rf": rank_rf, "xgboost": rank_xgb}


def consensus(ranks: dict[str, np.ndarray], feats: list[str],
              top_k: int, votes: int, mean_max: float, max_features: int) -> pd.DataFrame:
    R = pd.DataFrame({m: r for m, r in ranks.items()}, index=feats)
    votes_n = R.le(top_k).sum(axis=1)
    mean_rank = R.mean(axis=1)
    out = pd.DataFrame({"topk_votes": votes_n, "mean_rank": mean_rank.round(3)}, index=feats)
    for m in R.columns:
        out[f"rank_{m}"] = R[m].astype(int)
    out["selected"] = (out.topk_votes >= votes) | (out.mean_rank <= mean_max)
    out.attrs["n_hit"] = int(out.selected.sum())      # 截断前的命中数
    out = out.sort_values(["selected", "topk_votes", "mean_rank"],
                          ascending=[False, False, True])
    # 硬上限：入选数超过 max_features 时按 (票数降序, 平均名次升序) 截断
    hit = out.index[out.selected]
    if len(hit) > max_features:
        drop = hit[max_features:]
        out.loc[drop, "selected"] = False
    return out


def outer_train(set_dir: Path) -> pd.DataFrame:
    """任一折的 train ∪ val 即外层训练集；各折并集应相同，取 fold_1 并校验。"""
    d1 = set_dir / "fold_1"
    tr = pd.read_csv(d1 / "train.csv", encoding="utf-8-sig", low_memory=False)
    va = pd.read_csv(d1 / "val.csv", encoding="utf-8-sig", low_memory=False)
    both = pd.concat([tr, va], ignore_index=True)
    return both.drop_duplicates(subset=IDENTITY).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="泛化划分上的共识特征筛选")
    ap.add_argument("--split", required=True, choices=["batch_cv", "source_cv"])
    ap.add_argument("--only", default=None, help="只跑一套")
    ap.add_argument("--top-k", type=int, default=20, help="投票窗口（与论文口径一致）")
    ap.add_argument("--votes", type=int, default=3, help="至少进入前 k 名的筛选器数")
    ap.add_argument("--mean-rank-max", type=float, default=15.0)
    ap.add_argument("--max-features", type=int, default=12, help="硬上限")
    a = ap.parse_args()

    root = SPLIT_ROOT / a.split
    assert root.is_dir(), f"{root} 不存在"
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    out_root = OUT / a.split
    out_root.mkdir(parents=True, exist_ok=True)

    sets = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("set_"))
    if a.only:
        sets = [d for d in sets if d.name == a.only]
    manifest = {"split": a.split,
                "rule": f"top{a.top_k}_votes >= {a.votes} OR mean_rank <= {a.mean_rank_max}"
                        f"，上限 {a.max_features} 个",
                "sets": {}}

    for s in sets:
        tr = outer_train(s)
        te = pd.read_csv(s / "fold_1" / "test.csv", encoding="utf-8-sig", low_memory=False)
        sout = out_root / s.name
        sout.mkdir(parents=True, exist_ok=True)
        print(f"\n══ {a.split}/{s.name} ══ outer-train {len(tr)} / test {len(te)}")

        # 1) 缺失门槛与常量列（只在 outer_train 上判断）
        cand = [c for c in tr.columns if c not in IDENTITY and c != TARGET]
        miss = tr[cand].isna().mean()
        dropped = miss[miss > MAX_MISSING]
        const = [c for c in cand if tr[c].dropna().nunique() <= 1]
        kept = [c for c in cand if c not in set(dropped.index) | set(const)]
        print(f"  候选 {len(cand)} → 缺失丢 {len(dropped)}、常量丢 {len(const)} → {len(kept)}")

        # 2) 插补 + 构造（在 outer_train 上 fit 一次）
        ft = FoldTransform()
        tr_imp = ft.fit_transform_train(tr[IDENTITY + kept + [TARGET]], spec)
        # 只保留数值特征：one_hot 未覆盖的字符串列（器械名、计算模型等）无法进模型，
        # 现有流程里它们也不参与排名（lasso 的 total_features 146 = 152 − 6 个字符串列）。
        feats = [c for c in tr_imp.columns
                 if c not in IDENTITY and c != TARGET
                 and pd.api.types.is_numeric_dtype(tr_imp[c])]
        dropped_str = [c for c in tr_imp.columns
                       if c not in IDENTITY and c != TARGET
                       and not pd.api.types.is_numeric_dtype(tr_imp[c])]
        if dropped_str:
            print(f"  非数值列 {len(dropped_str)} 个不参与筛选：{', '.join(dropped_str)}")
        X = tr_imp[feats].to_numpy(float)
        y = tr_imp[TARGET].to_numpy(int)
        Xs = StandardScaler().fit_transform(X)
        print(f"  构造后 {len(feats)} 个特征，样本 {len(y)}")

        # 3) 四筛选器排名
        ranks = {}
        for name, fn in RANKERS.items():
            ranks[name] = fn(Xs, y)
            print(f"    [{name}] ok")
        C = consensus(ranks, feats, a.top_k, a.votes, a.mean_rank_max, a.max_features)
        n_hit = C.attrs["n_hit"]
        sel = sorted(C.index[C.selected])
        cap = f"（规则命中 {n_hit}，按上限截到 {len(sel)}）" if n_hit > len(sel) else ""
        print(f"  共识选出 {len(sel)} 个{cap}：{', '.join(sel)}")

        (sout / "selected.json").write_text(json.dumps({
            "split": a.split, "set": s.name,
            "n_outer_train": int(len(tr)), "n_candidates": len(cand),
            "dropped_missing": dropped.index.tolist(), "dropped_constant": const,
            "n_features_constructed": len(feats),
            "n_hit_before_cap": int(n_hit),
            "n_selected": len(sel), "selected": sel,
            "rule": manifest["rule"],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        C.to_csv(sout / "consensus_ranking.csv", encoding="utf-8-sig")

        # 4) 套到每一折：变换已冻结，只切行
        ft_noimp = FoldTransform()
        ft_noimp.no_impute = True
        ft_noimp.fit(tr[IDENTITY + kept + [TARGET]], spec)

        for k in range(1, 6):
            d = s / f"fold_{k}"
            fd = sout / f"fold_{k}"
            fd.mkdir(parents=True, exist_ok=True)
            for n in ("train", "val", "test"):
                raw = pd.read_csv(d / f"{n}.csv", encoding="utf-8-sig", low_memory=False)
                cols = IDENTITY + kept + [TARGET]
                ft.transform(raw[cols])[sel + [TARGET]].to_csv(
                    fd / f"X_{n}_selected.csv", index=False, encoding="utf-8-sig")
                ft_noimp.transform(raw[cols])[sel + [TARGET]].to_csv(
                    fd / f"X_{n}_selected_noimp.csv", index=False, encoding="utf-8-sig")

        manifest["sets"][s.name] = {"n_outer_train": int(len(tr)),
                                    "n_features": len(feats),
                                    "n_hit_before_cap": int(n_hit),
                                    "n_selected": len(sel), "selected": sel}

    (out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {out_root}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
