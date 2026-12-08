"""为 `05_selected` 各共识档补出 `consensus_ranking.csv`（票数与四法名次）。

`select_conditions.py` 只落 `selected.json` 与各折矩阵，没有落全候选的共识明细，
而论文图 2 的散点图、名次跨度图与票数分布都要用这份明细。本脚本按与 04 **完全
相同**的流程重算一次四筛选器排名，把明细写到各档目录，并逐档断言重算出的入选
集合与 `selected.json` 里的清单逐项相同 —— 一旦不同就说明上游产物与本脚本口径
不一致，直接失败，避免图上画的和训练用的不是同一份特征。

不改动任何既有产物：只新增 `consensus_ranking.csv`。

用法
----
    python 05_selected/scripts/export_consensus.py
    python 05_selected/scripts/export_consensus.py --split pair_key_strict --only set_3
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "lib"))
sys.path.insert(0, str(WS / "05_selected" / "scripts"))

_spec = importlib.util.spec_from_file_location(
    "selgen", WS / "05_selected" / "scripts" / "select_generic.py")
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)

_spec4 = importlib.util.spec_from_file_location(
    "selmulti", WS / "05_selected" / "scripts" / "select_conditions.py")
m4 = importlib.util.module_from_spec(_spec4)
_spec4.loader.exec_module(m4)

SPEC = json.loads((WS / "02_screen" / "construct_spec.json").read_text(encoding="utf-8"))
OUT = WS / "05_selected"
CONDS = m4.CONDS


def export(split: str, s: Path) -> None:
    tr = m4.outer_of(split, s)
    cand = [c for c in tr.columns if c not in g.IDENTITY and c != g.TARGET]
    miss = tr[cand].isna().mean()
    dropped = miss[miss > g.MAX_MISSING]
    const = [c for c in cand if tr[c].dropna().nunique() <= 1]
    kept = [c for c in cand if c not in set(dropped.index) | set(const)]
    cols = g.IDENTITY + kept + [g.TARGET]

    ft = g.FoldTransform()
    tr_imp = ft.fit_transform_train(tr[cols], SPEC)
    feats = [c for c in tr_imp.columns
             if c not in g.IDENTITY and c != g.TARGET
             and pd.api.types.is_numeric_dtype(tr_imp[c])]
    X = tr_imp[feats].to_numpy(float)
    y = tr_imp[g.TARGET].to_numpy(int)
    Xs = StandardScaler().fit_transform(X)
    ranks = {name: fn(Xs, y) for name, fn in g.RANKERS.items()}
    print(f"══ {split}/{s.name}: outer_train {len(tr)} | 候选 {len(cand)} "
          f"| 保留 {len(kept)} | 构造后数值特征 {len(feats)}")

    bad = []
    for cname, prm in CONDS.items():
        C = g.consensus(ranks, feats, *prm)
        sel = sorted(C.index[C.selected])
        j = json.loads((OUT / cname / split / s.name / "selected.json")
                       .read_text(encoding="utf-8"))
        same = sel == sorted(j["selected"])
        C.rename(columns={"topk_votes": "topk_votes"}).to_csv(
            OUT / cname / split / s.name / "consensus_ranking.csv",
            encoding="utf-8-sig")
        print(f"  [{cname}] 规则{prm} 命中 {C.attrs['n_hit']} → 入选 {len(sel)} "
              f"| 与 selected.json {'一致' if same else '不一致 ✗'}")
        if not same:
            bad.append((cname, sorted(set(sel) ^ set(j["selected"]))))
    if bad:
        raise SystemExit(f"口径不一致：{bad}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pair_key_strict")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    root = WS / "04_split" / a.split
    for s in sorted(d for d in root.iterdir()
                    if d.is_dir() and d.name.startswith("set_")):
        if a.only and s.name != a.only:
            continue
        export(a.split, s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
