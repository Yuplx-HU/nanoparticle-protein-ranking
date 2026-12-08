"""补 summary.csv 缺失的 specificity（TNR）。

问题：`train_grid.py` 早期版本只落了 acc/prec/rec/f1w/f1m/mcc/auc，漏了
specificity，而论文的分类指标表（`paper/_data/12_table_clf.csv`）是 8 个指标：
acc / prec / rec / spec / f1w / f1m / auc / mcc。

不重训也能精确补回来：由混淆矩阵恒等式
    TP = rec · n_pos
    FP = TP · (1 − prec) / prec
    TN = n_neg − FP
    spec = TN / n_neg
在论文表 20 行上逐行反算，与表内 spec 的差为 0.0，故该式可安全用于 summary。

边界：prec = 0 表示没有任何正例预测，此时 FP = 0、TN = n_neg、spec = 1。
这不是"完美"，而是"从不报警"——必须与 rec = 0 一起读，参见 SVM 在蛋白泛化上的单类退化。

用法：python 06_models/scripts/add_specificity.py [--out 06_models/summary.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
SPLIT_DIR = WS / "04_split"


def class_counts() -> dict[tuple[str, str], tuple[int, int]]:
    """(split, set) → (n_pos, n_neg)，取自各套独立测试集。

    两套划分的落盘层级不同：batch_cv / source_cv 把 test.csv 放在 `set_i/fold_1/` 下
    （各折共用同一测试集），pair_key_strict 直接在 `set_i/` 下。两种都收。
    """
    out = {}
    for p in sorted(SPLIT_DIR.glob("*/set_*/**/test.csv")):
        rel = p.relative_to(SPLIT_DIR).parts      # (split, set, [fold,] test.csv)
        split, setname = rel[0], rel[1]
        if (split, setname) in out:
            continue
        y = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)["y"].to_numpy(int)
        out[(split, setname)] = (int(y.sum()), int((1 - y).sum()))
    return out


def add_spec(d: pd.DataFrame) -> pd.DataFrame:
    cc = class_counts()
    spec, tnr_note = [], []
    for _, r in d.iterrows():
        npos, nneg = cc[(r["split"], r["set"])]
        prec, rec = float(r["prec"]), float(r["rec"])
        tp = rec * npos
        fp = tp * (1.0 - prec) / prec if prec > 0 else 0.0
        fp = min(max(fp, 0.0), nneg)
        spec.append((nneg - fp) / nneg)
        tnr_note.append(fp == 0.0 and tp == 0.0)
    d = d.copy()
    d["spec"] = np.round(spec, 6)
    d["no_positive_call"] = tnr_note
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WS / "06_models" / "summary.csv"))
    a = ap.parse_args()
    p = Path(a.out)
    d = pd.read_csv(p, encoding="utf-8-sig")
    if "spec" in d.columns:
        print("[skip] 已有 spec 列")
    else:
        d = add_spec(d)
    d.to_csv(p, index=False, encoding="utf-8-sig")
    n0 = int(d.no_positive_call.sum())
    print(f"[out] {p}  行={len(d)}  spec∈[{d.spec.min():.3f}, {d.spec.max():.3f}]")
    print(f"      其中 {n0} 行无任何正例预测（rec=0 且 spec=1，需与单类退化一起解读）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
