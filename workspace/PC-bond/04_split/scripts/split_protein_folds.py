"""把蛋白泛化的单一划分补成与批次/来源泛化同构的五折目录。

`04_split/pair_key_strict/set_3/` 只有 `train.csv` / `test.csv`（264 / 66），没有
`fold_k/` 子目录，因为蛋白泛化当年只做了一次划分、五折是在筛选阶段临时切的。
为了让三套泛化走**同一份训练代码**，这里把五折显式落成文件：

    fold_k/train.csv   fold_train（211 或 212 行）
    fold_k/val.csv     fold_val
    fold_k/test.csv    与 set_3/test.csv 逐行相同

折的定义与论文口径逐折一致：`StratifiedKFold(5, shuffle=True, random_state=1412)`
作用在 outer_train 的 `y` 上。这一点不是推测 —— 已用落盘的
`05_selected/pair_key_strict-global-random/set_3/fold_k/X_val_selected.csv`
逐折比对过 `y` 序列，5 折全部相同。

本脚本是**增量**：只写 fold_k 目录，不改动既有 train.csv / test.csv。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

WS = Path(__file__).resolve().parents[2]
SRC = WS / "04_split" / "pair_key_strict" / "set_3"
SEED = 1412
N_FOLDS = 5
TARGET = "y"


def main() -> int:
    tr = pd.read_csv(SRC / "train.csv", encoding="utf-8-sig", low_memory=False)
    te = pd.read_csv(SRC / "test.csv", encoding="utf-8-sig", low_memory=False)
    y = tr[TARGET].to_numpy(int)
    print(f"outer_train {len(tr)}  outer_test {len(te)}  y均值 {y.mean():.3f}")

    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    meta = {"strategy": f"StratifiedKFold({N_FOLDS}, shuffle=True, random_state={SEED})",
            "source": "04_split/pair_key_strict/set_3/train.csv", "folds": []}
    for k, (ti, vi) in enumerate(skf.split(np.zeros(len(y)), y), 1):
        d = SRC / f"fold_{k}"
        d.mkdir(parents=True, exist_ok=True)
        tr.iloc[ti].to_csv(d / "train.csv", index=False, encoding="utf-8-sig")
        tr.iloc[vi].to_csv(d / "val.csv", index=False, encoding="utf-8-sig")
        te.to_csv(d / "test.csv", index=False, encoding="utf-8-sig")
        meta["folds"].append({"fold": k, "n_train": int(len(ti)), "n_val": int(len(vi)),
                              "y_mean_val": float(y[vi].mean())})
        print(f"  fold_{k}: train {len(ti)} / val {len(vi)} / test {len(te)}")

    (SRC / "folds.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"[out] {SRC}/fold_1..5 + folds.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
