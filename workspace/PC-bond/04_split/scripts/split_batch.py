"""Step 04b —— 「未见测量批次」泛化实验的划分：5 套，每套「固定测试集 + 训练部分五折」。

结构（每套内部）
----------------
    ① 先把 20% 的测量批次整批留出，作为**固定测试集**（训练部分 : 测试 ≈ 4 : 1）；
    ② 剩下的 80% 批次切成 5 个互不重叠的块，每块当一次验证集，另 4 块作训练集
       （train : val ≈ 4 : 1，全体即 64 : 16 : 20）；
    ③ 5 折共用同一个测试集，折与折之间只变训练/验证。

    与 `split_pair_key.py` 的 pair_key_strict 同构（那边 264/66 再切 211/53），换的只有
    分组键：那边按蛋白，这里按测量批次。

为什么出 5 套
-------------
    划分本身是一次选择，换一批测量批次结论会不会变，得用多套来回答。5 套的
    测试集组成各不相同（相互之间的 Jaccard 低于 0.7），每套内部仍是完整的
    「留出测试 + 五折」。报告时看 5 套之间指标的离散，比只看一套稳。

产物
----
    04_split/batch_cv/
        set_{1..5}/fold_{1..5}/train.csv  val.csv  test.csv  split_summary.json
        manifest.json        5 套的测试批次清单与逐折统计

用法
----
    python 04_split/scripts/split_batch.py
"""
from __future__ import annotations
# --- 共享模块在 scripts/lib/，本文件已在子目录中，先把 lib 加入搜索路径
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "lib"))

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _split_utils import score, solve_bins  # noqa: E402

WS = HERE.parents[1]
SRC = WS / "03_expanded" / "pairs_features.csv"
OUT = WS / "04_split" / "batch_cv"

BATCH_KEY = "sid"
TEST_SHARE = 0.2
N_FOLDS = 5
N_SETS = 5
# 各套测试集目标行数的微小偏移，避免 5 套收敛到同一个解
JITTER = [0.0, -3.0, 3.0, -1.5, 1.5]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(len(a | b), 1)


def main() -> int:
    ap = argparse.ArgumentParser(description="测量批次：5 套（固定测试集 + 五折）")
    ap.add_argument("--sets", type=int, default=N_SETS)
    a = ap.parse_args()

    T = pd.read_csv(SRC, encoding="utf-8-sig", low_memory=False)
    total = float(len(T))
    y0 = float(T.y.mean())
    sizes = T.groupby(BATCH_KEY).size()
    ymean = T.groupby(BATCH_KEY).y.mean()
    print(f"[04b] {len(T)} 行  测量批次 {len(sizes)}  蛋白 "
          f"{len(set(T.protein_a) | set(T.protein_b))}  ȳ {y0:.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"batch_key": BATCH_KEY, "n_folds": N_FOLDS,
                "design": "每套：固定测试集(20%) + 训练部分五折(内部 4:1)",
                "n_rows": int(len(T)), "n_batches": int(len(sizes)),
                "y_mean_all": round(y0, 4), "sets": []}

    chosen: list[set] = []
    for s in range(1, a.sets + 1):
        target_test = total * TEST_SHARE + JITTER[(s - 1) % len(JITTER)]
        targets = [target_test] + [(total - target_test) / N_FOLDS] * N_FOLDS

        assign, sc = None, float("inf")
        for attempt in range(8):
            cand, cand_sc = solve_bins(sizes, ymean, targets, y0,
                                       seed=1412 + 37 * s + 911 * attempt)
            if cand is None:
                continue
            te_c = {k for k, v in cand.items() if v == 0}
            if any(jaccard(te_c, prev) > 0.7 for prev in chosen):
                continue          # 与已有套的测试集太像，换起点重来
            assign, sc = cand, cand_sc
            break
        if assign is None:
            print(f"  set {s}: 未找到与前面各套差异足够的解，跳过")
            continue

        te_b = [k for k, v in assign.items() if v == 0]
        chosen.append(set(te_b))
        blocks = [[k for k, v in assign.items() if v == j] for j in range(1, N_FOLDS + 1)]
        is_te = T[BATCH_KEY].isin(te_b).to_numpy()
        te = T[is_te].copy()

        set_dir = OUT / f"set_{s}"
        set_dir.mkdir(parents=True, exist_ok=True)
        set_meta = {"set": s, "target_test_rows": round(target_test, 1),
                    "objective": round(sc, 4), "test_batches": sorted(te_b),
                    "n_test": int(len(te)), "y_mean_test": round(float(te.y.mean()), 4),
                    "folds": []}

        for j, va_b in enumerate(blocks):
            tr_b = [k for blk in blocks if blk is not va_b for k in blk]
            is_va = T[BATCH_KEY].isin(va_b).to_numpy()
            is_tr = T[BATCH_KEY].isin(tr_b).to_numpy()
            tr, va = T[is_tr].copy(), T[is_va].copy()

            btr, bva, bte = set(tr_b), set(va_b), set(te_b)
            assert not (btr & bva) and not (btr & bte) and not (bva & bte), "批次跨份"
            assert len(tr) + len(va) + len(te) == len(T), "行数不守恒"
            assert btr | bva == set(sizes.index) - bte, "训练部分没有被五折切尽"

            pair = T.protein_a.astype(str) + "|" + T.protein_b.astype(str)
            stats = {
                "set": s, "fold": j + 1,
                "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                "share_train": round(len(tr) / total, 4),
                "share_val": round(len(va) / total, 4),
                "share_test": round(len(te) / total, 4),
                "train_test_ratio": round(len(tr) / len(te), 3),
                "train_portion_vs_test_ratio": round((len(tr) + len(va)) / len(te), 3),
                "train_val_ratio": round(len(tr) / len(va), 3),
                "n_batches_train": len(btr), "n_batches_val": len(bva),
                "n_batches_test": len(bte),
                "y_mean_train": round(float(tr.y.mean()), 4),
                "y_mean_val": round(float(va.y.mean()), 4),
                "y_mean_test": round(float(te.y.mean()), 4),
                "n_proteins_in_test": len(set(te.protein_a) | set(te.protein_b)),
                "duplicate_pair_rate": round(
                    float(pair[is_te].isin(set(pair[is_tr])).mean()), 4),
                "val_batches": sorted(va_b),
            }
            d = set_dir / f"fold_{j + 1}"
            d.mkdir(parents=True, exist_ok=True)
            tr.to_csv(d / "train.csv", index=False, encoding="utf-8-sig")
            va.to_csv(d / "val.csv", index=False, encoding="utf-8-sig")
            te.to_csv(d / "test.csv", index=False, encoding="utf-8-sig")
            (d / "split_summary.json").write_text(
                json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
            set_meta["folds"].append(stats)

        (set_dir / "set_summary.json").write_text(
            json.dumps(set_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["sets"].append(set_meta)
        print(f"  set {s}  test {len(te):3d} 行 / {len(te_b):2d} 批次  "
              f"ȳ {te.y.mean():.2f}  val {set_meta['folds'][0]['n_val']}±"
              f"{max(f['n_val'] for f in set_meta['folds']) - min(f['n_val'] for f in set_meta['folds'])}  "
              f"目标函数 {sc:.4f}")

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[04b] 完成  {OUT}  共 {len(manifest['sets'])} 套")
    tests = [set(m["test_batches"]) for m in manifest["sets"]]
    for i, s_meta in enumerate(manifest["sets"]):
        ov = [jaccard(tests[i], tests[j]) for j in range(len(tests)) if j != i]
        print(f"      set {s_meta['set']}: test {s_meta['n_test']} 行 / "
              f"{len(tests[i])} 批次，与其它套的 Jaccard 最高 "
              f"{max(ov) if ov else 0:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
