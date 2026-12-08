"""Step 04c —— 「未见测量来源」泛化实验的划分：5 套，每套「固定测试集 + 训练部分五折」。

两级单位
--------
    测量批次（sid）   一条独立测定，批间变的是纳米颗粒与环境特征 → 批次泛化
    测量来源（paper） 一组由同一测量体系产出的数据（实验室、仪器、流程、样品来源
                      一致），来源之间变的是整套测量条件 → 来源泛化

术语上不用「论文」：文献只是数据的出处，检验的是「换一套测量体系还准不准」。

结构（每套内部）
----------------
    ① 整份来源留出约 20% 作**固定测试集**（训练部分 : 测试 ≈ 4 : 1）；
    ② 剩下的 80% 切成 5 折，每折 4 份训练、1 份验证（train : val ≈ 4 : 1）；
    ③ 训练、验证、测试三份的测量批次互不重叠；测试来源不出现在训练侧。

关于内层五折的分组键
--------------------
    内层按**批次**切，不按来源切。来源只有 13 份、其中两份各占 105 与 94 行，
    内层若也按来源切，会出现一折验证集只有 3~7 行、另一折 105 行，超参搜索没有
    意义。内层只用来选特征与定超参，被检验的是外层测试集，它按来源留出。

为什么出 5 套
-------------
    来源只有 13 份，能被整份留出且行数接近 20% 的组合有好几种，每一种都对应一个
    不同的「换到哪些测量体系」的问题。5 套的测试来源两两不同，用来回答结论对
    这种选择有多敏感。

产物
----
    04_split/source_cv/
        set_{1..5}/fold_{1..5}/train.csv  val.csv  test.csv  split_summary.json
        manifest.json

用法
----
    python 04_split/scripts/split_source.py
"""
from __future__ import annotations
# --- 共享模块在 scripts/lib/，本文件已在子目录中，先把 lib 加入搜索路径
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "lib"))

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _split_utils import solve_bins  # noqa: E402

WS = HERE.parents[1]
SRC = WS / "03_expanded" / "pairs_features.csv"
OUT = WS / "04_split" / "source_cv"

BATCH_KEY = "sid"
SOURCE_KEY = "paper_doi"
TEST_SHARE = 0.2
N_FOLDS = 5
N_SETS = 5


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(len(a | b), 1)


def row_diff(a: list[str], b: list[str], src_sizes: pd.Series) -> float:
    """两份测试来源组合在**行数**上的差异（对称差的行数）。

    只看来源个数或 Jaccard 会被 1 行的小来源骗过去：把同一份 36 行 + 同一份
    32 行再各配一个不同的 1 行来源，Jaccard 只有 0.5，可测试集实际上没变。
    所以按行数衡量差异，要求两套之间至少换掉 20 行。
    """
    sym = (set(a) - set(b)) | (set(b) - set(a))
    return float(sum(src_sizes[s] for s in sym))


def candidate_tests(src_sizes: pd.Series, target: float) -> list[list[str]]:
    """列出所有「整份留出、行数接近 20%」的来源组合，按接近程度排序。"""
    names = list(src_sizes.index)
    total = float(src_sizes.sum())
    cands = []
    for r in range(1, min(4, len(names)) + 1):
        for combo in combinations(names, r):
            n = sum(src_sizes[s] for s in combo)
            if 0.14 * total <= n <= 0.26 * total:
                cands.append((abs(n - target), len(combo), list(combo)))
    cands.sort()
    return [c[2] for c in cands]


def main() -> int:
    ap = argparse.ArgumentParser(description="测量来源：5 套（固定测试集 + 五折）")
    ap.add_argument("--sets", type=int, default=N_SETS)
    a = ap.parse_args()

    T = pd.read_csv(SRC, encoding="utf-8-sig", low_memory=False)
    total = float(len(T))
    y0 = float(T.y.mean())
    src_sizes = T.groupby(SOURCE_KEY).size()
    bat_sizes = T.groupby(BATCH_KEY).size()
    bat_ymean = T.groupby(BATCH_KEY).y.mean()
    bat_src = T.groupby(BATCH_KEY)[SOURCE_KEY].first()
    print(f"[04c] {len(T)} 行  测量来源 {len(src_sizes)}  测量批次 {len(bat_sizes)}  "
          f"ȳ {y0:.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"source_key": SOURCE_KEY, "batch_key": BATCH_KEY, "n_folds": N_FOLDS,
                "design": "来源留出 20% 作固定测试集 + 训练部分按批次五折",
                "n_rows": int(len(T)), "n_sources": int(len(src_sizes)),
                "n_batches": int(len(bat_sizes)), "y_mean_all": round(y0, 4),
                "sets": []}

    chosen: list[list[str]] = []
    for combo in candidate_tests(src_sizes, total * TEST_SHARE):
        if len(chosen) >= a.sets:
            break
        # 每套与已有各套之间至少换掉 20 行的来源，否则测试集实质相同
        if any(row_diff(combo, prev, src_sizes) < 20 for prev in chosen):
            continue
        chosen.append(combo)

    for s, te_s in enumerate(chosen, start=1):
        is_te = T[SOURCE_KEY].isin(te_s).to_numpy()
        te = T[is_te].copy()
        tr_bat = sorted(set(T.loc[~is_te, BATCH_KEY]))
        rest_sizes = bat_sizes.loc[tr_bat]
        rest_ymean = bat_ymean.loc[tr_bat]
        targets = [rest_sizes.sum() / N_FOLDS] * N_FOLDS
        assign, sc = solve_bins(rest_sizes, rest_ymean, targets, y0,
                                seed=1412 + 37 * s, test_weight=1.0)
        if assign is None:
            print(f"  set {s}: 内层五折未找到可行解，跳过")
            continue
        blocks = [[b for b, j in assign.items() if j == k] for k in range(N_FOLDS)]

        set_dir = OUT / f"set_{s}"
        set_dir.mkdir(parents=True, exist_ok=True)
        set_meta = {"set": s, "test_sources": sorted(te_s), "n_test": int(len(te)),
                    "y_mean_test": round(float(te.y.mean()), 4),
                    "inner_objective": round(sc, 4), "folds": []}

        for k, va_b in enumerate(blocks):
            tr_b = [b for blk in blocks if blk is not va_b for b in blk]
            is_va = T[BATCH_KEY].isin(va_b).to_numpy()
            is_tr = T[BATCH_KEY].isin(tr_b).to_numpy()
            tr, va = T[is_tr].copy(), T[is_va].copy()

            btr, bva, bte = set(tr_b), set(va_b), set(T.loc[is_te, BATCH_KEY])
            assert not (btr & bva) and not (btr & bte) and not (bva & bte), "批次跨份"
            assert len(tr) + len(va) + len(te) == len(T), "行数不守恒"
            assert btr | bva == set(tr_bat), "训练部分没有被五折切尽"
            assert not ((set(tr[SOURCE_KEY]) | set(va[SOURCE_KEY])) & set(te_s)), \
                "测试来源在训练侧出现"

            pair = T.protein_a.astype(str) + "|" + T.protein_b.astype(str)
            stats = {
                "set": s, "fold": k + 1,
                "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                "share_train": round(len(tr) / total, 4),
                "share_val": round(len(va) / total, 4),
                "share_test": round(len(te) / total, 4),
                "train_test_ratio": round(len(tr) / len(te), 3),
                "train_portion_vs_test_ratio": round((len(tr) + len(va)) / len(te), 3),
                "train_val_ratio": round(len(tr) / len(va), 3),
                "n_sources_train": len(set(tr[SOURCE_KEY])),
                "n_sources_test": len(te_s),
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
            d = set_dir / f"fold_{k + 1}"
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
        print(f"  set {s}  test {len(te):3d} 行（{len(te)/total:.0%}）/ "
              f"{len(te_s)} 份来源  ȳ {te.y.mean():.2f}  "
              f"val {min(f['n_val'] for f in set_meta['folds'])}~"
              f"{max(f['n_val'] for f in set_meta['folds'])}  "
              f"train {min(f['n_train'] for f in set_meta['folds'])}~"
              f"{max(f['n_train'] for f in set_meta['folds'])}")

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[04c] 完成  {OUT}  共 {len(manifest['sets'])} 套")
    tests = [set(m["test_sources"]) for m in manifest["sets"]]
    for i, m in enumerate(manifest["sets"]):
        ov = [jaccard(tests[i], tests[j]) for j in range(len(tests)) if j != i]
        print(f"      set {m['set']}: {m['n_test']:3d} 行 / {len(tests[i])} 份来源，"
              f"与其它套的 Jaccard 最高 {max(ov) if ov else 0:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
