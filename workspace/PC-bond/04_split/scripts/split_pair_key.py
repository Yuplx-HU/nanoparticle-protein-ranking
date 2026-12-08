"""Step 5 — 划分策略：留出蛋白对（5 套）+ 留出蛋白对且蛋白不重叠（3 套）+ 留一蛋白（17 套）。

输出的是**多套** train/test 划分，不是交叉验证：训练集内部不再切，也没有验证集。
「套」= 一个独立的 (train, test) 对。

留出蛋白对（`pair_key`，5 套，主划分）
--------------------------------------
数据只有 17 个蛋白、383 个对子，却只有 **59 种不同的蛋白对组合** —— 平均每个
组合重复 6.5 次（最高 36 次），而 y 的方差有 **68% 在组合之间、32% 在组合之内**。
所以「同一蛋白对出现在 train 与 test」是最大的泄漏源，`pair_key` 是唯一能把它
清零的键：按整组留出，测试集里不存在任何训练集见过的蛋白对。

做法是把 59 个组合分成 5 组，每组轮流当一次测试集 —— 5 个测试集互不重叠，
合起来正是全部 383 对，每套测试集约 77 对、比例约 4:1。

每套测试集覆盖 15~16 个蛋白，**做不到每套 17 个**，这是数量上的硬限制而不是
搜索不够：一个蛋白要出现在每一套里，它至少得有 5 个组合可分配，而 `P01308`、
`P02787`、`P12763` 只有 3 个。详见 `partition_combos`。

留出蛋白对且蛋白不重叠（`pair_key_strict`，3 套）
-------------------------------------------------
在 `pair_key` 之上再加一条：**测试集对子的两个蛋白也不在训练集出现**。
把 17 个蛋白切成 3 组，每组当一次测试侧。

代价必须记住：跨界的对子（一端在测试侧、一端在训练侧）**只能丢弃** —— 放进
训练集就会让测试侧蛋白被模型见过，约束随即失效。这份数据 59/136 的蛋白组合都
被测过，图很密，所以丢弃量不小。

只做 3 套：分成 5 组后每组只剩 3~4 个蛋白，组内对子太少，最小一套测试集只有
12 行、比例跨到 24.9:1，各套之间不可比。详见 `partition_proteins`。

留一蛋白（`lopo/`，17 套）
-------------------------
过滤式划分（不是分组）：把含该蛋白的对子**全部**移出训练集，其余 16 个蛋白的
对子仍完整相连 —— 这正是分组做不到的（17 个蛋白经配对关系连成 1 个连通分量）。
它检验「把一个新蛋白插入已知面板排序」；17 套里测试集的对手蛋白 100% 都在
训练集出现过，所以**不能**把它说成「对新蛋白面板整体外推」。

留一蛋白的测试集有严重伪重复（同一对子跨批次重复，中位 5.2×、最高 19.0×），
指标必须按**去重后的蛋白对**统计；且多数类基线中位 0.594、最高 0.969，
所以必须用平衡准确率 / AUC / F1 而非裸准确率。

配额口径
--------
`pair_key` 按**目标对数**反向挑组（20% × 383 ≈ 77 对），而不是按组数取 20% ——
59 个组合的对子数从 1 到 36，按组数取 20% 会让样本占比在 12.5%~39.4% 之间漂移。
`GroupShuffleSplit(test_size=0.2)` 也不行：它按样本数逼近，在组大小极不均时会退化
（实测已移除的 `formula` 键下会切出 test 194 > train 189）。

本脚本**只做划分**：不插补、不 one-hot、不构造、不标准化、不选择特征。
那些都在 Step 7（`X_train`）与 Step 9（每套内）执行。

用法
----
    python 04_split/scripts/split_pair_key.py [--ratio 0.2] [--seed 1412]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import itertools

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SRC = WS / "03_expanded" / "pairs_features.csv"
OUT = WS / "04_split"

def combo_table(df: pd.DataFrame) -> pd.DataFrame:
    """每个蛋白对组合一行的表：对子数 n、标签均值 y。按 n 降序（确定性）。"""
    pk = df.protein_a.astype(str) + "|" + df.protein_b.astype(str)
    return (df.assign(pk=pk).groupby("pk")
            .agg(n=("y", "size"), y=("y", "mean"))
            .sort_values(["n", "y"], ascending=[False, True]))


def min_cover_combos(tab: pd.DataFrame, proteins: list[str]) -> tuple[list[str], int]:
    """位掩码 DP：求覆盖**全部**蛋白所需对子数最少的组合集（确定性）。

    mask 的每一位代表一个蛋白是否被覆盖；dp[mask] = 覆盖 mask 所需的最少对子数，
    转移 `dp[mask | mask_c] = min(..., dp[mask] + n_c)`。

    用 `np.minimum.at` 而不是花式索引赋值：多个 mask 会映到同一个 dst，
    直接赋值的结果取决于写入顺序，会丢掉更优值（这是个真踩过的坑）。

    为何值得算：实测覆盖全部 17 个蛋白最少只需 38 对（9 组），而 4:1 的预算
    是 77 对 —— 所以「比例」和「覆盖面」可以同时满足，不必二选一。
    """
    pidx = {p: i for i, p in enumerate(proteins)}
    keys = tab.index.tolist()
    size = np.array([int(tab.loc[k, "n"]) for k in keys], dtype=np.int64)
    mask = np.array([(1 << pidx[k.split("|")[0]]) | (1 << pidx[k.split("|")[1]])
                     for k in keys], dtype=np.int64)
    full = (1 << len(proteins)) - 1
    dp = np.full(1 << len(proteins), 10 ** 7, dtype=np.int64)
    dp[0] = 0
    allm = np.arange(1 << len(proteins), dtype=np.int64)
    for ci in range(len(keys)):
        # 必须用本轮更新前的 dp，保证每个组合最多用一次（0/1 背包）
        np.minimum.at(dp, allm | mask[ci], dp + size[ci])

    sel: list[str] = []
    m = full
    while m:
        for ci in range(len(keys)):
            if (m & mask[ci]) and dp[m & ~mask[ci]] + size[ci] == dp[m]:
                sel.append(keys[ci])
                m &= ~mask[ci]
                break
        else:
            break
    return sel, int(dp[full])


N_SETS_PAIR_KEY = 5     # pair_key 出 5 套划分
N_SETS_STRICT = 3       # pair_key_strict 出 3 套（5 套时最小那套测试集只有 12 行）
SEARCH_SEED = 1412      # 只决定分组搜索的路径；换种子得到另一组同样有效的划分


def partition_combos(tab: pd.DataFrame, prot_all: list[str], k: int,
                     seed: int = SEARCH_SEED) -> tuple[list[list[str]], np.ndarray, list[int]]:
    """把 59 个蛋白组合分成 k 组，每组当一次测试集 —— 即 k 套划分。

    目标：各组行数尽量均衡、每组尽量覆盖全部蛋白。先用「大到小塞进当前最轻的组」
    初始化，再用固定步数的局部搬移改进；随机数只用固定种子，所以结果可复现。

    **覆盖缺口 7 是理论最优，不是没搜到。** 一个蛋白要出现在每一组的测试集里，
    它至少得有 k 个组合可分配，所以每组最多覆盖 Σ_p min(deg_p, k) 个蛋白。
    k=5 时度为 3/3/3/4 的四个蛋白各只能贡献 3/3/3/4 次，其余 13 个各贡献 5 次：
    Σ = 13 + 65 = 78，而满覆盖需要 5 x 17 = 85，故缺口至少 7。搜索正好达到 7。
    """
    pidx = {p: i for i, p in enumerate(prot_all)}
    keys = tab.index.tolist()
    size = np.array([int(tab.loc[x, "n"]) for x in keys])
    pm = np.array([(1 << pidx[x.split("|")[0]]) | (1 << pidx[x.split("|")[1]])
                   for x in keys], dtype=np.int64)

    def evaluate(assign: np.ndarray) -> tuple[np.ndarray, list[int]]:
        rows = np.bincount(assign, weights=size, minlength=k)
        covs = []
        for j in range(k):
            m = 0
            for i in np.where(assign == j)[0]:
                m |= int(pm[i])
            covs.append(bin(m).count("1"))
        return rows, covs

    def score(assign: np.ndarray) -> float:
        rows, covs = evaluate(assign)
        return 1000.0 * sum(len(prot_all) - c for c in covs) + rows.var()

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(300):
        assign = np.empty(len(keys), dtype=int)
        rows = np.zeros(k)
        for i in np.argsort(-size):          # LPT 初始化
            j = int(np.argmin(rows))
            assign[i] = j
            rows[j] += size[i]
        cur = score(assign)
        for _ in range(500):
            x, y = (int(v) for v in rng.integers(0, k, 2))
            if x == y:
                continue
            cand = np.where(assign == x)[0]
            if len(cand) <= 1:
                continue
            i = int(cand[rng.integers(len(cand))])
            old = int(assign[i])
            assign[i] = y
            sc = score(assign)
            if sc < cur:
                cur = sc
            else:
                assign[i] = old
        rows, covs = evaluate(assign)
        key = (sum(len(prot_all) - c for c in covs), float(rows.var()))
        if best is None or key < best[0]:
            best = (key, assign.copy(), rows, covs)
    _, assign, rows, covs = best
    return ([[keys[i] for i in np.where(assign == j)[0]] for j in range(k)],
            rows, covs)


def partition_proteins(df: pd.DataFrame, prot_all: list[str], k: int
                       ) -> tuple[list[list[str]], list[list[int]]]:
    """把 nprot 个蛋白分成 k 组，每组当一次测试侧 —— 即 k 套严格划分（穷举求最优）。

    **目标函数以「弃置量」为主。** 严格划分下，一端在测试侧、一端在训练侧的跨界
    对子只能丢弃，而 nprot 个蛋白经配对关系连成 1 个连通分量，跨界量往往很大。
    只看「测试集够不够大」会把蛋白切得均衡但丢掉近半数据（实测 3 组各 5~6 个蛋白
    时弃置 20.7%~47.0%）。所以按字典序优化：

      1. 最大化**最小一套的测试行数** —— 保证每套都能评估；
      2. 最小化**最大一套的弃置行数** —— 数据宝贵，先压住最差的那套；
      3. 最小化各套弃置量的极差 —— 让 k 套之间可比；
      4. 最小化弃置总量。

    组大小不预先固定，而是由目标函数自己选 —— 固定成 6/6/5 会强制制造大量跨界。

    规模：nprot=16、k=3 时蛋白分组约 7e6 种（破对称后），穷举仍在数秒内。
    """
    nprot = len(prot_all)
    pidx = {p: i for i, p in enumerate(prot_all)}
    f = np.zeros(1 << nprot, dtype=np.int64)
    for a, b in zip(df.protein_a, df.protein_b):
        f[(1 << pidx[a]) | (1 << pidx[b])] += 1
    F = f.copy()
    for i in range(nprot):                    # 子集和 zeta 变换：F[m] = 两端都在 m 内的对子数
        bit = 1 << i
        idx = np.arange(1 << nprot)
        sel = (idx & bit) > 0
        F[sel] += F[idx[sel] ^ bit]
    Fv = F.tolist()
    total = int(f.sum())

    best = None

    def consider(blocks: list[list[int]]) -> None:
        """评估一个划分：每块当一次测试侧，其余蛋白作训练侧。"""
        nonlocal best
        masks = [sum(1 << i for i in b) for b in blocks]
        tes, disc = [], []
        for m in masks:
            te = Fv[m]                       # 两端都在测试侧
            tr = Fv[((1 << nprot) - 1) ^ m]  # 两端都在训练侧
            tes.append(te)
            disc.append(total - te - tr)     # 跨界，只能丢弃
        if min(tes) == 0:
            return
        d_max, d_min = max(disc), min(disc)
        key = (-min(tes), d_max, d_max - d_min, sum(disc))
        if best is None or key < best[0]:
            best = (key, masks, tes, disc)

    # 限制增长串（restricted growth string, RGS）：a[i] ∈ {0..max(a[:i])+1}，
    # 与「集合的划分」一一对应，因此枚举 {0..nprot-1} 的全部 RGS 就恰好
    # 遍历 S(nprot,k) 种划分各一次，无重复、无遗漏。
    labels = np.zeros(nprot, dtype=np.int64)

    def rec(i: int, used: int) -> None:
        if i == nprot:
            if used != k:
                return
            blocks = [[j for j in range(nprot) if labels[j] == b] for b in range(k)]
            consider(blocks)
            return
        if used + (nprot - i) < k:      # 剩余蛋白不够把 k 组填满
            return
        for b in range(min(used + 1, k)):
            labels[i] = b
            rec(i + 1, max(used, b + 1))

    rec(0, 0)
    _, masks, tes, disc = best
    groups = [[prot_all[i] for i in range(nprot) if m >> i & 1] for m in masks]
    return groups, [tes, disc]


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 5 划分策略")
    ap.add_argument("--ratio", type=float, default=0.2,
                    help="测试集目标样本占比（默认 0.2，即 4:1；仅用于记录）")
    a = ap.parse_args()

    T = pd.read_csv(SRC, encoding="utf-8-sig", low_memory=False)
    print(f"[split] {SRC.name}  {T.shape}  对子 {len(T)}  y 均值 {T.y.mean():.4f}")
    overall = []
    prot_all = sorted(set(T.protein_a) | set(T.protein_b))

    def emit_split(out_dir: Path, label: str, is_test: np.ndarray, test_groups: list,
                   strategy: str, extra: dict,
                   is_train: np.ndarray | None = None) -> dict:
        """落盘一套划分：先跑不变量断言，再统计、打印并返回 stats。

        `is_train` 缺省为 `~is_test`。`pair_key_strict` 必须显式传入 —— 它有一类
        「跨界对子」（一端测试侧、一端训练侧）两边都不属于，只能丢弃，此时
        train ∪ test ≠ 原表，行数守恒断言要相应放宽。
        """
        g = (T.protein_a.astype(str) + "|" + T.protein_b.astype(str)).to_numpy()
        if is_train is None:
            is_train = ~is_test
            assert list(T.index) == sorted(list(T.index[is_train])
                                           + list(T.index[is_test])), "并集不等于原表"
        else:
            extra = {**extra,
                     "n_discarded_actual": int(len(T) - is_test.sum() - is_train.sum())}
        tr, te = T[is_train].copy(), T[is_test].copy()
        assert len(tr) + len(te) <= len(T), "train+test 超过原表"
        assert not (set(tr.index) & set(te.index)), "train/test 有重叠行"
        assert not (set(g[is_train]) & set(g[is_test])), f"{label}: 有组横跨 train/test"

        tr_pairs = tr.protein_a.astype(str) + "|" + tr.protein_b.astype(str)
        te_pairs = te.protein_a.astype(str) + "|" + te.protein_b.astype(str)
        tr_prot = set(tr.protein_a) | set(tr.protein_b)
        both = float(np.mean([(x in tr_prot and y in tr_prot)
                              for x, y in zip(te.protein_a, te.protein_b)]))
        # 必须用 pandas 的 .isin(set)：np.isin(arr, set) 会把 set 当成 0 维对象比较，
        # 恒返回 False，从而把重复率谎报成 0。
        dup = float(te_pairs.isin(set(tr_pairs)).mean())
        stats = {
            "split": label,
            "n_groups_total": int(len(np.unique(g))),
            "n_groups_test": int(len(np.unique(g[is_test]))),
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "train_test_ratio": round(len(tr) / len(te), 4),
            "ratio_samples_actual": round(len(te) / len(T), 4),
            "y_mean_train": round(float(tr.y.mean()), 4),
            "y_mean_test": round(float(te.y.mean()), 4),
            "duplicate_pair_rate": round(dup, 4),
            "both_proteins_seen_rate": round(both, 4),
            "n_proteins_in_test": len(set(te.protein_a) | set(te.protein_b)),
            "n_proteins_total": len(prot_all),
            "test_kept_out": sorted(map(str, test_groups)),
            **extra,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        tr.to_csv(out_dir / "train.csv", index=False, encoding="utf-8-sig")
        te.to_csv(out_dir / "test.csv", index=False, encoding="utf-8-sig")
        (out_dir / "split_summary.json").write_text(json.dumps(
            {"strategy": strategy, "ratio_target": a.ratio,
             **stats}, ensure_ascii=False, indent=2), encoding="utf-8")
        overall.append(stats)
        drop = stats.get("n_discarded_actual", 0)
        print(f"  [{label}] train {len(tr):3d} / test {len(te):3d}"
              + (f" / 丢弃 {drop:3d}" if drop else "          ")
              + f" = {len(tr)/len(te):5.2f}:1 | 测试ȳ {te.y.mean():.3f} | "
              f"覆盖 {stats['n_proteins_in_test']:2d}/{len(prot_all)} 蛋白 | 重复对 {dup:.1%}")
        return stats

    # ---------- 更严的变体：测试集蛋白也不与训练集重叠，3 套 ----------
    # 在「对子不重复」之上再加一条：测试集对子的两个蛋白都不在训练集出现。
    # 代价是跨界对子必须丢弃 —— 放进训练集就会让测试侧蛋白被模型见过。
    # 只做 3 套：5 套时每组剩 3~4 个蛋白，最小那套测试集只有 12 行、比例跨到 24.9:1。
    print(f"\n══ 更严变体：{N_SETS_STRICT} 套（测试集蛋白也不与训练集重叠）══")
    pg, (ptes, pdisc) = partition_proteins(T, prot_all, N_SETS_STRICT)
    print(f"  分组完成：各套测试行 {ptes} / 弃置 {pdisc}")
    for si, (ts, nte, ndisc) in enumerate(zip(pg, ptes, pdisc), 1):
        trs = [p for p in prot_all if p not in set(ts)]
        # 必须用 & 而不是 |：两端都在测试侧才算测试行。用 | 会把跨界对子也拉进来，
        # 测试集立刻膨胀到覆盖全部 17 个蛋白，约束就白设了（踩过一次）。
        is_test = (T.protein_a.isin(ts) & T.protein_b.isin(ts)).to_numpy()
        is_train = (T.protein_a.isin(trs) & T.protein_b.isin(trs)).to_numpy()
        emit_split(OUT / "pair_key_strict" / f"set_{si}",
                   f"pair_key_strict/set_{si}", is_test, sorted(ts),
                   "hold out protein pairs AND their proteins "
                   "(test-side proteins unseen)",
                   {"selection": f"partition of {len(prot_all)} proteins into "
                                 f"{N_SETS_STRICT} sets, chosen to minimise discarded "
                                 "cross-side pairs",
                    "proteins_unseen_in_train": True,
                    "set_index": si, "n_sets": N_SETS_STRICT,
                    "n_discarded_expected": int(ndisc),
                    "protein_test_side": sorted(ts),
                    "protein_train_side": sorted(trs)},
                   is_train=is_train)

    (OUT / "split_comparison.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {OUT/'split_comparison.json'}")
    print("[split] 未做插补/one-hot/构造/标准化/特征选择 —— 均属 Step 7 与 Step 9")
    return 0


if __name__ == "__main__":
    sys.exit(main())
