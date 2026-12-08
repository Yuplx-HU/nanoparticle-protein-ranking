"""分组划分的公用工具：把若干「不可拆分的组」分进若干个箱子，并做局部交换。

`split_batch.py`（按测量批次）与 `split_source.py`（按测量来源）共用。
箱子分两类：0 号是测试箱，其余是五折的验证块，两类目标不同，所以接口里传
`targets` 列表而不是单个目标值。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def assign_bins(sizes: pd.Series, targets: list[float]) -> dict[str, int]:
    """贪心装箱：大批次先放，每次挑「放进去之后超出目标最少」的箱。"""
    assign: dict[str, int] = {}
    load = [0.0] * len(targets)
    for sid, n in sizes.sort_values(ascending=False).items():
        j = int(np.argmin([load[b] + n - targets[b] for b in range(len(targets))]))
        assign[sid] = j
        load[j] += n
    return assign


def score(assign: dict[str, int], sizes: pd.Series, ymean: pd.Series,
          targets: list[float], y0: float, test_weight: float = 2.0) -> float:
    """目标函数：各箱行数相对偏离的加权和 + 0.5 × 各箱 y 均值偏离。

    测试箱权重加倍 —— 它的行数是最终指标的样本量，比验证块的平衡更要紧。
    """
    load = [0.0] * len(targets)
    ysum = [0.0] * len(targets)
    for sid, b in assign.items():
        load[b] += float(sizes[sid])
        ysum[b] += float(ymean[sid]) * float(sizes[sid])
    weights = [test_weight] + [1.0] * (len(targets) - 1)
    dev = sum(w * abs(l - t) / t for w, l, t in zip(weights, load, targets))
    ydev = sum(abs(ysum[b] / max(load[b], 1) - y0) for b in range(len(targets)))
    return dev + 0.5 * ydev


def refine(assign: dict[str, int], sizes: pd.Series, ymean: pd.Series,
           targets: list[float], y0: float, rng, rounds: int = 20000,
           test_weight: float = 2.0) -> dict[str, int]:
    """随机交换两个箱里的一个组，目标函数变小就接受。"""
    best = dict(assign)
    best_sc = score(best, sizes, ymean, targets, y0, test_weight)
    sids = list(best)
    for _ in range(rounds):
        a, b = rng.choice(len(sids), 2, replace=False)
        if best[sids[a]] == best[sids[b]]:
            continue
        cand = dict(best)
        cand[sids[a]], cand[sids[b]] = best[sids[b]], best[sids[a]]
        sc = score(cand, sizes, ymean, targets, y0, test_weight)
        if sc < best_sc - 1e-9:
            best, best_sc = cand, sc
    return best


def _cost(load: float, ysum: float, target: float, y0: float, w: float) -> float:
    """单个箱子的代价：行数相对偏离（乘以权重）+ 0.5 × y 均值偏离。"""
    dev = w * abs(load - target) / target
    return dev + 0.5 * abs(ysum / max(load, 1.0) - y0)


def solve_bins(sizes: pd.Series, ymean: pd.Series, targets: list[float],
               y0: float, seed: int, rounds: int = 30000,
               test_weight: float = 2.0, tries: int = 30):
    """求一组装箱方案：随机起点 + 交换搜索，重复若干次取目标函数最小的。

    随机起点是为了让「多套划分」真的不一样 —— 若都从同一个贪心解出发，不同随机
    种子最后会收敛到几乎相同的箱子，多套就失去比较意义。
    空箱的解直接丢弃：某一折没有验证样本，指标无从计算。

    目标函数是「各箱代价之和」，所以一次交换只影响两个箱子的代价，按差分算，
    每步 O(1)；否则 30 次重启 × 3 万步 × 101 个批次会慢到跑不完。
    """
    n_bin = len(targets)
    weights = [test_weight] + [1.0] * (n_bin - 1)
    sids = list(sizes.index)
    n = [float(sizes[s]) for s in sids]
    yv = [float(ymean[s]) * float(sizes[s]) for s in sids]

    best, best_sc = None, float("inf")
    for t in range(tries):
        rng = np.random.default_rng(seed + 1000 * t)
        lab = rng.integers(0, n_bin, size=len(sids))
        load = [0.0] * n_bin
        ysum = [0.0] * n_bin
        for i, b in enumerate(lab):
            load[b] += n[i]
            ysum[b] += yv[i]
        if min(load) <= 0:
            continue
        cur = sum(_cost(load[b], ysum[b], targets[b], y0, weights[b])
                  for b in range(n_bin))
        for _ in range(rounds):
            a, c = rng.integers(0, len(sids), size=2)
            ba, bc = lab[a], lab[c]
            if ba == bc:
                continue
            old = _cost(load[ba], ysum[ba], targets[ba], y0, weights[ba]) + \
                _cost(load[bc], ysum[bc], targets[bc], y0, weights[bc])
            la, ya = load[ba] - n[a] + n[c], ysum[ba] - yv[a] + yv[c]
            lc, yc = load[bc] - n[c] + n[a], ysum[bc] - yv[c] + yv[a]
            if la <= 0 or lc <= 0:      # 不允许把某个箱搬空
                continue
            new = _cost(la, ya, targets[ba], y0, weights[ba]) + \
                _cost(lc, yc, targets[bc], y0, weights[bc])
            if new < old - 1e-12:
                load[ba], ysum[ba] = la, ya
                load[bc], ysum[bc] = lc, yc
                lab[a], lab[c] = bc, ba
                cur += new - old
        if cur < best_sc - 1e-9:
            best = {sids[i]: int(lab[i]) for i in range(len(sids))}
            best_sc = cur
    return best, best_sc
