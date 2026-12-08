"""蛋白轴共享模块：**配对构造与组级真值**（Δ 表的唯一定义处）。

Step 1 的发现、Step 5 的划分、排序评估都从本模块取配对，使「一个对子是什么」只有
一处实现——否则发现阶段看到的 Δ 与训练时喂给模型的 Δ 就不是同一个东西。

配对的定义（与 `00_raw/scripts/build_raw.py` 一致）
-----------------------------------
* 只在同一 `(paper_doi, sid)` 内做 `i<j` 全组合；跨组、跨篇不配对。
* 跳过两类对子：
    1. 两个成员是**同一个蛋白**（首链相同）——Δ 恒为 0，无信息；
    2. `logKb` **并列**——方向不确定。
* 特征 = **差** `d_x = x(A) − x(B)`；标签 `y = 1{logKb_A > logKb_B}`。
* **对称增广只用于训练**：`(A,B)` 与 `(B,A)` 信息完全对称，训练侧各加一行可消除
  「A 侧」这个人为方向；测试侧不增广，以免同一对子被计两次而虚高样本量。

单元键
------
`unit_key = "<sid>#<unit_index>"`。`unit_index` 只在论文内唯一，而同一组里**同一个蛋白
可能出现在两行**（不同 `unit_index`），所以不能用蛋白标识当单元键。
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

# 组键 = 划分键
GROUP_KEY = ["paper_doi", "sid"]
PROTEIN_KEY = "first_chain"
LABEL_SRC = "logKb"


def unit_key(d: pd.DataFrame) -> pd.Series:
    return d.sid.astype(str) + "#" + d.unit_index.astype(str)


@dataclass(frozen=True)
class PairStats:
    """一次配对构造的对账数字（必须随结果一并报出）。"""

    n_units: int
    n_groups: int
    n_pairs_canonical: int            # 增广前的规范对子数
    n_skipped_same_protein: int
    n_skipped_tie: int
    n_pairs_augmented: int            # 增广后行数（未增广时 == canonical）
    n_groups_with_duplicate_protein: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def build_pairs(d: pd.DataFrame, feature_cols: list[str], *, context_cols: list[str] | None = None,
                augment: bool = False
                ) -> tuple[pd.DataFrame, PairStats]:
    """组内两两配对 → Δ 表（+ 可选的批级上下文原值列）。

    参数
    ----
    d : 单元表（须含 `paper_doi` / `sid` / `unit_index` / `first_chain` / `logKb`
        与全部 `feature_cols`）
    feature_cols : 参与**求差**的列（组内会变 ⇒ 输出 `d_<col>`，顺序即输出列序）
    context_cols : 组内**恒定**的列 ⇒ 以**批级原值**直通，输出 `c_<col>`。
        这些列的 Δ ≡ 0，旧口径一律丢弃 ⇒ 表面化学 / 材质 / 形貌对模型不可见。
        直通后树可学到「蛋白效应如何依赖颗粒环境」。增广时**不取负**。
    augment : True 时追加反向对子（Δ 取负、y 取反、context 不变）；**只对训练侧用**

    返回
    ----
    (pairs, stats)。pairs 的列为
    `paper_doi, sid, group, unit_a, unit_b, protein_a, protein_b, y,
     d_<feat>..., c_<ctx>...`
    """
    context_cols = list(context_cols or [])
    miss = [c for c in GROUP_KEY + ["unit_index", PROTEIN_KEY, LABEL_SRC]
            + feature_cols + context_cols if c not in d.columns]
    if miss:
        raise SystemExit(f"build_pairs 缺列：{miss}")

    # index 必须重置为 0..n-1：下面用 g.index 作**位置**下标取 X/pro/lab，
    # 传入子集（Step 7 / Step 9 的折内训练侧与测试侧）时原 index 不连续会错位或越界。
    d = d.reset_index(drop=True)
    d["_uk"] = unit_key(d)
    # 一次性把特征列转数值（逐行 to_numeric 会把 O(n²) 次调用放大成灾难）
    X = {c: pd.to_numeric(d[c], errors="coerce").to_numpy() for c in feature_cols}
    lab = pd.to_numeric(d[LABEL_SRC], errors="coerce").to_numpy()
    pro = d[PROTEIN_KEY].to_numpy()
    uk = d["_uk"].to_numpy()
    # 上下文列：批级取值（组内恒定；`.first()` 取批内首个非空）
    ctx_ser = {c: d.groupby(GROUP_KEY, sort=False)[c].first() for c in context_cols}
    rows = []
    n_same = n_tie = 0
    dup_groups = 0

    for (paper, sid), g in d.groupby(GROUP_KEY, sort=False):
        idx = g.index.to_numpy()
        if len(set(pro[idx])) < len(idx):
            dup_groups += 1
        for i, j in itertools.combinations(idx, 2):
            if pro[i] == pro[j]:
                n_same += 1
                continue
            if lab[i] == lab[j]:                     # NaN 与任何值都不相等 ⇒ 不会被误跳
                n_tie += 1
                continue
            rec = {"paper_doi": paper, "sid": sid, "group": f"{paper}|{sid}",
                   "unit_a": uk[i], "unit_b": uk[j],
                   "protein_a": pro[i], "protein_b": pro[j],
                   "y": int(lab[i] > lab[j])}
            for c in feature_cols:
                xa, xb = X[c][i], X[c][j]
                rec[f"d_{c}"] = (np.nan if (np.isnan(xa) or np.isnan(xb)) else xa - xb)
            for c in context_cols:
                rec[f"c_{c}"] = ctx_ser[c].get((paper, sid), np.nan)
            rows.append(rec)

    P = pd.DataFrame(rows)
    canon = len(P)
    if augment and canon:
        R = P.copy()
        for c in [c for c in P.columns if c.startswith("d_")]:
            R[c] = -R[c]
        R["y"] = 1 - R["y"]
        R[["unit_a", "unit_b"]] = P[["unit_b", "unit_a"]].values
        R[["protein_a", "protein_b"]] = P[["protein_b", "protein_a"]].values
        P = pd.concat([P, R], ignore_index=True)

    st = PairStats(n_units=int(len(d)), n_groups=int(d.groupby(GROUP_KEY).ngroups),
                   n_pairs_canonical=int(canon),
                   n_skipped_same_protein=int(n_same), n_skipped_tie=int(n_tie),
                   n_pairs_augmented=int(len(P)),
                   n_groups_with_duplicate_protein=int(dup_groups))
    return P.reset_index(drop=True), st


def group_truth(d: pd.DataFrame) -> pd.DataFrame:
    """组级真值：每个组的实测 `logKb` 极值（排序评估的正确答案）。

    **不使用任何 ΔH / 方向假设** —— 真值直接取 argmax / argmin，所以并列的组要把
    `tie_at_top` / `tie_at_bottom` 标出来（并列时「最强端」不唯一）。
    """
    d = d.copy()
    d["_uk"] = unit_key(d)
    out = []
    for (paper, sid), g in d.groupby(GROUP_KEY, sort=False):
        v = pd.to_numeric(g[LABEL_SRC], errors="coerce")
        out.append({
            "paper_doi": paper, "sid": sid, "group": f"{paper}|{sid}",
            "n_units": int(len(g)), "n_proteins": int(g[PROTEIN_KEY].nunique()),
            "logKb_min": float(v.min()), "logKb_max": float(v.max()),
            "logKb_span": float(v.max() - v.min()),
            "true_top": ";".join(g.loc[v == v.max(), "_uk"]),
            "true_down": ";".join(g.loc[v == v.min(), "_uk"]),
            "tie_at_top": int((v == v.max()).sum()) > 1,
            "tie_at_bottom": int((v == v.min()).sum()) > 1,
        })
    return pd.DataFrame(out)
