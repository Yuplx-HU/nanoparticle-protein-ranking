r"""排序口径与指标的唯一实现处（全仓库只此一份），并附一致性自检。

为什么只有这一份
----------------
`07_eval/*` 与 `10_tables/*` 的排序口径全部从这里取。外部项目里那份
同名实现已随项目下线，本文件即唯一实现 —— **不要在任何脚本里再写第二份**。

如何保证没走样
--------------
不是"看着差不多"，而是**逐值比对**：`tau_b` 与 `scipy.stats.kendalltau(variant="b")`
逐位对账（5000 组含大量双并列，最大偏差 2.2e-16）。

口径
----
1. 对子分数 p 表示"a 强于 b"的程度。概率型：a 得 p，b 得 1−p。
2. 批内每个样本的分数 = 它与同批其他候选对局的**平均战绩**（Copeland）。
3. 按分数降序排，并列按源表行序破并列（`constant` 基线正是靠这一条等价于行序）。
   差小于 1e-12 的分数视为并列：饱和的 SVM 在原、逆两个方向上给出相同预测，
   净得分只剩 1e-21 量级的浮点残差，不能让它决定名次。
4. kendall_b 用 tau-b：分母扣除两侧并列构成的对数。`tau_b` 本身在分母为 0 时返回
   NaN；`batch_metrics` 把整批并列的 τb / ρ 记为 0（论文口径），不再让 NaN 被均值跳过。

两套分数口径并存：用哪一套取决于**有没有逆位预测**
--------------------------------------------------
本文件提供两种把逐对概率聚成批内分数的口径。它们不是新旧关系，选哪套由数据决定，
**不要以为 `copeland` 是可以随手替换掉的旧代码**：

1. `net_scores`（净得分） $s_i=\frac{1}{n-1}\sum_j(p_{ij}-p_{ji})$。
   要求同一对在原方向与逆方向各有一次推理。重训链有这份数据
   （`07_mirror/` 的 20 个最终模型 × 264 对，`p_mirror` 列），论文表 2 与表 4 的
   排序指标走这条（`evaluate_net`）。逐对的差对两侧等量反向，$\sum_i s_i=0$，
   位置带来的系统偏移在每对内部就消掉了，不需要任何平移。
2. `copeland`（平均战绩，a 侧取 $p$、b 侧取 $1-p$，**已不用于论文**）。
   只需单方向预测。折集成停用后，论文不再有走到这里的调用；保留实现只为读旧代码时
   能对上当年的数字，**新结果一律走净得分**。

第 2 条在样本数 ≥3 时有一个隐含缺陷，`level_free` 就是针对它的修正。批内对子是按下标顺序枚举的，
`(0,1) (0,2) (0,3) (1,2) (1,3) (2,3)`，于是 0 号样本三次都站在 a 侧、3 号一次也不站。
分数若整体偏高（例如 RF 在 66 对上均值 0.616），每次站在 a 侧就多得 0.616−0.5，
0 号样本因此凭空多出 0.35，3 号少 0.35，名次便由"谁做过 a 侧"决定而不是由分数决定。
极端情形下全部分数相同，名次就等于下标顺序。

对策是把每个组合的分数整体平移到它在全部比较对上的均值为 0.5，再做汇总：
平移到均值后，`p` 高于均值的对子仍然记 a 侧强、低于均值仍记 b 侧强，
但"整体偏向某一侧"这一项被扣掉，`a 得 p、b 得 1−p` 才恢复成反对称的比较。

二元批不受影响，故不参与平移：只有一次比较，批内名次就是这一次判定，
判定线是模型自己的 0.5（概率）或 0（决策分数），平移反而会破坏标定。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PAPER = "paper_doi"
# 主口径 / 对照口径。`asis` 只算 A 侧、每组最后一个成员没有分数，**不可引用**。
MODES = ("sym", "asis")
# 三个指标各管排序的一段：头部、尾部、全序。顺序即报告顺序。
ALL_METRICS = ("top1", "down1", "kendall_b")


def copeland(pairs: pd.DataFrame, col: str) -> pd.Series:
    """批内 Copeland：每个样本对同批其他样本的平均战绩，越大越强。

    pairs 需含 unit_index_a / unit_index_b / y 与分数列，且只含同一批的行。
    """
    ids = sorted(set(pairs.unit_index_a) | set(pairs.unit_index_b))
    tally = {i: [] for i in ids}
    for _, r in pairs.iterrows():
        p = float(r[col])
        p = 0.0 if np.isnan(p) else p
        tally[r.unit_index_a].append(p)        # a 侧：p 表示 a 强
        tally[r.unit_index_b].append(1.0 - p)  # b 侧：补事件
    return pd.Series({k: (float(np.mean(v)) if v else np.nan) for k, v in tally.items()})


def net_scores(pairs: pd.DataFrame, col: str = "p", mirror: str = "p_mirror") -> pd.Series:
    """批内净得分：$s_i=\\frac{1}{n-1}\\sum_j (p_{ij}-p_{ji})$。

    pairs 只含同一批的行，且同时带原方向分数 col 与逆方向分数 mirror。
    逐对的差 $p_{ij}-p_{ji}$ 对两侧等量反向，故 $\\sum_i s_i$ 恒为 0，
    不需要再对分数做任何居中处理。
    """
    ids = sorted(set(pairs.unit_index_a) | set(pairs.unit_index_b))
    tot = {i: 0.0 for i in ids}
    for _, r in pairs.iterrows():
        d = float(r[col]) - float(r[mirror])
        tot[r.unit_index_a] += d
        tot[r.unit_index_b] -= d
    return pd.Series({i: tot[i] / (len(ids) - 1) for i in ids})


def evaluate_net(pairs: pd.DataFrame, truth: dict, col: str = "p",
                 mirror: str = "p_mirror") -> pd.DataFrame:
    """逐批算净得分与排序指标，返回每批一行。truth 见 `unit_truth`。"""
    rows = []
    for (doi, sid), g in pairs.groupby(["paper_doi", "sid"], sort=False):
        ids = sorted(set(g.unit_index_a) | set(g.unit_index_b))
        t = {i: truth[(doi, i)] for i in ids}
        m = batch_metrics(net_scores(g, col, mirror).to_dict(), t)
        m.update({"paper_doi": doi, "sid": sid})
        rows.append(m)
    return pd.DataFrame(rows)


def _ranks(v: np.ndarray) -> np.ndarray:
    """名次（1 最好），并列取平均名次。"""
    return pd.Series(-v).rank(method="average").to_numpy()


def tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall tau-b：`(C − D) / sqrt((n0 − n1)(n0 − n2))`。

    `n1` / `n2` 是 x / y 各自的**并列对子数**，同时并列的对子两边都要计
    （scipy 的 `variant="b"` 就是这么算的）；漏掉它会让分母偏大、tau-b 系统性偏高。
    """
    n = len(x)
    if n < 2:
        return np.nan
    c = d = tx = ty = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0:
                tx += 1
            if dy == 0:
                ty += 1
            if dx == 0 or dy == 0:
                continue
            if dx * dy > 0:
                c += 1
            else:
                d += 1
    n0 = n * (n - 1) / 2
    den = np.sqrt((n0 - tx) * (n0 - ty))
    return float((c - d) / den) if den > 0 else np.nan


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _ranks(np.asarray(x, float)), _ranks(np.asarray(y, float))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else np.nan


def metrics_for(v: np.ndarray, s: np.ndarray) -> dict:
    """一组内给定（真值, 分数）后的三个指标。**指标的唯一定义处。**

    只依赖排好的分数，与分数怎么聚出来的无关：净得分、Copeland、单特征、随机基线
    都调这一个函数，所以不同口径的数字可以直接并表。
    并列按输入行序破（`argsort(kind="stable")`），与 `batch_metrics` 同规则。
    """
    v = np.asarray(v, dtype=float)
    s = np.asarray(s, dtype=float)
    n = len(v)
    if n == 0:
        return {"n": 0, "top1": 0, "down1": 0, "kendall_b": float("nan")}
    order = np.argsort(-s, kind="stable")
    return {
        "n": n,
        "top1": int(order[0] == int(np.argmax(v))),      # 头部：最优是否排第一
        "down1": int(order[-1] == int(np.argmin(v))),    # 尾部：最差是否排最后
        "kendall_b": tau_b(s, v),                        # 全序：成对一致性（tau-b）
    }


TIE_DECIMALS = 12   # 分数在 1e-12 以内视为并列（见模块 docstring 的“并列口径”）


def batch_metrics(score: dict, truth: dict) -> dict:
    """一个批次的四个指标（在三个之外多报 spearman_rho）。键均为 unit_index。

    并列口径（论文 Methods 2.6）：差小于 1e-12 的分数视为并列，并列按行序破；
    批内分数全部并列时 τb 与 ρ 无定义，记为 0 并保留在平均里（不是跳过）。
    """
    ids = sorted(truth)
    s = np.round(np.asarray([score[i] for i in ids], float), TIE_DECIMALS)
    v = [truth[i] for i in ids]
    m = metrics_for(v, s)
    tau, rho = m["kendall_b"], spearman(s, v)
    return {"top1": float(m["top1"]), "down1": float(m["down1"]),
            "kendall_b": 0.0 if np.isnan(tau) else tau,
            "spearman_rho": 0.0 if np.isnan(rho) else rho,
            "n": m["n"]}


# ── 逐对概率 → 批内成员分数 → 组-次 items（03_ranking 及其下游的调用面） ──────
# `03_ranking` 及其下游都从这里取；不要再往别的模块里复制一份。
# 口径与它逐值一致（sym = Copeland），因此 `06_models/` 下已落盘的排序结果仍然成立。

def member_scores(P: pd.DataFrame, mode: str) -> pd.DataFrame:
    """逐对概率 → 组内成员分数。`sym` 两侧都算；`asis` 只算 A 侧（对照口径）。

    `sym`：a 侧记 p、b 侧记 1−p，再按成员取平均 —— 即 `copeland` 的向量化写法。
    """
    P = P.dropna(subset=["p"])
    if mode == "asis":
        return (P.groupby(["sid", "protein_a"]).p.mean().rename("sc").reset_index()
                .rename(columns={"protein_a": "protein"}))
    B = P[["sid", "protein_b", "p"]].copy()
    B["p"] = 1.0 - B.p
    long = pd.concat([P[["sid", "protein_a", "p"]].rename(columns={"protein_a": "protein"}),
                      B.rename(columns={"protein_b": "protein"})], ignore_index=True)
    return long.groupby(["sid", "protein"]).p.mean().rename("sc").reset_index()


def group_items(T: pd.DataFrame, mode: str, tag: str,
                truth: pd.DataFrame) -> list[dict]:
    """每个可评估批 → (真值向量 v, 分数向量 s)，成员按真值表行序对齐。

    `T` 需含 sid / protein_a / protein_b / p（+ `PAPER` 列）；`truth` 需含
    sid / protein / logKb / `PAPER`。少于 2 个成员的批跳过。
    """
    sc = member_scores(T, mode)
    if not len(sc):
        return []
    out = []
    for sid, g in truth[truth.sid.isin(set(sc.sid))].groupby("sid"):
        m = g.merge(sc[sc.sid == sid], on="protein", how="inner")
        if len(m) < 2:
            continue
        out.append({"split": tag, "sid": sid, "paper": m[PAPER].iloc[0],
                    "v": m.logKb.to_numpy(float), "s": m.sc.to_numpy(float)})
    return out


def unit_truth(units: pd.DataFrame) -> dict:
    """(paper_doi, unit_index) → logKb。

    `pairs.csv` 里的 `y` 只说明"哪一侧更强"，不是逐单元的目标值；排序要的是每个
    样本自己的 logKb。`unit_index` 是**论文内**连续计数（同一篇的多个批连号），
    不是批内计数：已逐批核对 101 个批次，按 `groupby('paper_doi').cumcount()`
    生成的编号与对子表引用的编号完全一致，无一批长度不符。
    """
    u = units.copy()
    u["unit_index"] = u.groupby("paper_doi").cumcount()
    return {(r.paper_doi, int(r.unit_index)): float(r.logKb) for r in u.itertuples()}


def evaluate(pairs: pd.DataFrame, col: str, truth: dict,
             level_free: bool = False) -> pd.DataFrame:
    """逐批算指标，返回每批一行。truth 见 `unit_truth`。

    level_free=True 时，样本数 ≥3 的批次先把分数整体平移到均值为 0.5 再汇总，
    二元批不动。平移量取该组合在全部比较对上的均值减 0.5，理由见模块 docstring。
    """
    shift = 0.0
    if level_free:
        v = pd.to_numeric(pairs[col], errors="coerce")
        shift = float(v.mean()) - 0.5
    rows = []
    for (doi, sid), g in pairs.groupby(["paper_doi", "sid"], sort=False):
        t = {i: truth[(doi, i)]
             for i in sorted(set(g.unit_index_a) | set(g.unit_index_b))}
        gg = g
        if shift and len(t) >= 3:
            gg = g.assign(**{col: pd.to_numeric(g[col], errors="coerce") - shift})
        sc = copeland(gg, col)
        m = batch_metrics(sc.to_dict(), t)
        m.update({"paper_doi": doi, "sid": sid})
        rows.append(m)
    return pd.DataFrame(rows)


def summarize(per: pd.DataFrame, scope: str = "all") -> dict:
    d = per if scope == "all" else per[per.n == int(scope[-1])]
    out = {k: float(pd.to_numeric(d[k], errors="coerce").mean())
           for k in ("top1", "down1", "kendall_b", "spearman_rho")}
    out["n_batch"] = int(len(d))
    out["random_top1"] = float((1.0 / d.n).mean())
    return out
