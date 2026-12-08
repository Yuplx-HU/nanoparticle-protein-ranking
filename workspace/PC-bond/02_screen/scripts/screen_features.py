"""蛋白轴 Step 3 — 粗筛特征与签核（对应技能的 `step-03-screen-features.md`）。

这是**泄漏闸门**：把每个来源列判为 drop / keep / expand / construct，写成两份审计
产物，交人过目后才允许计算任何特征。

    <ws>/02_screen/feature_plan.csv    逐列：column, decision, method, reason
    <ws>/02_screen/construct_spec.json 构造算子清单（Step 7/9 由 feat_construct 消费）

本轴的判据与通用表格不同，有三条本轴特有的规则：

1. **组内恒定 ⇒ Δ ≡ 0。** 一个批次里除蛋白之外全不变，所以所有批次条件列
   （纳米颗粒、缓冲液、温度、pH）的组内差恒为 0。它们**不能作主效应**，
   只能与变化的蛋白量相乘（交互），或让树模型按批次切分后各自拟合。
2. **扩展会取代稀疏的实测副本。** 某些实测列由更强的描述符覆盖，标 drop 并写
   「superseded」。v2 数据里这类列（`protein_mw_kda` / `cys_residues` /
   `buffer_composition`）已从数据集删除，本规则目前无适用列，机制保留。
3. **标签是 `logKb` 的组内比较。** 于是 `kb_m1` / `kb` / `logKb` 三者都是泄漏，
   必须 drop（实测 `y == 1{logKb_A > logKb_B}` 347/347 成立）。

自动检测的部分：全空列、零方差列、与标签代数相关的列、扩展可取代的列、
精确重复列。判断不了的部分（哪些构造值得做）留成显式清单交人决定。

用法
----
    python 02_screen/scripts/screen_features.py [--ws <蛋白轴目录>]
"""
from __future__ import annotations
# --- 共享模块在 scripts/lib/，本文件已在子目录中，先把 lib 加入搜索路径
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "lib"))

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protein_pairs as pp                                    # noqa: E402

WS = Path(__file__).resolve().parents[2]

# ── 身份/文本列：不可计算，或只是别的列的文本副本 ──────────────────────────
# 以下命名判据表一律按**语义名**（去掉 `_a`/`_b` 后缀）匹配，
# 因为配对表两侧的列各自承载同一个语义。
# 以下命名判据表一律按**语义名**匹配：配对表两侧的 `xxx_a` / `xxx_b`
# 承载同一语义，判定时先经 `_pair_base()` 去掉侧别后缀再查表。
IDENT = {
    "paper_doi": "identifier — kept as a grouping key for the split, never a feature",
    "sid": "batch identifier — grouping key only",
    "unit_index": "row index — no physical meaning",
    "group": "batch key (paper|sid) — grouping only",
    "protein_name": "free text; the UniProt accession is the computable key",
    "protein_uniprot_id": "superseded by first_chain (same accession; the multi-chain "
                          "suffix is not used by the pair key)",
}
# ── 泄漏列：与标签代数相关 ────────────────────────────────────────────────
LEAK = {
    "logKb": "LEAK — the label source; y = 1{logKb_A > logKb_B}",
    "kb": "LEAK — the binding constant itself (same quantity as the label source)",
    "kb_m1": "LEAK — the target quantity as extracted from the paper",
}
# ── 扩展源：外部标识符 → 计算描述符 ────────────────────────────────────────
EXPAND = {
    "first_chain": ("feat_generate_protein", "UniProt accession → 48 protein descriptors"),
    "surface_smiles": ("feat_generate_molecule", "coating SMILES → 44 RDKit 2D descriptors"),
}
# ── 扩展会取代的稀疏实测副本（覆盖率写在 reason 里，由脚本实测填入）────────
# v2：`protein_mw_kda` / `cys_residues` / `buffer_composition` / `n_meas`
#     已从数据集删除，不再出现在单元表里，故从本表移除。
SUPERSEDED = {
}
# ── 冗余列：信息会被别处更精确地表达，用户明确要求去掉 ─────────────────────
REDUNDANT = {
    "buffer_concentration": "user decision (2026-10-23): dropped entirely. It has only "
                            "three levels (0.01 / 0.1 / 0.2 M) with 93.7% at 0.01 and "
                            "covers just 126/347 pairs, so it behaves like a coarse "
                            "categorical with a near-degenerate level rather than a "
                            "continuous concentration",
    "surface_modification": "redundant with the surface descriptors expanded from "
                            "`surface_smiles` (e.g. `citrate` is coarse where the SMILES "
                            "gives the actual ligand chemistry) — user decision, Step 4",
}
# ── 批次条件列：组内恒定 ⇒ Δ ≡ 0，只能经交互或树切分起作用 ─────────────────
# v2：`np_size_nm` 与 `np_synthesis_method` 已从数据集删除；尺寸改由 4 组
#     实测尺寸列（TEM/DLS 各长短轴）承载，方法/仪器信息改由 9 个方法列承载。
CONTEXT_NUM = ["size_tem_lat_nm", "size_tem_lon_nm", "size_dls_lat_nm",
               "size_dls_lon_nm", "lspr_peak_lat_nm", "lspr_peak_lon_nm",
               "zeta_np_mv", "ph", "temperature",
               "incubation_time"]
CONTEXT_CAT = ["np_core", "np_shape", "surface_modification", "surface_smiles",
               "surface_smiles_type", "buffer",
               "binding_measurement_technique", "binding_calc_model",
               "quenching_model", "thermodynamic_calc_equation",
               "fluorimeter_instrument", "zeta_instrument", "tem_instrument",
               "uv_vis_instrument", "itc_instrument"]
# ── 蛋白级、组内会变 ⇒ 真正的候选主效应 ────────────────────────────────────
# 用户 2026-10-23 决定：蛋白浓度**不再直通**，改为构造 `log10` 后进入特征
# （浓度横跨 4.65 个数量级，直接直通会让线性路径只看到极端值）。
PROT_LEVEL_LOGGED = ["protein_conc_mol_l"]


def strip_prefix(c: str) -> str:
    """把对级表的列名还原成单元表的列名，好与单元表对齐。

    支持两种历史命名：
      * `c_xxx` —— 旧口径把组内恒定列直通成 `c_<col>` 单份；
      * `xxx_a` / `xxx_b` —— 现口径每对存 A/B 两个样本行，列名带侧别后缀。
    """
    if c.startswith("c_"):
        return c[2:]
    if c.endswith("_a") or c.endswith("_b"):
        return c[:-2]
    return c


def _pair_base(c: str) -> str:
    """对级表列名 → 该列承载的语义名（去掉侧别后缀）。"""
    return c[:-2] if (c.endswith("_a") or c.endswith("_b")) else c


def auto_flags(P: pd.DataFrame) -> dict:
    """能从配对表本身测出来的判据。

    本步骤**只读 `pairs.csv`**（用户 2026-10-23 决定）：它是从单元表直接合并
    出来的完整数据集，粗筛以它为准，不再回头参考 `units.csv`。

    `pairs` 的列分三类，检测口径各不相同：

      * **共享列** —— 组级条件，每对只有一份。组内恒定性用"组内是否只有一个
        取值"判定；它与侧别无关。
      * **`_a` / `_b` 列** —— 两侧各自的样本值。两侧合起来看覆盖度与取值数，
        因为它们是同一列在两个蛋白上的读数。
      * **对比列** —— `protein_a` / `protein_b` / `y`，另作判断。

    所以按 `_pair_base(c)` 归并检测：同一语义的 `xxx_a` 与 `xxx_b` 放在一起
    算，避免把"某一侧恰好全空"误判成整列缺失。
    """
    f = {"all_missing": [], "zero_variance": [], "group_constant": [],
         "exact_duplicate": [], "leak_verified": []}

    # 每个语义名对应的实际列（可能 1 组共享列，也可能 a/b 两列）
    groups: dict[str, list[str]] = {}
    for c in P.columns:
        groups.setdefault(_pair_base(c), []).append(c)

    # 组键：只有共享列能用来分组（_a/_b 列两侧不同，不能做键）
    key = [c for c in pp.GROUP_KEY if c in P.columns]
    g = P.groupby(key, sort=False) if key else None

    for base, real in groups.items():
        if base in ("y", "protein"):
            continue
        # 覆盖度与取值数：同一语义的所有实际列合起来看
        sub = P[real]
        if sub.notna().sum().sum() == 0:
            f["all_missing"].append(base)
            continue
        vals = pd.concat([sub[c] for c in real], ignore_index=True).dropna()
        if vals.nunique() <= 1:
            f["zero_variance"].append(base)
        # 组内恒定：只对共享列有意义（_a/_b 列两侧本就不同，谈不上"组内恒定"）
        shared = [c for c in real if not (c.endswith("_a") or c.endswith("_b"))]
        if shared and g is not None:
            const = all(g[c].nunique(dropna=True).max() <= 1 for c in shared)
            if const:
                f["group_constant"].append(base)

    # 精确重复：同语义的列两两比。要求覆盖面一致且逐行相等。
    bases = [b for b in groups if b not in ("y", "protein")]
    for i, a in enumerate(bases):
        for b in bases[i + 1:]:
            ca, cb = groups[a][0], groups[b][0]
            if P[ca].notna().sum() != P[cb].notna().sum():
                continue
            m = P[[ca, cb]].dropna()
            if len(m) > 1 and (m[ca] == m[cb]).all():
                f["exact_duplicate"].append((a, b))

    # 泄漏核对 1：`kb` 与 `logKb` 是否同一物理量
    if "kb_a" in P.columns and "logKb_a" in P.columns:
        m = P[["kb_a", "logKb_a"]].dropna()
        if len(m) and np.allclose(m.kb_a, 10 ** m.logKb_a, rtol=1e-6):
            f["leak_verified"].append("kb == 10**logKb (exact)")
    # 泄漏核对 2：标签与两侧 logKb 的一致性 —— 直接在 pairs 上验，不需要回查单元表
    if "logKb_a" in P.columns and "logKb_b" in P.columns and "y" in P.columns:
        m = P[["logKb_a", "logKb_b", "y"]].dropna()
        ok = int(((m.logKb_a > m.logKb_b).astype(int) == m.y).sum())
        f["leak_verified"].append(
            f"y == 1{{logKb_A > logKb_B}} holds for {ok}/{len(m)} pairs")
    return f


def plan_rows(P: pd.DataFrame, flags: dict) -> list[dict]:
    """逐列给判据。**只读配对表 `pairs.csv`**（用户 2026-10-23 决定）。

    配对表是从单元表直接合并出来的完整数据集，粗筛以它为准。列分两类：
    共享列（组级条件，每对一份）与 `_a`/`_b` 列（两侧各自的样本值）。
    命名判据表（IDENT / LEAK / SUPERSEDED / REDUNDANT / EXPAND / CONTEXT_* /
    PROT_LEVEL_LOGGED）都按**语义名**写，比较时用 `_pair_base()` 去掉侧别后缀。
    """
    n = len(P)
    rows = []

    def add(col, decision, method, reason):
        rows.append({"column": col, "decision": decision,
                     "method": method or "", "reason": reason})

    def coverage(real_cols):
        """同一语义的所有实际列合起来算覆盖度。"""
        return int(P[real_cols].notna().sum().sum())

    # 语义名 → 实际列
    groups: dict[str, list[str]] = {}
    for c in P.columns:
        groups.setdefault(_pair_base(c), []).append(c)

    for c in P.columns:
        base = _pair_base(c)
        real = groups[base]
        cov = coverage(real)
        cap = cov // len(real) if real else 0          # 单列层面的等价覆盖
        # 命名判据表按**语义名**匹配：`kb_m1_a` 要能命中 `LEAK["kb_m1"]`
        if base in IDENT:
            add(c, "drop", "", IDENT[base])
        elif base in LEAK:
            add(c, "drop", "", LEAK[base])
        elif base in SUPERSEDED:
            add(c, "drop", "", f"{SUPERSEDED[base]} — source covers only {cap}/{n}")
        elif base in REDUNDANT:
            add(c, "drop", "", REDUNDANT[base])
        elif base in EXPAND:
            add(c, "expand", EXPAND[base][0], EXPAND[base][1])
        elif base in flags["all_missing"]:
            add(c, "drop", "", f"100% missing (0/{n} non-null) — nothing to impute")
        elif base in flags["zero_variance"]:
            add(c, "drop", "",
                f"zero variance (single level, {cap}/{n} non-null) — no information")
        elif c in CONTEXT_CAT or base in CONTEXT_CAT:
            add(c, "keep", "pass_through + one_hot",
                "batch-constant categorical (Δ≡0 in every batch). Per user decision it "
                "stays as a main effect (it lets a tree partition batches) AND is "
                "one-hot encoded for the linear path")
        elif c in CONTEXT_NUM or base in CONTEXT_NUM:
            add(c, "keep", "pass_through + interaction",
                "batch-constant numeric (Δ≡0 in every batch), so the pair-level value is "
                "identical for both partners. Per user decision it stays as a main effect "
                "and also feeds curated interactions with protein descriptors")
        elif c in PROT_LEVEL_LOGGED or base in PROT_LEVEL_LOGGED:
            # 直通会与 `log10` 派生列重复，故本源列判 construct（只经变换后使用）
            add(c, "construct", "log10",
                "protein-level and varies within a batch; across 4.65 orders of "
                "magnitude, so it enters the feature set only through `log10`")
        elif c in ("protein_a", "protein_b"):
            # 与 `first_chain_a` / `first_chain_b` **逐行同值**（实测 all() == True），
            # 只是副本。扩展留在 `first_chain_*` 上做，这里 drop，避免同一侧
            # 的蛋白描述符被生成两遍。
            add(c, "drop", "",
                f"duplicate of `first_chain_{c[-1]}` (identical on all rows); "
                "descriptors are expanded from `first_chain_*` instead")
        elif base == "y":
            add(c, "drop", "", "the label — never a feature")
        else:
            add(c, "keep", "pass_through", "unclassified — reviewed by hand")

    # 精确重复：保留第一列，其余 drop（必须在建 dec 之前完成，否则继承的是旧判据）
    for a, b in flags["exact_duplicate"]:
        for r in rows:
            if _pair_base(r["column"]) == b:
                r["decision"] = "drop"
                r["method"] = ""
                r["reason"] = (f"exact duplicate of `{a}` "
                               f"(same coverage, identical on all rows)")
    return rows



# 算子输入名的前缀口径（v2）。
# Step 4 把蛋白描述符取差成 `d_<desc>`、把表面分子描述符直通成 `m_<desc>`，
# 所以算子不能写裸名 —— 否则端点找不到输入列，整条算子被静默跳过
# （实测 29 个 interaction 与 polynomial、gaussian 全部失效）。
PROT_DESC = ("sequence_length", "molecular_weight", "isoelectric_point",
             "instability_index", "aromaticity", "gravy", "helix_ratio",
             "hydrophobic_residue_percent", "net_charge_pH7.4")
MOL_DESC = ("logp", "tpsa", "mol_weight", "num_h_bond_donors", "num_h_bond_acceptors")


def col(name: str) -> str:
    """把裸描述符名映射到 Step 4 实际产出的列名。"""
    if name in PROT_DESC:
        return "d_" + name
    if name in MOL_DESC:
        return "m_" + name
    return name


def construct_spec(flags: dict) -> list[dict]:
    """构造算子清单：丰富但**精选**，不做全组合（用户的明确要求）。

    全组合会是 48 蛋白描述符 × 44 分子描述符 × 11 条件 ≈ 2.3 万项，而本轴只有
    101 个组可学，必然过拟合。这里按机理分组，每组只取少数代表。

    两个**实测**排除的算子（见模块文档）：
      * `log1p` 不能用于 `protein_conc_mol_l` —— 其量级 2.9e-8 ~ 1.3e-3，
        log1p 与恒等映射几乎无差别；该列改用 **log10**（见第 2b 条）；
      * `log1p` 不能用于 `zeta_np_mv` —— 取值最小 -72.3，log1p 会产生 NaN。
    """
    ops: list[dict] = []

    # 1) 类别条件的一热编码（同时是主效应）。
    #    不含 `surface_modification` —— 用户决定用 `surface_smiles` 扩展出的
    #    分子描述符替代这个粗粒度标签。
    #    v2：`np_synthesis_method` 已从数据集删除，不再做一热。
    for cat in ("np_core", "buffer", "np_shape"):
        ops.append({"op": "one_hot", "columns": [cat], "drop_first": True,
                    "handle_unknown": "zero"})

    # 2) 尺度列取 log1p：粒径跨越两个数量级（5 ~ 773 nm），压缩后线性路径的
    #    单调非线性更容易学。
    #    不含 LSPR 峰位：两者覆盖率仅 13.7% / 5.5%，派生特征 < 50% 一律不出
    #    （用户 2026-10-23 规则）。
    ops.append({"op": "log1p",
                "columns": ["size_tem_lat_nm", "size_tem_lon_nm", "size_dls_lat_nm"],
                "suffix": "_log"})
    # 2b) 蛋白浓度取 **log10**（用户 2026-10-23 要求）。
    #     这里必须用 log10 而不是 log1p：浓度量级 2.9e-8 ~ 1.3e-3，均远小于 1，
    #     log1p(x) ≈ x（相关系数 0.99999999），等于没变换；而 log10 把横跨
    #     4.65 个数量级的分布压成 [-7.53, -2.88]，与原始值的相关系数降到 0.34，
    #     这才让线性路径能把它当作有序量使用。
    ops += [
        {"op": "log10", "columns": ["protein_conc_mol_l_a"], "suffix": "_log10"},
        {"op": "log10", "columns": ["protein_conc_mol_l_b"], "suffix": "_log10"},
    ]

    # 3) 有物理含义的比值。
    #    三个候选全部因覆盖率不足被移除（用户 2026-10-23 规则：派生特征
    #    有值行数不足总数一半即不要）：
    #      lspr_aspect_ratio  —— 8/347  (2.3%)
    #      dls_over_tem_size  —— 160/347(46.1%)
    #      charge_per_nm      —— 158/347(45.5%)
    #    源列本身的直通特征仍保留（它们各自覆盖率更高）。

    # 4) 少数几个核心蛋白描述符的二次项（含平方项，刻画曲率）
    ops.append({"op": "polynomial",
                "columns": ["gravy", "net_charge_pH7.4", "isoelectric_point"],
                "degree": 2, "interaction_only": False, "include_bias": False})

    # 5) 蛋白描述符 × 批次条件：全轴唯一让条件起作用的机理通道。
    #    6 × 4 = 24 项（全组合是 48 × 11 = 528），已按机理挑选。
    prot = ["gravy", "net_charge_pH7.4", "isoelectric_point",
            "hydrophobic_residue_percent", "molecular_weight", "helix_ratio"]
    ctx = ["zeta_np_mv", "size_tem_lat_nm", "ph", "temperature"]
    for p in prot:
        for k in ctx:
            ops.append({"op": "interaction", "a": p, "b": k, "name": f"{p}_x_{k}"})

    # 6) 蛋白 × 表面包覆层（分子的亲疏水/极性）：另一条机理通道
    ops += [
        {"op": "interaction", "a": "gravy", "b": "logp", "name": "gravy_x_coating_logp"},
        {"op": "interaction", "a": "net_charge_pH7.4", "b": "tpsa",
         "name": "net_charge_x_coating_tpsa"},
        {"op": "interaction", "a": "hydrophobic_residue_percent", "b": "logp",
         "name": "hydrophobic_pct_x_coating_logp"},
        {"op": "interaction", "a": "molecular_weight", "b": "mol_weight",
         "name": "protein_mw_x_coating_mw"},
        {"op": "interaction", "a": "isoelectric_point", "b": "num_h_bond_donors",
         "name": "pI_x_coating_hbd"},
    ]

    # 7) 高斯核相似度：有界的「匹配程度」特征，σ 缺省取 (a-b) 的合并标准差，
    #    因此跨量纲也可用。
    #    `gauss_tem_dls` 因覆盖率 160/347 (46.1%) 不足半数被移除；
    #    `gauss_protein_np_charge` 覆盖 194/347 (55.9%)，保留。
    ops += [
        {"op": "gaussian", "a": "net_charge_pH7.4", "b": "zeta_np_mv",
         "sigma": 0.0, "name": "gauss_protein_np_charge"},
    ]
    # 统一把算子里的裸描述符名映射到 Step 4 的真实列名（`d_*` / `m_*`）。
    # 端点对缺失输入是「逐列跳过」，所以名字对不上时不会报错，而是**静默**少造
    # 特征 —— 必须在产出 spec 时就改对，不能指望下游发现。
    def remap(op: dict) -> dict:
        if "columns" in op:
            op = {**op, "columns": [col(c) for c in op["columns"]]}
        for k in ("a", "b", "numerator", "denominator"):
            if k in op:
                op = {**op, k: col(op[k])}
        return op

    return [remap(o) for o in ops]


def main() -> int:
    ap = argparse.ArgumentParser(description="蛋白轴 Step 3 粗筛")
    ap.add_argument("--ws", default=str(WS))
    a = ap.parse_args()
    ws = Path(a.ws)
    out = ws / "02_screen"
    out.mkdir(parents=True, exist_ok=True)

    # 本步骤只读配对表 —— 它是从单元表直接合并出来的完整数据集
    P = pd.read_csv(ws / "00_raw/pairs.csv", encoding="utf-8-sig", low_memory=False)
    flags = auto_flags(P)
    rows = plan_rows(P, flags)
    F = pd.DataFrame(rows)[["column", "decision", "method", "reason"]]
    F.to_csv(out / "feature_plan.csv", index=False, encoding="utf-8-sig")

    spec = construct_spec(flags)
    (out / "construct_spec.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[screen] pairs {P.shape}")
    print(f"  自动检测：全空 {len(flags['all_missing'])} 列 "
          f"{flags['all_missing']}")
    print(f"           零方差 {len(flags['zero_variance'])} 列 "
          f"{[c for c in flags['zero_variance'] if c not in flags['all_missing']]}")
    print(f"           精确重复 {flags['exact_duplicate']}")
    print(f"           组内恒定共 {len(flags['group_constant'])} 列")
    for x in flags["leak_verified"]:
        print(f"           泄漏核对：{x}")
    print("\n  判据分布：")
    for d, k in F.decision.value_counts().items():
        print(f"    {d:10s} {k:3d}")
    print(f"\n[out] {out}/feature_plan.csv, construct_spec.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
