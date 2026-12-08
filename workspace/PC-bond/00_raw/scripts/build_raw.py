"""Step 0 — 原始数据处理：32 篇原始抽取表 → 蛋白轴数据集（单元表 + 对级表）。

口径（定稿）
------------
**组 = 一篇论文里「除蛋白质外全部相同」的一组样本**；n 个只变蛋白的样本构成一组。
一篇论文可以有多个组。组内每个蛋白只出现一次（同条件重复测量先按均值合并）。

判据（逐列经验定出）

数据集 v2（2026-10-23）删除了 `system` 与 `np_size_nm`，判据改用显式列：
    `np_core` + `np_shape` + `surface_modification` + `size_tem_lat_nm`
    + `temperature` + `ph` + `buffer`

等价性已对账：旧判据（`np_desc`+`np_size_nm`+…）源表 497 行切出 287 组，新判据同样 287 组，
32 篇中 29 篇组数逐一相同；差异 3 篇均为**旧版数据缺陷被修复**所致，不是判据变松：
* `cbi.2020.109364`  旧 `np_size_nm` 是 `'9.8 ± 4.3'` 带误差字符串 ⇒ 每个字面值都不同，
  误切成 32 组；新版 `size_tem_lat_nm=9.8` 是干净数值 ⇒ 16 组（真正的组数）。
* `ijpharm.2014.06.002` / `la402920f`  旧版根本没有 `np_size_nm` 列（全 NaN）⇒ 整篇塌成
  1 组；新版有真实粒径 ⇒ 12 组。

为什么这几列**不在**判据里
* `protein_conc_mol_l` —— **蛋白级参数**：同一蛋白在自己的浓度上测遍所有温度
  （`molstruc.2023.136413` 里 4 个蛋白分别是 5e-6 / 1.2e-6 / 2.8e-5 / 1e-5，且各自跨
  293/298/303/310 K 恒定）。把它放进判据等于按蛋白切组 ⇒ 实测 272 行掉到 129 行。
* `zeta_np_mv` —— **批属性**。61 个含 zeta 的组里唯一的"不恒定"只是组内只有一个蛋白
  填了值、其余为 NaN；在两侧都有值的对子上 Δ 恒为 0。
* 仪器 / 测量技术 / 拟合模型 / 一切结果列 —— 不用于建模，不参与判据。

本脚本**不提取任何特征**：不调端点、不算描述符、不做构造算子。
产物只有 单元表（组 × 蛋白）与对级表（两个蛋白 + 对中相同的条件）。

用法
----
    python 00_raw/scripts/build_raw.py [--src <dataset 源目录>] [--out <目录>]
"""
from __future__ import annotations
# --- 共享模块在 scripts/lib/，本文件已在子目录中，先把 lib 加入搜索路径
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "lib"))

import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protein_pairs as pp  # noqa: E402

# 源：32 篇论文各自的 data.csv（只读）
DEFAULT_SRC = HERE.parents[1] / "dataset"   # 32 篇论文各一个 <doi>/data.csv
# 输出目录 = 本脚本所在目录的上一级 / 00_raw
DEFAULT_OUT = HERE.parents[1] / "00_raw"

# ---------------------------------------------------------------- 列名归一
# 同一物理量在不同论文里换了列名 ⇒ 不合并会把组切碎。只列真正同义的。
ALIAS: dict[str, list[str]] = {
    # 温度：一篇用 K、其余用 °C 口径数值（此处只做列合并，不改数值）
    "temperature":            ["temperature_K"],
    # 缓冲液浓度：mol/L 与未标单位列实为同一量
    "buffer_concentration":   ["buffer_concentration_mol_L"],
    # 蛋白浓度：µM 需换算（见 UNIT_SCALE）
    "protein_conc_mol_l":     ["protein_conc_mol_L"],
    "binding_measurement_technique": ["binding_technique"],
    "thermodynamic_calc_equation":   ["thermodynamic_calc_equation.1"],
    "error_of_deltaG":        ["error of deltaG", "errir of deltaG", "error of deldaG"],
    "error_of_deltaG_1":      ["error of deltaG.1", "error of deldaG.1"],
    "paper":                  ["paper_id"],
}
# 合并时需先做单位换算的源列：列名 → 乘数
UNIT_SCALE: dict[str, float] = {"protein_conc_um": 1e-6}

# ---------------------------------------------------------------- Hill 剔除
# Hill 系数落在 [HILL_MIN, HILL_MAX] 之外的样本整行剔除。
# 上界 1.5 必设：n 明显大于 1 时表观常数的量级被放大（单位 M^-n）。
# 下界默认不设（0.0）：论文发布的 291 个样本、101 个批、347 个比较对就是这样建成的。
# 源库有两条 Hill 系数低于 0.5 的记录（0.45 与 0.32，论文 10.1016-j.cbi.2020.109364 的
# P02769），它们与同批的 Q3SZR3 共 4 个样本保留在数据集里。
# `--hill-min 0.5` 会把它们剔除，得到 287 / 99 / 345，与论文数字不符，只用于敏感性分析。
HILL_MAX: float = 1.5
HILL_MIN: float = 0.0

# ---------------------------------------------------------------- 判据列
# 判据的语义是**「除蛋白质外，其余一切条件都相同」**，所以要把所有"组内应当恒定"
# 的列都写进来，而不能只留少数几列。只留少数列的风险是**假合并**：两组实际条件
# 不同（换了仪器、换了淬灭模型），却被当成同一组，组内比较就不成立。
#
# v2（2026-10-23）：`np_desc`(由 `system` 剥离蛋白名) 与 `np_size_nm` 已从数据集
# 删除，改用显式列。`size_tem_lat_nm` 承接旧 `np_size_nm` 的"粒径区分"职责。
#
# 纳入标准：该列在**现有组内**实测恒定（497 行全量核验，见下方分组注释）。
# 排除的三类：
#   * 蛋白质身份/浓度 —— 组内按定义变化，纳入等于按蛋白切组；
#   * 目标与结果列（`kb_m1`/`deltaG`/`deltaH`/`deltaS`/`n_sites`/`hill_coeff`）
#     —— 是测量结果，不是实验条件，且 hill 已在入口剔除；
#   * `paper`/`paper_doi` —— 分组键之外再加一层论文归属，语义重复。
#
# 关于缺失：DLS/LSPR 有大量**整篇缺失**（`size_dls_*` 129/497、`lspr_peak_*`
# 371–430/497）。NaN 在判据里一律写成字符串 "nan"，因而"都缺"会被视为相同 ——
# 这在单篇内无碍，但若把这类稀疏列当**唯一**的区分依据，就会跨篇假合并。
# 因此稀疏列只作补充，真正的区分仍靠 `np_core`+`np_shape`+`surface_*`+`size_tem_*`。
GROUP_KEY = [
    # ── 纳米颗粒身份与表面化学 ──
    "np_core",                  # 核材料
    "np_shape",                 # 形貌
    "surface_modification",     # 表面修饰（含具体配体）
    "surface_smiles",           # 修饰分子 SMILES
    "surface_smiles_type",      # 修饰分子类别
    # ── 尺寸 ──
    "size_tem_lat_nm", "size_tem_lon_nm",
    "size_dls_lat_nm", "size_dls_lon_nm",
    "lspr_peak_lat_nm", "lspr_peak_lon_nm",
    # ── 胶体状态 ──
    "zeta_np_mv",
    # ── 溶液条件 ──
    "buffer", "buffer_concentration", "ph", "temperature", "incubation_time",
    # ── 测定方法与仪器（论文级，组内恒定；写进判据使"其余条件相同"无遗漏）──
    "binding_measurement_technique",
    "binding_calc_model",
    "quenching_model",
    "thermodynamic_calc_equation",
    "fluorimeter_instrument",
    "zeta_instrument",
    "tem_instrument",
    "uv_vis_instrument",
    "itc_instrument",
]

# 批级恒定 ⇒ 直通为对级表的 `c_*` 列（训练时的纳米颗粒/环境特征）
# v2：`np_size_nm` / `pdi` / `np_synthesis_method` / `band_gap_ev` /
#     `np_number_per_ml` / `np_total_surface_area_nm2_per_ml` / `buffer_composition` /
#     `ionic_strength` 已从数据集删除，从列表移除（保留会让下游凭空期待不存在的列）。
CTX_COLS = [
    # 纳米颗粒
    "np_core", "np_shape", "size_tem_lat_nm", "size_tem_lon_nm",
    "size_dls_lat_nm", "size_dls_lon_nm", "lspr_peak_lat_nm", "lspr_peak_lon_nm",
    "zeta_np_mv",
    "surface_modification", "surface_smiles", "surface_smiles_type",
    # 实验环境
    "buffer", "buffer_concentration", "ph", "temperature",
    "incubation_time",
    # 测定方法与仪器（论文级；已在 GROUP_KEY 内恒定，故可安全直通为 c_* 上下文）
    "binding_measurement_technique", "binding_calc_model", "quenching_model",
    "thermodynamic_calc_equation", "fluorimeter_instrument", "zeta_instrument",
    "tem_instrument", "uv_vis_instrument", "itc_instrument",
]
# 蛋白级（组内变化）⇒ 进单元表，本阶段不求差
# v2：`protein_mw_kda` / `cys_residues` 已从数据集删除。
PROT_COLS = ["protein_uniprot_id", "protein_name", "protein_conc_mol_l"]


def read_any(path: Path) -> pd.DataFrame:
    """多编码回退读取。语料里有 gb18030 与 latin-1 混编的文件。"""
    last = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            d = pd.read_csv(path, dtype=str, encoding=enc, low_memory=False)
            d.columns = [c.strip() for c in d.columns]
            return d
        except UnicodeDecodeError as e:      # 换编码重试
            last = e
    raise SystemExit(f"读不出 {path}：{last}")


def canon(df: pd.DataFrame) -> pd.DataFrame:
    """列名归一：把别名列并入规范列（先做单位换算），并去掉制表符等空白。"""
    df = df.copy()
    for dst, srcs in ALIAS.items():
        series = df[dst] if dst in df.columns else pd.Series(np.nan, index=df.index)
        for s in srcs:
            if s in df.columns:
                series = series.fillna(df[s])
        if dst in df.columns or any(s in df.columns for s in srcs):
            df[dst] = series
    for src, k in UNIT_SCALE.items():
        if src not in df.columns:
            continue
        v = pd.to_numeric(df[src], errors="coerce") * k
        if "protein_conc_mol_l" in df.columns:
            df["protein_conc_mol_l"] = df["protein_conc_mol_l"].fillna(v)
        else:
            df["protein_conc_mol_l"] = v
    # 逐列赋值会把块打碎 ⇒ 交给 pandas 重新整合一次，消掉 PerformanceWarning
    return df.copy()


_KB_RE = re.compile(r"^\s*([0-9.]+(?:[eE][-+]?\d+)?)")


def parse_kb(v) -> float:
    """`kb_m1` 是带误差的字符串（`1.4 ± 0.5E6`）⇒ 取点估计。

    数字本身可能是 `1.4E6` 这种把数量级写在**误差**里的写法（`2.5 ± 0.5E5` 表示
    2.5e5），所以先按原样解析，解析不出再退回 `±` 两侧的公共指数。
    """
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().replace(",", "")
    if not s or s.lower() in ("nan", "none", "-"):
        return np.nan
    m = _KB_RE.match(s)
    if not m:
        return np.nan
    head = float(m.group(1))
    if "e" in s.lower().replace("±", " ").split()[0]:
        return head
    # 点估计没写指数时，指数只可能出现在 ± 之后的误差里
    exp = re.findall(r"[eE]([-+]?\d+)", s)
    return head * (10.0 ** int(exp[0])) if exp else head


def first_chain(s: pd.Series) -> pd.Series:
    """多链复合物 → 首链作代表（与端点 `feat_generate_protein` 口径一致）。"""
    return s.astype(str).str.split("/").str[0]


def np_desc(system: pd.Series) -> pd.Series:
    """`system` 的格式是 `<纳米颗粒描述> + <蛋白名>` ⇒ 去掉最后一个 `+` 之后的部分。

    这是语料里**唯一**直接编码「同一体系、只换蛋白」的字段，比逐列拼条件更可靠。
    """
    return (system.fillna("")
            .str.rsplit("+", n=1).str[0].str.strip())


def check(label: str, cond: bool, extra: str = "") -> None:
    print(f"  [{'ok ' if cond else 'FAIL'}] {label}{('  ' + extra) if extra else ''}")
    if not cond:
        raise SystemExit(f"断言失败：{label} {extra}")


def build_units(src: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """原始 32 篇 → (单元表, 原始长表, 剔除记录)。

    剔除记录会写进 `summary.json`，否则"为什么少了这些行"事后无从复核。
    """
    frames = []
    for f in sorted(src.glob("*/data.csv")):
        d = canon(read_any(f))
        d["paper_doi"] = f.parent.name
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    check("源行数 = 497", len(raw) == 497, str(len(raw)))

    # v2：`system` / `np_desc` 已从数据集中删除，不再派生 np_desc。
    #     判据改用显式列（见 GROUP_KEY 注释）。

    # 剔除 Hill 系数越界的行：落在 [HILL_MIN, HILL_MAX] 之外的一律不要。
    # 理由：`hill_coeff` 与 `logKb` 出自同一次双对数拟合，n 偏离 1 越远，表观常数
    # 的量级越不可比（Hill 方程输出单位是 M^-n），这些点的 logKb 与物理结合常数
    # 不在同一尺度上。剔除必须发生在**分组之前** —— 否则会留下只剩 1 个蛋白的
    # 空组，污染下游的成对比较。
    n_src = len(raw)
    if "hill_coeff" in raw.columns:
        hill = pd.to_numeric(raw["hill_coeff"], errors="coerce")
        raw["hill_coeff"] = hill
        out = (hill < HILL_MIN) | (hill > HILL_MAX)
        # 逐篇记录，便于复核
        drop_log = (raw.loc[out, ["paper_doi", "protein_uniprot_id"]]
                    .assign(hill=hill[out]).sort_values("hill", ascending=False))
        raw = raw.loc[~out].reset_index(drop=True)
        print(f"  [ok ] 剔除 hill_coeff 不在 [{HILL_MIN}, {HILL_MAX}] 的行: {int(out.sum())} 行"
              f"（{n_src} → {len(raw)}）；涉及 {drop_log.paper_doi.nunique()} 篇")
        for _, r in drop_log.iterrows():
            print(f"         {r.paper_doi:<42}{r.protein_uniprot_id:<12}{r.hill:>6.2f}")
    else:
        drop_log = pd.DataFrame(columns=["paper_doi", "protein_uniprot_id", "hill"])
        print("  [ok ] 源表无 hill_coeff 列，跳过剔除")

    raw["kb"] = raw["kb_m1"].map(parse_kb)
    raw["logKb"] = np.log10(pd.to_numeric(raw["kb"], errors="coerce"))
    raw["first_chain"] = first_chain(raw["protein_uniprot_id"])
    check("kb_m1 全部解析成功", int(raw.logKb.isna().sum()) == 0,
          f"失败 {int(raw.logKb.isna().sum())} 行")

    # v2 判据含稀疏列（`size_tem_lat_nm` 只有 27/32 篇带该列）。整列缺失的篇
    # 不该被判据卡死 —— 缺列等价于"粒径未知"，补 NaN 后按同一套逻辑分组。
    for c in GROUP_KEY:
        if c not in raw.columns:
            raw[c] = np.nan
    # 粒径先数值化再分组：源表是字符串，'9.8' 与 '9.80' 会被当成两个组。
    raw["size_tem_lat_nm"] = pd.to_numeric(raw["size_tem_lat_nm"], errors="coerce")

    # 组号：篇内按判据值排序后顺序编号 ⇒ 可复现、不依赖行序
    keyed = raw[GROUP_KEY].astype(str).agg("|".join, axis=1)
    raw["_gk"] = keyed
    order = (raw.groupby(["paper_doi", "_gk"], sort=True).size()
             .reset_index()[["paper_doi", "_gk"]])
    order["sid"] = (order.groupby("paper_doi").cumcount()
                    .map(lambda i: f"{i:02d}"))
    order["sid"] = order.paper_doi + "::prot::" + order.sid
    raw = raw.merge(order, on=["paper_doi", "_gk"], how="left")

    # 单元 = (组, 蛋白)：同条件重复测量按均值合并
    keep = [c for c in CTX_COLS + PROT_COLS if c in raw.columns]
    # 源表是 dtype=str 读进来的 ⇒ 数值列必须先强制转换，否则 mean 会在 object 上报错
    # 注意：`surface_smiles_type` 是文本列，必须列入 TXT —— 漏了会被 to_numeric
    #      静默转成 NaN，整列数据凭空消失。
    TXT = {"protein_uniprot_id", "protein_name", "np_core", "np_shape",
           "surface_modification", "surface_smiles", "surface_smiles_type",
           "buffer",
           # 方法与仪器列全是文本，漏写会被 to_numeric 静默清成 NaN
           "binding_measurement_technique", "binding_calc_model", "quenching_model",
           "thermodynamic_calc_equation", "fluorimeter_instrument",
           "zeta_instrument", "tem_instrument", "uv_vis_instrument",
           "itc_instrument"}
    num = [c for c in keep if c not in TXT]
    for c in num:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    txt = [c for c in keep if c in TXT]
    agg = {c: ("mean" if c in num else "first") for c in keep}
    agg["kb_m1"] = "first"
    agg["logKb"] = "mean"
    agg["kb"] = "mean"
    # 不产出 `n_meas`（用户 2026-10-23 决定去掉：它是合并次数的记账量，
    # 不描述实验条件，也不参与分组）。合并次数仍由 `n_merged` 汇总进 summary。
    units = (raw.groupby(["paper_doi", "sid", "first_chain"], sort=False)
             .agg(agg).reset_index())
    n_merged = len(raw) - len(units)      # 单蛋白组过滤前先记账，否则数字会被过滤污染

    # 只保留**真正的组**：组内蛋白数 ≥ 2。单蛋白的「组」构不成对子（用户定义：
    # n 个只变蛋白质的样本构成一组），留在表里只会稀释数据集。
    gsz = units.groupby(["paper_doi", "sid"])["first_chain"].transform("nunique")
    n_before, n_drop = len(units), int((gsz < 2).sum())
    units = units.loc[gsz >= 2].reset_index(drop=True)
    # 剔除后再编号：sid 与 unit_index 都重新从 0 连续排，读表时一眼能看出规模
    old = units["sid"]
    newnum = (old.drop_duplicates().reset_index(drop=True).reset_index()
              .set_index("sid")["index"])
    units["sid"] = (units.paper_doi + "::prot::"
                    + old.map(newnum).map(lambda i: f"{int(i):02d}"))
    print(f"  [ok ] 剔除单蛋白组：{n_drop} 行（{n_before} → {len(units)}）")

    # 行序按组排：表是给人看的，若按蛋白排，一个组的多行会被拆散，
    # 读起来就变成「同一蛋白、变温度」——正好把组结构看反。组内再按首链定序。
    units = (units.sort_values(["paper_doi", "sid", "first_chain"])
             .reset_index(drop=True))
    # unit_index 必须在排序之后编，否则编号与文件行序对不上
    units["unit_index"] = units.groupby("paper_doi").cumcount()

    # 对账：组内是否真的只差蛋白
    g = units.groupby(["paper_doi", "sid"], sort=False)
    dup = int((g.size() != g.first_chain.nunique()).sum())
    check("组内无重复蛋白（已按均值合并重复测量）", dup == 0, f"{dup} 组")
    print(f"  [ok ] 组 {g.ngroups} | 单元 {len(units)} | 篇 {units.paper_doi.nunique()}"
          f" | 合并掉的重复测量 {n_merged} 行")
    drop_rec = {
        "hill_min": HILL_MIN,
        "hill_max": HILL_MAX,
        "n_src_rows": int(n_src),
        "n_hill_dropped": int(len(drop_log)),
        "hill_dropped": [
            {"paper_doi": str(r.paper_doi),
             "protein_uniprot_id": str(r.protein_uniprot_id),
             "hill_coeff": float(r.hill)}
            for _, r in drop_log.iterrows()
        ],
        "n_after_hill": int(n_src - len(drop_log)),
        "n_merged_repeats": int(n_merged),
        "n_singleton_dropped": int(n_drop),
    }
    return units, raw, drop_rec


# 对比列：配对表的"每行多出来的三个东西"
PAIR_META = ["protein_a", "protein_b", "y"]


def build_pairs_full(units: pd.DataFrame) -> pd.DataFrame:
    """组内两两配对。两侧相同的数据只存一份。

    一行 = 组内一个无序蛋白对。列为

        protein_a, protein_b, y,
        <两侧相同的列>,                    # 组级/批级条件，一份
        <两侧不同的列>_a, <两侧不同的列>_b   # 蛋白级与目标，各一份

    `y = 1` 表示 A 侧结合更强（`logKb_a > logKb_b`）。

    两侧相同的列是组级条件（纳米颗粒、溶液条件、方法仪器）与论文标识 ——
    组的定义决定了它们在该组内恒定，两侧必然相等，因此只存一份。
    两侧不同的列是蛋白身份、蛋白浓度、目标值与该单元的辅助计数。

    这里**不做**任何特征变换：只按"两侧是否相同"决定存一份还是两份。
    """
    u = units.reset_index(drop=True)
    lab = pd.to_numeric(u["logKb"], errors="coerce").to_numpy()
    pro = u["first_chain"].to_numpy()
    keys = u[["paper_doi", "sid"]].to_numpy()

    # 先用第一组判定哪些列两侧恒等：组内恒定的列在任意配对下两侧都相同。
    # 判据直接取自 GROUP_KEY —— 它是"组内恒定"的权威定义。
    shared = [c for c in u.columns if c in GROUP_KEY or c in ("paper_doi", "sid")]
    per_side = [c for c in u.columns if c not in shared]

    rows = []
    for gidx in pd.MultiIndex.from_frame(u[["paper_doi", "sid"]]).unique():
        mask = (keys[:, 0] == gidx[0]) & (keys[:, 1] == gidx[1])
        idx = np.flatnonzero(mask)
        for i, j in itertools.combinations(idx, 2):
            if pro[i] == pro[j]:
                continue
            if lab[i] == lab[j]:             # NaN 与任何值都不相等 ⇒ 不会被误跳
                continue
            rec = {
                "protein_a": pro[i],
                "protein_b": pro[j],
                "y": int(lab[i] > lab[j]),
            }
            for c in shared:
                rec[c] = u.at[i, c]
            for c in per_side:
                rec[f"{c}_a"] = u.at[i, c]
                rec[f"{c}_b"] = u.at[j, c]
            rows.append(rec)
    out = pd.DataFrame(rows)
    order = (PAIR_META + shared
             + [f"{c}_a" for c in per_side] + [f"{c}_b" for c in per_side])
    return out[order].reset_index(drop=True)


def main() -> None:
    global HILL_MIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="dataset 源目录")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录")
    ap.add_argument("--hill-min", type=float, default=HILL_MIN,
                    help="Hill 系数下界；默认 0（不设），与论文数据一致，见文件头注释")
    a = ap.parse_args()
    HILL_MIN = a.hill_min
    src, out = Path(a.src), Path(a.out)
    if not src.is_dir():
        raise SystemExit(f"源目录不存在：{src}")
    out.mkdir(parents=True, exist_ok=True)

    print("[1/3] 构建单元表")
    units, raw, drop_rec = build_units(src)

    print("[2/3] 组内配对")
    # `build_pairs` 只用来核对"跳过同蛋白 / 并列 / 重复蛋白组"这几个计数，
    # 并断言配对后无重复蛋白组。它产出的 Δ 表**不是**本阶段的 `pairs`：
    # 那份表把组内恒定的列折叠成 `c_*` 单份、把会变的列压成 `d_*` 差值，
    # 已经做过特征变换，属于建模步骤的中间件。本阶段只交付数据集。
    cols = [c for c in CTX_COLS if c in units.columns]
    _chk, st = pp.build_pairs(units, feature_cols=[], context_cols=cols)
    print(f"  [ok ] 对子 {st.n_pairs_canonical} | 跳过同蛋白 {st.n_skipped_same_protein}"
          f" | 跳过并列 {st.n_skipped_tie}")
    check("配对后无重复蛋白组", st.n_groups_with_duplicate_protein == 0,
          str(st.n_groups_with_duplicate_protein))

    # 数据集层面的配对表：一行 = 组内一个蛋白对。
    # 列 = 对比结果 + A 侧一个完整样本行 + B 侧一个完整样本行，
    # 即"样本的特征列原样保留，只是每行多了一个对照蛋白与比较结果"。
    # 条件列在两侧必然相同（组的定义如此），但作为**样本行**仍各存一份。
    pairs = build_pairs_full(units)
    print(f"  [ok ] 配对表 {len(pairs)} 行 × {len(pairs.columns)} 列"
          f"（每侧 {len(units.columns)} 个样本列 + 3 个对比列）")

    print("[3/3] 落盘")
    up, ppath = out / "units.csv", out / "pairs.csv"
    units.to_csv(up, index=False, encoding="utf-8-sig")
    pairs.to_csv(ppath, index=False, encoding="utf-8-sig")
    summary = {
        "n_papers": int(units.paper_doi.nunique()),
        "n_groups": int(units.groupby(["paper_doi", "sid"]).ngroups),
        "n_units": int(len(units)),
        "n_pairs": int(len(pairs)),
        "group_key": GROUP_KEY,
        "context_cols": cols,
        "group_size_hist": (units.groupby(["paper_doi", "sid"]).size()
                            .value_counts().sort_index().astype(int).to_dict()),
        "pair_stats": st.as_dict(),
        "filtering": drop_rec,
        "md5": {p.name: hashlib.md5(p.read_bytes()).hexdigest()
                for p in (up, ppath)},
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  → {up}\n  → {ppath}\n  → {out / 'summary.json'}")
    for k, v in summary.items():
        if k != "md5":
            print(f"     {k}: {v}")


if __name__ == "__main__":
    main()
