"""蛋白轴 Step 4 — 扩展与整合（对应技能的 `step-04-expand-integrate.md`）。

把 Step 3 判为 `expand` 的标识符送到 `feature-generation` 端点算出描述符，
再整合成**对级**建模表（本轴只产出对级表，不产出单元级 integrated.csv）。

扩展是逐行确定的，不含任何跨行统计，因此**在划分之前运行是安全的**。

三条本轴特有的口径
------------------
1. **蛋白描述符要取差。** 一个样本是一个对子，标签是 `logKb_A > logKb_B`，
   所以蛋白侧特征用 `d_x = x(A) − x(B)` —— 交换 A、B 时整体变号，与标签一致。
   直接喂 A、B 两个绝对值的模型无法在交换后保持判断。
2. **表面分子描述符是批次量，只能直通。** 一个批次只用一种包覆层，所以
   A、B 的 `surface_smiles` 相同、取差恒为 0。它们以 `m_x` 原值直通，
   作用与其它批次条件一致（主效应 / 交互），绝不能取差。
3. **扩展键是 `first_chain`，不是 `protein_uniprot_id`。** 后者含 6 个多链组合
   （覆盖 122 行，其中 `'P01857/P01834 '` 还带尾随空格），端点无法解析；
   `first_chain` 的 16 个值恰好覆盖 pairs 引用的全部蛋白（已核对）。
4. **蛋白浓度取 log10 的差，不取原始差。** 浓度跨 4.65 个数量级，原始差
   `a − b` 受绝对量级支配（同一组内标准差中位数 1.2e-5，跨组不可比，与
   log 差的相关仅 0.53）；`log10(a) − log10(b) = log10(a/b)` 是浓度比值，
   跨组可比，也与 Step 3 把该列判为 `construct`（只经 log10 使用）一致。

用法
----
    python 03_expanded/scripts/expand_integrate.py [--ws <目录>] [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
UNIT_KEY = ["paper_doi", "sid", "unit_index"]
# Kyte–Doolittle 疏水性均值与 GRAVY 定义上就是同一个量，端点返回两列。
DUP_ENDPOINT = ("kd_hydrophobicity_mean", "gravy")
# 蛋白浓度：两侧浓度都 >0（实测无 0/负值），故 log10 安全
CONC = "protein_conc_mol_l"


def call(gateway: str, out: Path, endpoint: str, **params):
    req = urllib.request.Request(
        f"{gateway}/{endpoint}", data=json.dumps(params).encode(),
        headers={"Content-Type": "application/json"})
    try:
        res = json.loads(urllib.request.urlopen(req, timeout=1800).read().decode())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{endpoint} 失败：{e.read().decode()[:400]}")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{endpoint}.json").write_text(
        json.dumps({"call": {endpoint: params}, "result": res},
                   ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"  [{endpoint}] ok  n_samples={res.get('n_samples')} "
          f"n_features={res.get('n_features')}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="蛋白轴 Step 4 扩展与整合（对级输出）")
    ap.add_argument("--ws", default=str(WS))
    ap.add_argument("--gateway", default="http://127.0.0.1:8761")
    ap.add_argument("--force", action="store_true", help="忽略缓存，重算描述符")
    a = ap.parse_args()
    ws = Path(a.ws)
    out = ws / "03_expanded"
    out.mkdir(parents=True, exist_ok=True)
    src = ws / "00_raw/units.csv"

    plan = pd.read_csv(ws / "02_screen/feature_plan.csv", encoding="utf-8-sig")
    exp = plan[plan.decision == "expand"]
    methods = sorted(exp.method.unique())
    print(f"[plan] expand 项 {len(exp)} 个，方法 {methods}")

    # 扩展源是单元表的 `first_chain` 与 `surface_smiles`。Step 3 在**配对表**上
    # 判定，所以 expand 里还会出现 A/B 两侧的副本（`first_chain_a/_b`）与
    # 蛋白号副本（`protein_a/_b`）——它们都归结到同一个单元级源列，这里只认源列。
    def base(c: str) -> str:
        return c[:-2] if c.endswith(("_a", "_b")) else c

    # protein_a / protein_b 就是 first_chain_a / first_chain_b 的同值副本
    expand_src = {base(c) for c in exp.column} - {"protein"}
    src_keys = sorted(expand_src & set(pd.read_csv(
        src, encoding="utf-8-sig", nrows=1).columns))
    assert src_keys == ["first_chain", "surface_smiles"], \
        f"扩展源应为 first_chain 与 surface_smiles，实为 {src_keys}"
    print(f"[plan] expand 归结到单元级源列 {src_keys}")

    U = pd.read_csv(src, encoding="utf-8-sig", low_memory=False)
    P = pd.read_csv(ws / "00_raw/pairs.csv", encoding="utf-8-sig", low_memory=False)

    # ── 1) 蛋白端点（48 列）─────────────────────────────────────────
    pf_p = out / "protein/features.csv"
    if a.force or not pf_p.exists():
        call(a.gateway, out, "feat_generate_protein", input_csv=str(src),
             out_dir=str(out / "protein"), uniprot_col="first_chain")
    pf = pd.read_csv(pf_p, encoding="utf-8-sig", low_memory=False)
    prot_new = [c for c in pf.columns if c not in U.columns]
    assert len(pf) == len(U), f"蛋白端点行数变了 {len(pf)} vs {len(U)}"
    for k in UNIT_KEY:
        assert pf[k].equals(U[k]), f"蛋白端点输出与输入在 {k} 上不同序"
    # 口径：描述符只由 first_chain 决定
    for c in prot_new:
        m = pf.groupby("first_chain")[c].nunique(dropna=False).max()
        assert m <= 1, f"{c} 在同一 first_chain 上有 {m} 个值"
    # 去掉与 GRAVY 重复的那一列
    u = pf.drop_duplicates("first_chain")
    assert np.abs(pd.to_numeric(u[DUP_ENDPOINT[1]], errors="coerce")
                  - pd.to_numeric(u[DUP_ENDPOINT[0]], errors="coerce")).max() < 1e-9, \
        f"{DUP_ENDPOINT} 不再是重复对"
    prot_keep = [c for c in prot_new if c != DUP_ENDPOINT[0]]
    print(f"[prot] 端点 {len(prot_new)} 列 ⇒ 去重复 {DUP_ENDPOINT[0]} ⇒ {len(prot_keep)} 列")

    # ── 2) 分子端点（表面化学）──────────────────────────────────────
    mol_dir = out / "molecule"
    mf_p = mol_dir / "features.csv"
    if a.force or not mf_p.exists():
        r = call(a.gateway, out, "feat_generate_molecule", input_csv=str(src),
                 out_dir=str(mol_dir), smiles_col="surface_smiles")
        print(f"[mol ] 丢弃 SMILES {len(r.get('dropped_molecule_smiles') or [])} 个")
    mf = pd.read_csv(mf_p, encoding="utf-8-sig", low_memory=False)
    mol_new = [c for c in mf.columns if c not in U.columns]
    assert len(mf) == len(U), f"分子端点行数变了 {len(mf)} vs {len(U)}"
    for k in UNIT_KEY:
        assert mf[k].equals(U[k]), f"分子端点输出与输入在 {k} 上不同序"
    uniq = mf[mol_new].nunique(dropna=False)
    zero_var = sorted(uniq[uniq <= 1].index)
    mol_keep = [c for c in mol_new if c not in set(zero_var)]
    print(f"[mol ] 端点 {len(mol_new)} 列 ⇒ 剔零方差 {len(zero_var)} 列 ⇒ {len(mol_keep)} 列")
    for c in mol_keep:
        assert int(mf.groupby("surface_smiles")[c].nunique(dropna=False).max()) <= 1, \
            f"{c} 在同一 surface_smiles 上有多个值"

    # ── 3) 把描述符贴到单元上，再按两侧的 unit_index 贴到对子上 ───────
    # 配对表里 `unit_index_a` / `unit_index_b` 是两侧各自在所属批次内的行号，
    # 配合共享的 `paper_doi` + `sid` 才能唯一定位一个单元。
    U = U.copy()
    U["uid"] = (U.paper_doi.astype(str) + "|" + U.sid.astype(str)
                + "#" + U.unit_index.astype(str))
    desc = pd.DataFrame({"uid": U.uid.to_numpy()})
    for c in prot_keep:
        desc["p_" + c] = pd.to_numeric(pf[c], errors="coerce").to_numpy()
    for c in mol_keep:
        desc["m_" + c] = pd.to_numeric(mf[c], errors="coerce").to_numpy()
    assert desc.uid.is_unique, "单元 uid 不唯一"

    idx = desc.set_index("uid")

    def side_uid(suf: str) -> pd.Series:
        return (P.paper_doi.astype(str) + "|" + P.sid.astype(str)
                + "#" + P["unit_index_" + suf].astype(str))

    uid_a, uid_b = side_uid("a"), side_uid("b")
    missing = (set(uid_a) | set(uid_b)) - set(idx.index)
    assert not missing, f"pairs 引用了 {len(missing)} 个单元表里没有的 uid"

    A = idx.loc[uid_a].reset_index(drop=True)
    B = idx.loc[uid_b].reset_index(drop=True)

    # ── 4) 组装对级表 ───────────────────────────────────────────────
    # 新 pairs 无 `group` / `unit_a` / `unit_b`：批次键由 paper_doi + sid 组合，
    # 两侧行号用 unit_index_a/_b 表示。
    T = P[["paper_doi", "sid", "unit_index_a", "unit_index_b",
           "protein_a", "protein_b", "y"]].copy()
    T["group"] = T.paper_doi.astype(str) + "|" + T.sid.astype(str)

    # 逐列 T[c] = ... 会反复复制整个 DataFrame（pandas 的碎片化告警），
    # 所以先攒成 dict，最后一次性 concat。
    blocks: dict[str, np.ndarray] = {}

    # 4a) 蛋白描述符：取差（交换 A/B 时变号，与标签口径一致）
    dcols = []
    for c in prot_keep:
        name = "d_" + c
        blocks[name] = A["p_" + c].to_numpy() - B["p_" + c].to_numpy()
        dcols.append(name)
    # 蛋白浓度：**取 log10 的差**，不取原始差（详见模块文档第 4 条）。
    # log10(A) − log10(B) = log10(A/B) 才是跨批次可比的浓度比值。
    conc_a = pd.to_numeric(P["protein_conc_mol_l_a"], errors="coerce").to_numpy()
    conc_b = pd.to_numeric(P["protein_conc_mol_l_b"], errors="coerce").to_numpy()
    assert np.all((conc_a[~np.isnan(conc_a)] > 0)) and \
           np.all((conc_b[~np.isnan(conc_b)] > 0)), "浓度存在 ≤0 值，log10 会产生 NaN"
    blocks["protein_conc_mol_l_a_log10"] = np.log10(conc_a)
    blocks["protein_conc_mol_l_b_log10"] = np.log10(conc_b)
    blocks["d_protein_conc_log10"] = (blocks["protein_conc_mol_l_a_log10"]
                                      - blocks["protein_conc_mol_l_b_log10"])
    dcols.append("d_protein_conc_log10")
    # 原始浓度值仍保留两份（用户 2026-10-23 要求）：取差值的同时不丢失量值本身。
    blocks["protein_conc_mol_l_a"] = conc_a
    blocks["protein_conc_mol_l_b"] = conc_b

    # 4b) 表面分子描述符：批次量，A/B 相同，只能直通（取差恒为 0）
    mcols = []
    for c in mol_keep:
        name = "m_" + c
        v = A["m_" + c].to_numpy()
        assert np.allclose(v, B["m_" + c].to_numpy(), equal_nan=True), \
            f"{c} 在对子内 A、B 不同 —— 表面描述符应组内恒定"
        blocks[name] = v
        mcols.append(name)

    # 4c) 保留的批次条件列直通。
    #     新 pairs 把组级条件列**只存一份**（不再有 `c_*` 前缀的对级副本），
    #     所以这里直接取 Step 3 判为 `keep` 的共享列。
    kept = set(plan[plan.decision == "keep"].column)
    per_side = ("_a", "_b")
    ccols = [c for c in P.columns
             if c in kept and not c.endswith(per_side)
             and c not in ("paper_doi", "sid", "y")]
    for c in ccols:
        blocks[c] = P[c].to_numpy()
    print(f"[ctx ] 条件列直通 {len(ccols)} 个（Step 3 判 keep 的共享列）")

    # 4d) Step 3 判 keep 的**逐侧**列（如蛋白名以外的样本级量）：A、B 各留一份，
    #     并给出差值。当前数据里这类列只有蛋白浓度，已由 4a 以 log10 处理，
    #     故此处为空；保留代码路径以便后续加入新的逐侧量。
    side_keep = [c for c in P.columns
                 if c in kept and c.endswith(per_side)]
    if side_keep:
        print(f"[ctx ] 逐侧 keep 列 {side_keep}（未处理，需人工确认）")

    T = pd.concat([T, pd.DataFrame(blocks, index=T.index)], axis=1)

    T.to_csv(out / "pairs_features.csv", index=False, encoding="utf-8-sig",
             lineterminator="\n")

    # ── 5) 报告 ─────────────────────────────────────────────────────
    summary = {
        "n_pairs": int(len(T)),
        "n_protein_desc_diffed": len(dcols) - 1,
        "concentration_transform": "log10 difference (log10(a) - log10(b) = log10(a/b))",
        "n_molecule_desc_passthrough": len(mcols),
        "n_context_passthrough": len(ccols),
        "n_columns_total": int(T.shape[1]),
        "dropped_duplicate": DUP_ENDPOINT[0],
        "zero_variance_molecule_dropped": zero_var,
        "leak_columns_absent": sorted(
            c for c in ("kb_m1", "kb", "logKb") if c not in T.columns) or [],
        "y_mean": float(T.y.mean()),
    }
    (out / "pairs_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[out] {out}/pairs_features.csv  {T.shape}")
    for k, v in summary.items():
        if k not in ("zero_variance_molecule_dropped",):
            print(f"    {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
