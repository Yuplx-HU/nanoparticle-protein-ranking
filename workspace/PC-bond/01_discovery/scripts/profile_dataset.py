"""蛋白轴 Step 1 — 数据发现。

对应 `machine-learning-workflow` 的 `references/step-01-discovery.md`。该文件的五个
子阶段按本轴的实际情况重新分工：

    1.1 类型与缺失概览          → 端点 `preview_table` / `profile_types`
    1.2 缺失模式与可预测性        → 端点 `missingness_matrix`
    1.3 缺失机制（Little's MCAR）→ 本地 `littles_mcar.py`（端点实现有缺陷）
    1.4 数值分布探索            → `plot_distributions.py`（出图）+ 本脚本的 `column_profile.csv`
    1.5 异常值筛查              → `outliers.py`
    Δ 结构（本轴特有）          → 本脚本的 `delta_stats.csv`

## 本轴与通用工作流的三处差别

1. **样本是「对子」，不是独立行。** 一行 = 同组内两个蛋白的比较，`y = 1{logKb_A > logKb_B}`。
   因此缺失与分布既要在单元级看，也要在对级看；标签的平衡性与可辨识度是本轴独有的诊断。
2. **组内除蛋白外全恒定**（见 `00_raw/scripts/build_raw.py`）。于是所有批次条件列（纳米颗粒、缓冲液、
   温度、pH）的组内差 Δ **恒为 0** —— 它们不能作主效应，只能与变化的蛋白量相乘。
   「某列有没有信息」只能在 Δ 上判断，不能在原列的分布上判断。
3. **只有 17 个不同蛋白撑起 272 个单元**，且跨篇复用严重。这是划分阶段最大的泄漏风险，
   所以本步骤要产出蛋白 × 论文的出现矩阵。

本脚本只读 `00_raw/`，**不写任何建模输入**。

用法
----
    python 01_discovery/scripts/profile_dataset.py [--ws <蛋白轴目录>] [--gateway <url>]
"""
from __future__ import annotations
# --- 共享模块在 scripts/lib/，本文件已在子目录中，先把 lib 加入搜索路径
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "lib"))

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protein_pairs as pp                                    # noqa: E402

WS = Path(__file__).resolve().parents[2]

# 非特征的标识/标签列（诊断时排除，避免把标签画进相关图）
IDENT = ["paper_doi", "sid", "unit_index", "kb_m1", "kb", "logKb",
         "protein_uniprot_id", "protein_uid", "first_chain", "protein_name"]
# 文本型条件列（取值是字符串，参与 Δ 无意义）
# v2：`buffer_composition` / `np_synthesis_method` 已从数据集删除；补入
#     `surface_smiles_type` 与 9 个方法/仪器列 —— 它们都是文本，漏列会被
#     当成数值列进入相关图。
TEXTUAL = ["np_core", "np_shape", "surface_modification", "surface_smiles",
           "surface_smiles_type", "buffer",
           "binding_measurement_technique", "binding_calc_model", "quenching_model",
           "thermodynamic_calc_equation", "fluorimeter_instrument",
           "zeta_instrument", "tem_instrument", "uv_vis_instrument",
           "itc_instrument"]
# 蛋白级的量：组内会变，但本阶段还没有真正的蛋白描述符（Step 4 才生成）
# v2：`protein_mw_kda` / `cys_residues` 已从数据集删除。
PROT_LEVEL = ["protein_conc_mol_l"]


def call(gateway: str, ep: str, payload: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(
        f"{gateway}/{ep}", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())
    except urllib.error.HTTPError as e:
        return {"_error": e.read().decode()[:300]}
    except Exception as e:                                    # 网关不在也不该炸整步
        return {"_error": f"{type(e).__name__}: {e}"}


def context_cols_of(d: pd.DataFrame) -> list[str]:
    """批次条件列 = 非标识、非文本、非蛋白级的列。"""
    return [c for c in d.columns
            if c not in IDENT and c not in TEXTUAL and c not in PROT_LEVEL]


def column_profile(d: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """逐列画像：覆盖度、取值数、离散度、跨篇数、组内是否恒定。

    「组内恒定」是本轴的核心判据 —— 恒定的列其 Δ ≡ 0，不能作主效应。
    """
    g = d.groupby(key, sort=False)
    rows = []
    for c in d.columns:
        if c in key:
            continue
        v = pd.to_numeric(d[c], errors="coerce")
        n_ok = int(v.notna().sum())
        gmax = int(g[c].nunique(dropna=True).max())
        rows.append({
            "column": c,
            "dtype": ("numeric" if n_ok else "categorical/text"),
            "n_nonnull": int(d[c].notna().sum()),
            "coverage": round(float(d[c].notna().mean()), 4),
            "n_unique": int(d[c].nunique(dropna=True)),
            "std": float(v.std(ddof=1)) if n_ok > 1 else 0.0,
            "n_papers": int(d.loc[d[c].notna(), "paper_doi"].nunique()),
            "group_const": bool(gmax <= 1),
            "group_nunique_max": gmax,
            "role": ("identifier/label" if c in IDENT
                     else "protein-level" if c in PROT_LEVEL
                     else "context"),
        })
    return (pd.DataFrame(rows)
            .sort_values(["role", "coverage"], ascending=[True, False])
            .reset_index(drop=True))


def group_truth(d: pd.DataFrame) -> pd.DataFrame:
    """组级真值与**可辨识度**。

    通用工作流只看分布与离群；本轴的排序任务还需要知道「正确答案有多确定」：
    顶端间距 `gap_top` 小于测量噪声时，任何模型都不可能稳定挑中最强者。
    """
    out = []
    for (paper, sid), g in d.groupby(pp.GROUP_KEY, sort=False):
        v = pd.to_numeric(g[pp.LABEL_SRC], errors="coerce").sort_values(ascending=False)
        out.append({
            "paper_doi": paper, "sid": sid, "group": f"{paper}|{sid}",
            "n_units": int(len(g)), "n_proteins": int(g[pp.PROTEIN_KEY].nunique()),
            "logKb_min": float(v.min()), "logKb_max": float(v.max()),
            "logKb_span": float(v.max() - v.min()),
            "gap_top": float(v.iloc[0] - v.iloc[1]) if len(v) > 1 else np.nan,
            "gap_bottom": float(v.iloc[-2] - v.iloc[-1]) if len(v) > 1 else np.nan,
            "tie_at_top": int((v == v.max()).sum()) > 1,
            "tie_at_bottom": int((v == v.min()).sum()) > 1,
            "true_top": ";".join(g.loc[pd.to_numeric(g[pp.LABEL_SRC], errors="coerce")
                                       == v.max(), "first_chain"]),
            "true_down": ";".join(g.loc[pd.to_numeric(g[pp.LABEL_SRC], errors="coerce")
                                        == v.min(), "first_chain"]),
        })
    return pd.DataFrame(out)


def protein_incidence(d: pd.DataFrame) -> pd.DataFrame:
    """蛋白 × 论文 出现矩阵 —— 划分阶段的泄漏风险来源。"""
    return (d.groupby([pp.PROTEIN_KEY, "paper_doi"]).size()
            .unstack(fill_value=0).astype(int))


def main() -> int:
    ap = argparse.ArgumentParser(description="蛋白轴 Step 1 发现")
    ap.add_argument("--ws", default=str(WS))
    ap.add_argument("--gateway", default="http://127.0.0.1:8761")
    a = ap.parse_args()
    ws, gw = Path(a.ws), a.gateway

    units_p = ws / "00_raw/units.csv"
    pairs_p = ws / "00_raw/pairs.csv"
    out = ws / "01_discovery"
    out.mkdir(parents=True, exist_ok=True)
    U = pd.read_csv(units_p, encoding="utf-8-sig", low_memory=False)
    P = pd.read_csv(pairs_p, encoding="utf-8-sig", low_memory=False)
    print(f"[discovery] units {U.shape} | pairs {P.shape}")

    # ── 1.1 类型与缺失概览（端点）────────────────────────────────────────
    r = call(gw, "preview_table", {"data_path": str(units_p), "n_preview": 5})
    (out / "preview.json").write_text(json.dumps(r, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"  1.1 preview_table      {'FAIL ' + r.get('_error', '')[:60] if '_error' in r else 'ok'}")

    r = call(gw, "profile_types", {"data_path": str(units_p),
                                   "out_dir": str(out / "figures" / "00_type_bar"),
                                   "plot": True, "formats": "png,pdf,svg"})
    if "_error" not in r:
        (out / "profile.json").write_text(json.dumps(r, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(f"  1.1 profile_types      {'FAIL ' + r.get('_error', '')[:60] if '_error' in r else 'ok'}")

    # ── 1.2 缺失模式与可预测性（端点）────────────────────────────────────
    r = call(gw, "missingness_matrix", {"data_path": str(units_p), "out_dir": str(out),
                                        "compute_predictability": True})
    print(f"  1.2 missingness_matrix {'FAIL ' + r.get('_error', '')[:60] if '_error' in r else 'ok'}")

    # ── 1.3 Little's MCAR（端点有缺陷 ⇒ 本地实现）─────────────────────────
    mcar_p = out / "littles_mcar.json"
    rc = subprocess.run([sys.executable, str(ws / "01_discovery" / "scripts" / "littles_mcar.py"),
                         "--data", str(units_p), "--out", str(mcar_p)],
                        capture_output=True, text=True)
    mcar = json.loads(mcar_p.read_text(encoding="utf-8")) if mcar_p.exists() else {}
    print(f"  1.3 littles_mcar(local) {'ok' if rc.returncode == 0 else 'FAIL ' + rc.stderr[-70:]}"
          + (f"  p={mcar['p_value']:.3g}" if mcar.get("tested") else ""))

    # ── 1.4 逐列画像（本轴：覆盖度 + 组内恒定性）─────────────────────────
    ctx = context_cols_of(U)
    CP = column_profile(U, pp.GROUP_KEY)
    CP.to_csv(out / "column_profile.csv", index=False, encoding="utf-8-sig")
    dead = CP[(CP.role == "context") & (CP.n_nonnull == 0)].column.tolist()
    const = CP[(CP.role == "context") & (CP.n_nonnull > 0)
               & (CP.n_unique <= 1)].column.tolist()
    nonconst = CP[(CP.role == "context") & (~CP.group_const)].column.tolist()
    print(f"  1.4 逐列画像           端点外的列 {len(ctx)}；全空 {len(dead)}；零方差 "
          f"{len(const)}；组内不恒定 {len(nonconst)}")

    # ── Δ 结构（本轴特有）─────────────────────────────────────────────────
    # 本阶段对级表只存 `c_*`（批级恒定、直通），不存 `d_*`（差）。所以这里要分清
    # 三种情况，不能一律记成「Δ = 0」：
    #   no_pair_column —— 构建阶段没进对级表（当前所有列都是这一种）
    #   all_zero       —— 进了对级表但 Δ 恒为 0 ⇒ 只能作交互系数
    #   carrier        —— Δ 非零 ⇒ 可作主效应
    feats = [c for c in U.columns
             if c not in IDENT and c not in TEXTUAL
             and pd.to_numeric(U[c], errors="coerce").notna().any()]
    rows = []
    for c in feats:
        col = f"d_{c}"
        if col not in P.columns:
            rows.append({"column": c, "in_pair_table": False, "delta_n": 0,
                         "delta_nonzero": 0, "delta_nonzero_share": 0.0,
                         "delta_abs_median": 0.0, "is_delta_carrier": False,
                         "verdict": "no_pair_column"})
            continue
        dv = pd.to_numeric(P[col], errors="coerce")
        ok = dv.notna()
        nz = int((dv[ok] != 0).sum())
        rows.append({"column": c, "in_pair_table": True, "delta_n": int(ok.sum()),
                     "delta_nonzero": nz,
                     "delta_nonzero_share": round(nz / len(P), 4) if len(P) else 0.0,
                     "delta_abs_median": float(dv.abs().median()) if ok.any() else 0.0,
                     "is_delta_carrier": bool(nz > 0),
                     "verdict": "carrier" if nz else "all_zero"})
    DS = pd.DataFrame(rows).sort_values(["is_delta_carrier", "delta_nonzero"],
                                        ascending=False)
    DS.to_csv(out / "delta_stats.csv", index=False, encoding="utf-8-sig")

    # ── 1.5 组级真值、蛋白出现矩阵、配对摘要 ─────────────────────────────
    T = group_truth(U)
    T.to_csv(out / "group_truth.csv", index=False, encoding="utf-8-sig")
    INC = protein_incidence(U)
    INC.to_csv(out / "protein_incidence.csv", encoding="utf-8-sig")

    gsz = U.groupby(pp.GROUP_KEY).size()
    summary = {
        "n_units": int(len(U)), "n_groups": int(gsz.shape[0]),
        "n_papers": int(U.paper_doi.nunique()),
        "n_proteins": int(U[pp.PROTEIN_KEY].nunique()),
        "n_pairs": int(len(P)),
        "group_sizes": {str(k): int(v) for k, v in gsz.value_counts().sort_index().items()},
        "units_per_paper": U.paper_doi.value_counts().to_dict(),
        "groups_per_paper": U.groupby("paper_doi").sid.nunique().to_dict(),
        "y_mean": float(P.y.mean()),
        "y_counts": {str(k): int(v) for k, v in P.y.value_counts().sort_index().items()},
        "label": {
            "logKb_min": float(U.logKb.min()), "logKb_max": float(U.logKb.max()),
            "span_median": float(T.logKb_span.median()),
            "span_min": float(T.logKb_span.min()), "span_max": float(T.logKb_span.max()),
            "n_span_below_0p1": int((T.logKb_span < 0.1).sum()),
            "gap_top_median": float(T.gap_top.median()),
            "gap_top_min": float(T.gap_top.min()),
            "n_gap_top_below_0p05": int((T.gap_top < 0.05).sum()),
            "tie_at_top": int(T.tie_at_top.sum()), "tie_at_bottom": int(T.tie_at_bottom.sum()),
        },
        "columns": {"n_context": len(ctx), "dead": dead, "zero_variance": const,
                    "nonconstant_in_group": nonconst},
        "delta": {"n_candidates": len(feats),
                  "n_carriers": int(DS.is_delta_carrier.sum()),
                  "n_all_zero": int((DS.verdict == "all_zero").sum()),
                  "n_no_pair_column": int((DS.verdict == "no_pair_column").sum()),
                  "carriers": sorted(DS[DS.is_delta_carrier].column.tolist()),
                  "all_zero": sorted(DS.loc[DS.verdict == "all_zero", "column"].tolist())},
        "protein_reuse": {
            "n_in_one_paper": int((INC.gt(0).sum(axis=1) == 1).sum()),
            "n_in_two_papers": int((INC.gt(0).sum(axis=1) == 2).sum()),
            "n_in_three_plus": int((INC.gt(0).sum(axis=1) >= 3).sum()),
            "top": INC.gt(0).sum(axis=1).sort_values(ascending=False).head(5).to_dict(),
        },
        "mcar": mcar,
    }
    (out / "pairs_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"  Δ 结构：{len(feats)} 个候选列 → 携带组内信息 {summary['delta']['n_carriers']}"
          f" / 恒为 0 {summary['delta']['n_all_zero']}")
    print(f"  标签：组内跨度中位 {summary['label']['span_median']:.3f}"
          f"（<0.1 的组 {summary['label']['n_span_below_0p1']} 个）；"
          f"顶端间距中位 {summary['label']['gap_top_median']:.3f}"
          f"（<0.05 的组 {summary['label']['n_gap_top_below_0p05']} 个）")
    print(f"  蛋白复用：{summary['protein_reuse']['n_in_three_plus']} 个跨 ≥3 篇")
    print(f"[out] {out}/pairs_summary.json, column_profile.csv, group_truth.csv,"
          f" protein_incidence.csv, delta_stats.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
