"""特征工程图的数据准备：把各子图需要的数字一次性抽成 `data.json`。

本脚本只读中间文件，不做任何绘图，也不改任何上游产物。产物供
`plot_feature_panels.py` 逐面板绘图使用。

口径
----
主档取 `05_selected/c16`（正文与结果章使用的 16 个特征），四档
（c08 / c12 / c16 / c20）各自的入选清单同时读入，用于表达档位嵌套与
「首次进入哪一档」。

数据来源
--------
    00_raw/pairs.csv                                 比较对表的列名，漏斗起点 47 列
    02_screen/construct_spec.json                    构造规则
    04_split/pair_key_strict/set_3/train.csv         外层训练集 264 行
    05_selected/<cond>/pair_key_strict/set_3/
        selected.json                                各档入选清单
        consensus_ranking.csv                        c16 档全候选的票数与名次

判定口径
--------
* 缺失率在**外层训练集 264 行**上逐列计算，空串与 `nan` 都算缺失。
* 高缺失判据 `rate > 0.60`；常量判据：剔掉高缺失列后，非缺失值唯一数 ≤ 1。
* 入选判据直接取 `consensus_ranking.csv` 的 `selected` 列，不重算规则。

用法
----
    python fig_features_data.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))
from fold_transform import FoldTransform          # noqa: E402

FIG_DIR = ROOT / "05_selected" / "figures"
SPLIT_TRAIN = ROOT / "04_split/pair_key_strict/set_3/train.csv"
SEL_ROOT = ROOT / "05_selected"
SPEC = ROOT / "02_screen/construct_spec.json"

TIERS = ["c08", "c12", "c16", "c20"]
MAIN = "c16"

ID_COLS = {"paper_doi", "sid", "unit_index_a", "unit_index_b",
           "protein_a", "protein_b", "y", "group"}
IDENTITY = ["paper_doi", "sid", "group", "unit_index_a", "unit_index_b",
            "protein_a", "protein_b"]
TARGET = "y"
MISSING_CUT = 0.60

# 16 个入选特征的物理归类。归类是语义判断，不是可计算量，故在此显式声明。
FAMILY: dict[str, str] = {}
for _f in ("d_instability_index", "d_kd_hydrophobicity_std",
           "d_molar_extinction_oxidized", "d_molar_extinction_reduced",
           "d_percent_A", "d_percent_P", "d_percent_S", "d_percent_T",
           "d_sequence_length"):
    FAMILY[_f] = "Protein physicochemistry"
for _f in ("helix_ratio_x_zeta_np_mv", "hydrophobic_pct_x_coating_logp",
           "molecular_weight_x_size_tem_lat_nm", "net_charge_x_coating_tpsa"):
    FAMILY[_f] = "Protein\u2013nanoparticle interaction"
for _f in ("size_dls_lat_nm", "size_dls_lat_nm_log"):
    FAMILY[_f] = "Hydrodynamic size"
FAMILY["protein_conc_mol_l_b_log10"] = "Protein concentration"

FAMILY_ORDER = ["Protein physicochemistry", "Protein\u2013nanoparticle interaction",
                "Hydrodynamic size", "Protein concentration"]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def is_missing(v: str) -> bool:
    return v == "" or v.lower() in ("nan", "na", "none")


def classify_new_column(col: str, kept: set[str]) -> str:
    """把构造列归到五类构造操作之一。"""
    if col in kept:
        return "carried over"
    if "_x_" in col:
        return "Pairwise interaction"
    if col.startswith(("np_core_", "buffer_", "np_shape_")):
        return "One-hot encoding"
    if col.startswith("gauss_"):
        return "Gaussian kernel"
    if col.endswith("^2") or col.startswith("_poly_") or " " in col:
        return "Polynomial (2nd order)"
    if col.endswith("_log"):
        return "Log transform"
    return "Other"


def num(v: str):
    v = (v or "").strip()
    if v == "" or v.lower() == "nan":
        return None
    return float(v)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    rows = read_csv(SPLIT_TRAIN)
    n_row = len(rows)
    pair_table = header(ROOT / "00_raw/pairs.csv")
    pair_cols = header(SPLIT_TRAIN)
    feat_cols = [c for c in pair_cols if c not in ID_COLS]

    # ── 缺失率与常量列（只在外层训练集上判断）────────────────────────
    miss = {c: sum(1 for r in rows if is_missing(r[c])) / n_row for c in feat_cols}
    dropped_missing = {c for c, v in miss.items() if v > MISSING_CUT}
    after_missing = [c for c in feat_cols if c not in dropped_missing]
    const_cols: dict[str, str] = {}
    for c in after_missing:
        vals = {r[c] for r in rows if not is_missing(r[c])}
        if len(vals) <= 1:
            const_cols[c] = (sorted(vals)[0] if vals else "")
    kept = [c for c in after_missing if c not in const_cols]

    # ── 构造后的列（同一折变换，在完整训练集上 fit 一次）──────────────
    tr = pd.read_csv(SPLIT_TRAIN, encoding="utf-8-sig", low_memory=False)
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    ft = FoldTransform()
    built = ft.fit_transform_train(tr[IDENTITY + kept + [TARGET]], spec)
    con_cols = [c for c in built.columns if c not in ID_COLS]
    numeric_cols = [c for c in con_cols if pd.api.types.is_numeric_dtype(built[c])]
    new_cols = [c for c in con_cols if c not in set(kept)]
    con_kind: dict[str, int] = {}
    for c in new_cols:
        k = classify_new_column(c, set(kept))
        con_kind[k] = con_kind.get(k, 0) + 1

    # ── 四档入选清单 ──────────────────────────────────────────────────
    tiers: dict[str, dict] = {}
    for cond in TIERS:
        d = json.loads((SEL_ROOT / cond / "pair_key_strict" / "set_3"
                        / "selected.json").read_text(encoding="utf-8"))
        tiers[cond] = {"params": d["params"], "n_selected": d["n_selected"],
                       "n_hit": d["n_hit_before_cap"],
                       "selected": sorted(d["selected"])}
    sel_meta = json.loads((SEL_ROOT / MAIN / "pair_key_strict" / "set_3"
                           / "selected.json").read_text(encoding="utf-8"))
    selected = set(sel_meta["selected"])

    # 首次进入的档位：档位严格嵌套，取包含该特征的最小档
    first_tier: dict[str, str] = {}
    for f in selected:
        for cond in TIERS:
            if f in set(tiers[cond]["selected"]):
                first_tier[f] = cond
                break

    # ── 漏斗 ──────────────────────────────────────────────────────────
    # 起点是数据集章所述的比较对表（47 列）。结论端点为 16 个特征。
    pt, pc = set(pair_table), set(pair_cols)
    n_added = len((pc - pt) - {"group"})
    n_removed = len(pt - pc)
    n_unscored = len(con_cols) - len(numeric_cols)
    funnel = [
        {"stage": "Pair table", "n": len(pair_table),
         "note": "00_raw/pairs.csv"},
        {"stage": "Pair-level matrix", "n": len(pair_cols),
         "note": f"+ {n_added} descriptors, \u2212 {n_removed} target and identity columns"},
        {"stage": "Biological features", "n": len(feat_cols),
         "note": "drop 8 identity, group and target columns"},
        {"stage": "After missingness filter", "n": len(after_missing),
         "note": f"drop {len(dropped_missing)} columns > {MISSING_CUT:.0%} missing"},
        {"stage": "After constant filter", "n": len(kept),
         "note": f"drop {len(const_cols)} single-valued columns"},
        {"stage": "Candidate pool", "n": len(con_cols),
         "note": f"+ {len(new_cols)} constructed features"},
        {"stage": "Ranked by screeners", "n": len(numeric_cols),
         "note": f"{n_unscored} categorical columns carry no rank"},
        {"stage": "Selected subset", "n": len(selected),
         "note": f"consensus, {tiers[MAIN]['params']}"},
    ]

    # ── c16 档共识明细 ────────────────────────────────────────────────
    kept_set = set(kept)
    cons = read_csv(SEL_ROOT / MAIN / "pair_key_strict" / "set_3"
                    / "consensus_ranking.csv")
    ranks = []
    for r in cons:
        name = r[""]
        rec = {"feature": name,
               "votes": int(r["topk_votes"]),
               "mean_rank": num(r["mean_rank"]),
               "selected": r["selected"] == "True",
               "origin": "Carried over" if name in kept_set else "Engineered",
               "kind": "carried over" if name in kept_set
                       else classify_new_column(name, kept_set),
               "ranks": {"Lasso": num(r["rank_lasso"]),
                         "SVM-RFE": num(r["rank_svm_rfe"]),
                         "Random forest": num(r["rank_rf"]),
                         "XGBoost": num(r["rank_xgboost"])}}
        if rec["selected"]:
            rec["family"] = FAMILY.get(name, "Unassigned")
            rec["first_tier"] = first_tier.get(name)
        ranks.append(rec)

    fam_count = {f: 0 for f in FAMILY_ORDER}
    for r in ranks:
        if r.get("family") in fam_count:
            fam_count[r["family"]] += 1

    sel_rows = [r for r in ranks if r["selected"]]
    n_carried = sum(1 for r in sel_rows if r["origin"] == "Carried over")
    n_engineered = len(sel_rows) - n_carried

    payload = {
        "meta": {
            "n_rows_train": n_row,
            "n_pair_table_columns": len(pair_table),
            "n_matrix_columns": len(pair_cols),
            "n_added_before_matrix": n_added,
            "n_removed_before_matrix": n_removed,
            "n_identifier_columns": len(ID_COLS),
            "missing_cut": MISSING_CUT,
            "constant_rule": "non-missing unique values <= 1",
            "n_spec_rules": len(spec),
            "transform_kept": len(kept),
            "transform_constructed": len(con_cols),
            "n_numeric_ranked": len(numeric_cols),
            "n_unscored_categorical": n_unscored,
            "n_selected": len(selected),
            "n_selected_carried": n_carried,
            "n_selected_engineered": n_engineered,
            "main_tier": MAIN,
        },
        "tiers": tiers,
        "tier_order": TIERS,
        "funnel": funnel,
        "missing": [{"col": c, "rate": miss[c],
                     "dropped": c in dropped_missing,
                     "constant": c in const_cols,
                     "selected": c in selected}
                    for c in sorted(feat_cols, key=lambda x: -miss[x])],
        "construct": con_kind,
        "constant_columns": const_cols,
        "dropped_missing_columns": sorted(dropped_missing),
        "consensus": ranks,
        "families": fam_count,
        "family_order": FAMILY_ORDER,
    }

    out = FIG_DIR / "data.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── 自检：与上游计数逐项对账，不一致直接失败 ──────────────────────
    checks = [
        ("pair table columns", len(pair_table), 47),
        ("matrix columns", len(pair_cols), 124),
        ("added before matrix", n_added, 93),
        ("removed before matrix", n_removed, 17),
        ("features after identifier drop", len(feat_cols), 116),
        ("after missingness filter", len(after_missing), 114),
        ("after constant filter", len(kept), 105),
        ("constructed pool", len(con_cols), 152),
        ("constructed, ranked numerically", len(numeric_cols), 144),
        ("new constructed columns", len(new_cols), 47),
        ("selected", len(selected), 16),
        ("constant dropped", len(const_cols), 9),
        ("missing dropped", len(dropped_missing), 2),
        # 11 个来自 105 个保留列（含上游已取对数的 protein_conc_mol_l_b_log10），
        # 5 个由本步构造：4 个乘积、1 个对数。
        ("selected, carried over", n_carried, 11),
        ("selected, engineered", n_engineered, 5),
        ("unscored categorical", n_unscored, 8),
    ]
    bad = [(k, a, b) for k, a, b in checks if a != b]
    for k, a, b in checks:
        print(f"  {k:32s} {a:4d}  expect {b:4d}  {'ok' if a == b else 'MISMATCH'}")
    if bad:
        raise SystemExit(f"对账失败：{bad}")
    print(f"\n写出 {out}")


if __name__ == "__main__":
    main()
