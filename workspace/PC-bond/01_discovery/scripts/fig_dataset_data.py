"""数据集章节配图的数据抽取：只读 `00_raw/`，产出 `fig1_dataset/data.json`。

六个面板各取一块数据，全部在本脚本内做一次自校验，数字对不上直接抛错，
避免把错的中间件带到图里。数值列的分布按样本计（291 个样本各出现一次），
与按比较对计的比例不同，两者不得混用。

输出目录与特征工程图同规则：图放在产生该图数据的步骤目录下，故写入
`01_discovery/figures/fig1_dataset/`（`01_discovery` 是统计这批分布特征的步骤）。

用法
----
    python fig_dataset_data.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "00_raw"
OUT_DIR = ROOT / "01_discovery" / "figures" / "fig1_dataset"

# 图内短名：16 个 UniProt 条目里有 4 个是多肽链组合，长标识放不进栏宽
PROTEIN_SHORT = {
    "P01857": "Human IgG",
    "P02671/P02675/P02679": "Human fibrinogen",
    "P02769": "Bovine serum albumin",
    "P00761": "Porcine trypsin",
    "P02787": "Human transferrin",
    "P02768": "Human serum albumin",
    "Q3SZR3": "Bovine \u03b11-acid GP",
    "P69905/P68871": "Human hemoglobin",
    "P00698": "Hen egg lysozyme",
    "P01966/P02070": "Bovine hemoglobin",
    "P12763": "Bovine fetuin-A",
    "P00767": "Bovine chymotrypsin",
    "P00921": "Bovine carbonic anhydrase",
    "P01308": "Human insulin",
    "P02672/P02676/P12799": "Bovine fibrinogen",
    "P68082": "Horse myoglobin",
}

FIELD_LABEL = {
    "np_core": "Core material",
    "np_shape": "Shape",
    "surface_smiles_type": "Coating class",
    "buffer": "Buffer",
}

ITEM_LABEL = {
    "gold": "Gold",
    "iron oxide": "Iron oxide",
    "silver": "Silver",
    "silica": "Silica",
    "sphere": "Sphere",
    "rod": "Rod",
    "triangular prism": "Triangular prism",
    "triangular plates": "Triangular plates",
    "cubic": "Cubic",
    "small_molecule": "Small molecule",
    "monomer": "Monomeric polymer",
    "phosphate buffer": "Phosphate buffer",
    "Tris": "Tris",
    "phosphate buffered saline": "PBS",
    "DPBS (without Ca2+ and Mg2+)": "DPBS",
    "water": "Water",
    "fluorescence_quenching": "Fluorescence quenching",
    "ITC": "ITC",
}


NUMERIC = [
    ("size_tem_lat_nm", "TEM size", "nm"),
    ("size_dls_lat_nm", "DLS size", "nm"),
    ("zeta_np_mv", "Zeta potential", "mV"),
    ("lspr_peak_lat_nm", "LSPR peak", "nm"),
    ("ph", "pH", ""),
    ("temperature", "Temperature", "K"),
    ("protein_conc_mol_l", "Protein concentration", "M"),
    ("incubation_time", "Incubation time", "h"),
]


def num(v) -> float | None:
    v = (v or "").strip()
    if v in ("", "nan", "NaN", "NA", "N/A"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def read(name: str) -> list[dict]:
    with (RAW / name).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    summary = json.loads((RAW / "summary.json").read_text(encoding="utf-8"))
    units = read("units.csv")
    pairs = read("pairs.csv")
    filt = summary["filtering"]

    # ── a 单元账目：497 → 484 → 474 → 291 ──────────────────────────────
    funnel = [
        {"stage": "Source units", "n": filt["n_src_rows"], "delta": 0,
         "reason": "32 papers, manually extracted"},
        {"stage": "Drop Hill > 1.5", "n": filt["n_after_hill"],
         "delta": -filt["n_hill_dropped"], "reason": "apparent constant not in M\u207b\u00b9"},
        {"stage": "Merge repeats", "n": filt["n_after_hill"] - filt["n_merged_repeats"],
         "delta": -filt["n_merged_repeats"], "reason": "same batch, same protein"},
        {"stage": "Drop single-protein batches", "n": len(units),
         "delta": -filt["n_singleton_dropped"], "reason": "nothing to compare within batch"},
    ]
    assert funnel[0]["n"] == 497 and funnel[-1]["n"] == 291, funnel

    # ── b 比较对的目标差值 ─────────────────────────────────────────────
    batch_members: dict[tuple[str, str], dict] = defaultdict(dict)
    for u in units:
        key = (u["paper_doi"], u["sid"])
        batch_members[key][u["protein_uniprot_id"]] = num(u["logKb"])
    size_of = {k: len(v) for k, v in batch_members.items()}
    n_pairs_theory = sum(n * (n - 1) // 2 for n in size_of.values())
    assert len(batch_members) == 101 and n_pairs_theory == 348, (len(batch_members), n_pairs_theory)


    # ── c 类别构成（比较对口径，分母 347）────────────────────────────────
    composition = []
    for col, label in FIELD_LABEL.items():
        cnt = Counter((r[col] or "").strip() for r in pairs)
        cnt.pop("", None)
        items = sorted(
            ({"label": ITEM_LABEL.get(k, k), "n": v} for k, v in cnt.items()),
            key=lambda x: -x["n"],
        )
        recorded = sum(i["n"] for i in items)
        if recorded < len(pairs):
            items.append({"label": "Not recorded", "n": len(pairs) - recorded})
        composition.append({"field": label, "total": len(pairs), "items": items})
        assert sum(i["n"] for i in items) == len(pairs), col

    # ── d 批内 logKb 跨度 ─────────────────────────────────────────────
    batches = []
    for (paper, sid), members in batch_members.items():
        vals = [v for v in members.values() if v is not None]
        if len(vals) < 2:
            continue
        batches.append({
            "paper": paper, "sid": sid, "n": len(vals),
            "min": min(vals), "max": max(vals), "med": st.median(vals),
            "span": max(vals) - min(vals),
        })
    batches.sort(key=lambda b: b["med"])
    span_med = st.median(b["span"] for b in batches)

    # ── e 论文贡献 ──────────────────────────────────────────────────
    paper_units = Counter(u["paper_doi"] for u in units)
    papers = []
    run = 0
    for rank, (doi, n) in enumerate(paper_units.most_common(), start=1):
        run += n
        papers.append({"rank": rank, "doi": doi, "units": n,
                       "share": n / len(units), "cum": run / len(units)})

    # ── f 蛋白质覆盖 ────────────────────────────────────────────────
    p_units = Counter(u["protein_uniprot_id"] for u in units)
    p_papers: dict[str, set] = defaultdict(set)
    for u in units:
        p_papers[u["protein_uniprot_id"]].add(u["paper_doi"])
    proteins = [
        {"short": PROTEIN_SHORT[k], "id": k, "units": v, "n_papers": len(p_papers[k])}
        for k, v in p_units.most_common()
    ]
    assert len(proteins) == 16 and sum(p["units"] for p in proteins) == 291
    assert set(PROTEIN_SHORT) == set(p_units), set(p_units) ^ set(PROTEIN_SHORT)

    # ── f 数值特征的分布与记录率（按样本计，分母 291）────────────────
    numeric = []
    for key, label, unit in NUMERIC:
        vals = [num(u[key]) for u in units]
        vals = [v for v in vals if v is not None]
        numeric.append({
            "key": key, "label": label, "unit": unit,
            "n": len(vals), "recorded": len(vals) / len(units),
            "min": round(min(vals), 6) if vals else None,
            "median": round(st.median(vals), 6) if vals else None,
            "max": round(max(vals), 6) if vals else None,
            "values": vals,
        })
        assert len(vals) <= len(units), key
    assert [x["key"] for x in numeric] == [c[0] for c in NUMERIC]

    logk = [num(u["logKb"]) for u in units]
    logk = [v for v in logk if v is not None]

    data = {
        "meta": {
            "n_papers": len(paper_units),
            "n_units": len(units),
            "n_batches": len(batch_members),
            "n_pairs": len(pairs),
            "n_pairs_theory": n_pairs_theory,
            "n_ties_dropped": n_pairs_theory - len(pairs),
            "n_proteins": len(proteins),
            "logKb_min": round(min(logk), 2),
            "logKb_max": round(max(logk), 2),
            "logKb_median": round(st.median(logk), 2),
            "span_median": round(span_med, 3),
            "source": "00_raw/{summary.json,units.csv,pairs.csv}",
        },
        "funnel": funnel,
        "composition": composition,
        "batches": batches,
        "papers": papers,
        "proteins": proteins,
        "numeric": numeric,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"papers {len(papers)} | units {len(units)} -> batches {len(batch_members)}"
          f" -> pairs {len(pairs)} (theory {n_pairs_theory})")
    print(f"within-batch span median {span_med:.3f} | logKb {min(logk):.2f}-{max(logk):.2f}")
    print("levels per batch:", Counter(size_of.values()))
    print(f"wrote {OUT_DIR / 'data.json'}")


if __name__ == "__main__":
    main()
