"""蛋白轴 Step 1.5 胶水脚本：异常值筛查（本地只读，无端点）。

工作流 Step 1.5 没有专属端点，是一个本地统计通道：

  数值列  ——  算 median / IQR / mean / std，标记
               * 稳健离群：|x − median| > 1.5 × IQR
               * 高斯离群：|x − mean|  > 3 × σ
  字符串列 —— 复用 profile_types 的 string_value_distribution，
               抓非法标签（None、杂符号、越界 token）

产出 `01_discovery/outliers.csv`，列为
`column, dtype, n_total, n_iqr_outliers, n_3sigma_outliers, example_values`。

**只报告，不改动**：不移动、不改名、不删除任何单元。

用法
----
    python 01_discovery/scripts/outliers.py [--ws <蛋白轴目录>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
IDENT = ["paper_doi", "sid", "unit_index", "n_group", "logKb",
         "protein_uid", "first_chain", "protein_name"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 1.5 异常值筛查")
    ap.add_argument("--ws", default=str(WS))
    a = ap.parse_args()
    ws = Path(a.ws)
    src = ws / "00_raw/axis_dataset.csv"
    out = ws / "01_discovery"

    A = pd.read_csv(src, encoding="utf-8-sig", low_memory=False)
    # 路由依据用 profile_types 自己的类型判定（而不是 to_numeric 成不成功）：
    # 后者会让 np_core / buffer 这类纯字符串列走数值通道、被误标成 numeric 且报 0 离群。
    kind_of: dict[str, str] = {}
    prof_p = out / "profile.json"
    if prof_p.exists():
        prof = json.loads(prof_p.read_text(encoding="utf-8"))
        kind_of = {x["name"]: x.get("inferred_kind", "") for x in prof.get("columns", [])}
    else:
        print("[warn] 缺 profile.json，退回按 dtype 猜测；请先跑 profile_dataset.py")

    def is_numeric_col(c: str) -> bool:
        k = kind_of.get(c)
        if k:
            return k in ("numeric", "mixed")
        return pd.api.types.is_numeric_dtype(A[c])

    num_cols = [c for c in A.columns if c not in IDENT and is_numeric_col(c)]
    txt_cols = [c for c in A.columns if c not in IDENT and c not in num_cols]
    rows = []
    for c in num_cols:
        s = pd.to_numeric(A[c], errors="coerce")
        v = s.dropna()
        if v.empty:
            rows.append({"column": c, "dtype": "numeric", "n_total": len(A),
                         "n_iqr_outliers": 0, "n_3sigma_outliers": 0,
                         "example_values": ""})
            continue
        q1, q3 = v.quantile(.25), v.quantile(.75)
        iqr = q3 - q1
        med, mu, sd = v.median(), v.mean(), v.std(ddof=1)
        iqr_mask = (v - med).abs() > 1.5 * iqr if iqr > 0 else v.notna() & False
        sig_mask = (v - mu).abs() > 3 * sd if sd and np.isfinite(sd) else v.notna() & False
        ex = sorted(set(np.round(v[iqr_mask | sig_mask], 4).tolist()))[:5]
        rows.append({"column": c, "dtype": "numeric", "n_total": len(A),
                     "n_iqr_outliers": int(iqr_mask.sum()),
                     "n_3sigma_outliers": int(sig_mask.sum()),
                     "example_values": "; ".join(str(x) for x in ex)})
    # 字符串 / empty 列：非法标签检查（空白串是缺失编码，不算非法标签）
    kind_map = {x["name"]: x for x in
                (json.loads(prof_p.read_text(encoding="utf-8")).get("columns", [])
                 if prof_p.exists() else [])}
    for c in txt_cols:
        sd = (kind_map.get(c, {}).get("string_value_distribution") or {})
        illegal = {k: v for k, v in sd.items() if k.strip() != "" and k != "nan"}
        rows.append({"column": c,
                     "dtype": kind_of.get(c, "string"),
                     "n_total": len(A),
                     "n_iqr_outliers": 0, "n_3sigma_outliers": 0,
                     "example_values": "; ".join(
                         f"{k}({v})" for k, v in
                         sorted(illegal.items(), key=lambda t: -t[1])[:5])})
    R = pd.DataFrame(rows, columns=["column", "dtype", "n_total", "n_iqr_outliers",
                                    "n_3sigma_outliers", "example_values"])
    dst = out / "outliers.csv"
    R.to_csv(dst, index=False, encoding="utf-8-sig")
    print(f"[outliers] {dst}")
    print(R.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
