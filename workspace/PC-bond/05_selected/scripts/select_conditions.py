"""按多个共识条件在**完整训练集**上筛选特征，供多种特征配置的对照训练。

与 `select_generic.py` 的关系
--------------------------------
流程、口径、落盘格式完全沿用 03，只有两点不同：

1. 一次跑**多个共识条件**（默认 4 个，特征数 8/10/12/16 各一档），
   每个条件落到独立目录，互不覆盖；
2. 支持三套泛化划分（蛋白 `pair_key_strict` / 批次 `batch_cv` / 来源 `source_cv`），
   其中蛋白泛化只有一个 set，其五折由 `split_protein_folds.py` 补齐。

两者共同的铁律（不要改）：**特征只在完整训练集（outer_train）上筛一次，五折共用
同一份特征清单**，折内不重选；变换器（插补 + 构造）只在 outer_train 上 fit，
各折只做 transform，测试集全程不参与任何 fit。

额外产物
--------
`fold_1/X_test_mirror_selected[_noimp].csv` —— 外层测试集的**逆位**矩阵
（a/b 位置互换、`d_*` 列取反）。净得分排序需要同一对在原方向与逆方向各一次推理，
这份矩阵让训练脚本不必再碰原始表。

产物结构
--------
    05_selected/<cond>/<split>/<set>/selected.json
    05_selected/<cond>/<split>/<set>/folds.json
    05_selected/<cond>/<split>/<set>/fold_k/X_{train,val,test}_selected[_noimp].csv
    05_selected/<cond>/<split>/<set>/fold_1/X_test_mirror_selected[_noimp].csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "lib"))
sys.path.insert(0, str(WS / "05_selected" / "scripts"))

_spec = importlib.util.spec_from_file_location(
    "selgen", WS / "05_selected" / "scripts" / "select_generic.py")
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)

SPEC = json.loads((WS / "02_screen" / "construct_spec.json").read_text(encoding="utf-8"))
IDENTITY = g.IDENTITY
TARGET = g.TARGET
OUT = WS / "05_selected"

# 四个共识条件，逐级放宽（票数 3→2、窗口 20→25、平均名次门槛 8→25），
# 保证特征数单调递增。参数含义见 03_select_generic.consensus：
# (top_k, votes, mean_rank_max, max_features)
# ★ 票数不能上 4：4 个筛选器全部进前 8 时几乎选不出东西（实测每套只剩 0~3 个），
#   那样四档就退化成"两个能用的 + 两个空跑"。
# ★ 也不要只改 max_features 做截断：那样四档只是同一排序的前 k 名，特征组合互为
#   子集，衡量不出"不同共识选出不同组合"。这里连 votes / mean_rank_max 一起动。
CONDS = {
    "c08": (20, 3, 8, 8),      # 最严：3 票 + 平均名次 ≤8
    "c12": (20, 3, 15, 12),    # 论文主口径（批次/来源泛化即此档）
    "c16": (25, 2, 20, 16),    # 松：2 票 + 窗口 25
    "c20": (25, 2, 25, 20),    # 最松：2 票 + 平均名次 ≤25，对齐论文蛋白泛化的 18~20 档
}


def mirror_raw(df: pd.DataFrame) -> pd.DataFrame:
    """翻转比较对：位置列 a/b 互换、`d_` 列取反、`y` 同步取反。

    必须在**原始列**上做，不能对构造后的特征矩阵做 —— 形如
    `molecular_weight_x_size_tem_lat_nm` 的乘积项无法逐列镜像。
    """
    out = df.copy()
    pat = re.compile(r"^(.*)_([ab])(_log10)?$")
    groups: dict[tuple[str, str], dict[str, str]] = {}
    for c in df.columns:
        m = pat.match(c)
        if m:
            groups.setdefault((m.group(1), m.group(3) or ""), {})[m.group(2)] = c
    for v in groups.values():
        if "a" in v and "b" in v:
            out[v["a"]], out[v["b"]] = df[v["b"]].to_numpy(), df[v["a"]].to_numpy()
    for c in df.columns:
        if c.startswith("d_"):
            out[c] = -df[c].to_numpy()
    if TARGET in df.columns:
        out[TARGET] = 1 - df[TARGET].to_numpy()
    return out


def sets_of(split: str) -> list[Path]:
    root = WS / "04_split" / split
    assert root.is_dir(), f"{root} 不存在"
    return sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("set_"))


def outer_of(split: str, s: Path) -> pd.DataFrame:
    """完整训练集。蛋白泛化没有 fold 目录，outer_train 就是 train.csv 本身。"""
    if split == "pair_key_strict":
        return pd.read_csv(s / "train.csv", encoding="utf-8-sig", low_memory=False)
    d1 = s / "fold_1"
    tr = pd.read_csv(d1 / "train.csv", encoding="utf-8-sig", low_memory=False)
    va = pd.read_csv(d1 / "val.csv", encoding="utf-8-sig", low_memory=False)
    return (pd.concat([tr, va], ignore_index=True)
            .drop_duplicates(subset=IDENTITY).reset_index(drop=True))


def run_set(split: str, s: Path, conds: dict[str, tuple]) -> dict:
    tr = outer_of(split, s)
    te = pd.read_csv(s / "fold_1" / "test.csv", encoding="utf-8-sig", low_memory=False)
    print(f"\n══ {split}/{s.name} ══ outer_train {len(tr)} / test {len(te)}")

    cand = [c for c in tr.columns if c not in IDENTITY and c != TARGET]
    miss = tr[cand].isna().mean()
    dropped = miss[miss > g.MAX_MISSING]
    const = [c for c in cand if tr[c].dropna().nunique() <= 1]
    kept = [c for c in cand if c not in set(dropped.index) | set(const)]
    cols = IDENTITY + kept + [TARGET]
    print(f"  候选 {len(cand)} → 缺失丢 {len(dropped)}、常量丢 {len(const)} → {len(kept)}")

    ft = g.FoldTransform()
    tr_imp = ft.fit_transform_train(tr[cols], SPEC)
    feats_all = [c for c in tr_imp.columns
                 if c not in IDENTITY and c != TARGET
                 and pd.api.types.is_numeric_dtype(tr_imp[c])]
    X = tr_imp[feats_all].to_numpy(float)
    y = tr_imp[TARGET].to_numpy(int)
    Xs = StandardScaler().fit_transform(X)
    ranks = {name: fn(Xs, y) for name, fn in g.RANKERS.items()}
    print(f"  构造后 {len(feats_all)} 个数值特征 | 四筛选器排名完成")

    ft_noimp = g.FoldTransform()
    ft_noimp.no_impute = True
    ft_noimp.fit(tr[cols], SPEC)

    te_m = mirror_raw(te)
    # 冻结算完后一次性 transform，各条件共用（避免重复变换 4 次）
    cache = {}
    for k in range(1, 6):
        d = s / f"fold_{k}"
        for n in ("train", "val", "test"):
            cache[(k, n)] = pd.read_csv(d / f"{n}.csv", encoding="utf-8-sig",
                                        low_memory=False)[cols]
    T = {key: ft.transform(v) for key, v in cache.items()}
    Tn = {key: ft_noimp.transform(v) for key, v in cache.items()}
    T_m, Tn_m = ft.transform(te_m[cols]), ft_noimp.transform(te_m[cols])

    out = {}
    for cname, prm in conds.items():
        C = g.consensus(ranks, feats_all, *prm)
        sel = sorted(C.index[C.selected])
        sout = OUT / cname / split / s.name
        sout.mkdir(parents=True, exist_ok=True)
        print(f"  [{cname}] 规则{prm} → {len(sel)} 个特征")

        for k in range(1, 6):
            fd = sout / f"fold_{k}"
            fd.mkdir(parents=True, exist_ok=True)
            for n in ("train", "val", "test"):
                T[(k, n)][sel + [TARGET]].to_csv(
                    fd / f"X_{n}_selected.csv", index=False, encoding="utf-8-sig")
                Tn[(k, n)][sel + [TARGET]].to_csv(
                    fd / f"X_{n}_selected_noimp.csv", index=False, encoding="utf-8-sig")
        # 逆位矩阵：外层 test 在 5 折中相同，只放 fold_1
        T_m[sel + [TARGET]].to_csv(sout / "fold_1" / "X_test_mirror_selected.csv",
                                   index=False, encoding="utf-8-sig")
        Tn_m[sel + [TARGET]].to_csv(sout / "fold_1" / "X_test_mirror_selected_noimp.csv",
                                    index=False, encoding="utf-8-sig")

        (sout / "selected.json").write_text(json.dumps({
            "split": split, "set": s.name, "cond": cname,
            "params": {"top_k": prm[0], "votes": prm[1],
                       "mean_rank_max": prm[2], "max_features": prm[3]},
            "n_outer_train": int(len(tr)), "n_candidates": len(cand),
            "n_features_constructed": len(feats_all),
            "n_hit_before_cap": int(C.attrs["n_hit"]),
            "n_selected": len(sel), "selected": sel,
            "note": ("特征在完整训练集 outer_train 上筛一次，五折共用同一清单；"
                     "折内不重选特征；变换器在 outer_train 上 fit，测试集不参与"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        out[cname] = {"n_selected": len(sel), "selected": sel}

    # folds.json：折定义（训练脚本与汇总脚本要读）
    folds = [{"fold": k,
              "n_train": int(len(cache[(k, "train")])),
              "n_val": int(len(cache[(k, "val")])),
              "n_test": int(len(cache[(k, "test")]))} for k in range(1, 6)]
    for cname in conds:
        (OUT / cname / split / s.name / "folds.json").write_text(
            json.dumps({"split": split, "set": s.name, "cond": cname,
                        "outer_train_rows": int(len(tr)),
                        "outer_test_rows": int(len(te)),
                        "folds": folds}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="多共识条件下的特征筛选（完整训练集筛一次）")
    ap.add_argument("--split", default="pair_key_strict,batch_cv,source_cv")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--only", default=None, help="只跑某一套，如 set_1")
    a = ap.parse_args()

    conds = {c: CONDS[c] for c in a.conds.split(",") if c in CONDS}
    assert conds, f"没有可用条件，可选 {list(CONDS)}"
    manifest = {"conds": {k: {"top_k": v[0], "votes": v[1], "mean_rank_max": v[2],
                              "max_features": v[3]} for k, v in conds.items()},
                "splits": {}}

    for split in [s for s in a.split.split(",") if s]:
        manifest["splits"][split] = {}
        for s in sets_of(split):
            if a.only and s.name != a.only:
                continue
            manifest["splits"][split][s.name] = run_set(split, s, conds)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {OUT}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
