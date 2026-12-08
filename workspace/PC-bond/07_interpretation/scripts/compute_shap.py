"""四档特征 × RF/XGB 的 TreeSHAP，以及用单模型重新筛选反转对。

口径（与结果章单模型同源）
------------------------
* 模型对象来自 `fit_shap_models.py` 复现的单模型（已用 clf 指标逐位校验），
  **不再读任何折模型、不再跨折平均 φ**。旧脚本的「折内归一 share」是为折模型
  量级不可比设计的；单模型下直接报原始 φ，另附 share 供跨模型比较。
* 主解释集 = 66 对独立测试集；另对 264 行 outer_train 计算一份作参照。
* φ 单位：XGBoost = log-odds（margin），RF = 概率；两者不可直接比绝对值。
* 自检：`expected_value + Σφ` 与模型原始输出之差 < 1e-5，否则报错。

反转对（按新口径重筛）
--------------------
旧 `03_shap_case.py` 用 5 折 preds 的均值（折集成概率）+ RF/SVM/XGB 三选二判对。
这里改成**单模型在独立测试集上的一次预测**：同一篇论文、同一蛋白对、标签相反、
两行在 RF 与 XGB 两个模型上都判对，按两个模型的概率间隔之和排序取最大。
候选全部落盘，不只看第一名。

产物（07_interpretation/，不覆盖 paper/_data 旧文件）
----------------------------------------------
shap_grid_summary.csv    逐档/模型/特征：share、带符号均值、方向一致率、组别
shap_grid_values.csv     逐档/模型/样本/特征的原始 φ（tidy）
reversal_candidates.csv  新筛出的反转对候选
reversal_case.csv        主案例的 Δφ 分解（含两侧特征值，不再有 NaN）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

WS = Path(__file__).resolve().parents[2]
SEL = WS / "05_selected"
MDL = WS / "06_models" / "shap"
SPLIT, SET = "pair_key_strict", "set_3"
SPLIT_DIR = WS / "04_split" / SPLIT / SET
OUT = WS / "07_interpretation"
OUT.mkdir(parents=True, exist_ok=True)
NOIMP = {"xgb_noimp", "tabpfn_noimp"}


def matrix(cond: str, part: str, noimp: bool):
    suf = "_noimp" if noimp else ""
    df = pd.read_csv(SEL / cond / SPLIT / SET / "fold_1" /
                     f"X_{part}_selected{suf}.csv",
                     encoding="utf-8-sig", low_memory=False)
    feats = [c for c in df.columns if c != "y"]
    return df[feats].to_numpy(float), df["y"].to_numpy(int), feats


def positive(sv, n: int, p: int) -> np.ndarray:
    """统一取正类（y=1，A 侧更强）那层；TreeExplainer 返回形状随版本变化。"""
    a = np.asarray(sv)
    if a.ndim == 3:
        a = a[:, :, 1]
    if a.ndim == 2 and a.shape[1] == 2 and p != 2:
        a = a[:, 1]
    assert a.shape == (n, p), f"φ 形状异常 {a.shape} != {(n, p)}"
    return a


def expected_one(ev) -> float:
    a = np.asarray(ev).ravel()
    return float(a[1] if a.size == 2 else a[0])


def group_of(name: str) -> str:
    if name.startswith("d_"):
        return "delta"
    if "_x_" in name or " x " in name:
        return "cross"
    return "raw"


def run_shap(cond: str, model: str):
    noimp = model in NOIMP
    d = MDL / cond / model
    est = joblib.load(d / "model.joblib")
    Xte, yte, feats = matrix(cond, "test", noimp)
    X1, y1, _ = matrix(cond, "train", noimp)
    X2, y2, _ = matrix(cond, "val", noimp)
    Xtr = np.vstack([X1, X2])
    if not noimp:
        sc = joblib.load(d / "scaler.joblib")
        Xte, Xtr = sc.transform(Xte), sc.transform(Xtr)
    p = len(feats)

    ex = shap.TreeExplainer(est)

    def explain(X):
        # ★ TreeExplainer 的 expected_value 是惰性初始化：创建后首次读到的是
        #   占位值（XGB c08 上为 +0.0705），调用 shap_values 之后才变成真正的
        #   margin 基线（−0.1591），两者差 0.2296。必须在调用之后再取，
        #   否则 base + Σφ 整体偏一个常数，自检会以 0.23 的误差失败。
        phi = positive(ex.shap_values(X), len(X), p)
        ev = expected_one(ex.expected_value)
        if noimp:                       # XGB：margin(log-odds)
            import xgboost as xgb
            raw = est.get_booster().predict(xgb.DMatrix(X), output_margin=True)
        else:                           # RF：正类概率
            raw = est.predict_proba(X)[:, 1]
        err = np.max(np.abs(ev + phi.sum(1) - raw))
        assert err < 1e-5, f"{cond}/{model} 加总自检失败 {err:.3e}（ev={ev}）"
        return phi, raw, err, ev

    phi_te, raw_te, err_te, ev = explain(Xte)
    phi_tr, _, err_tr, _ = explain(Xtr)

    # 逐特征汇总（主解释集）
    abs_sum = np.abs(phi_te).sum()
    rows = []
    for j, f in enumerate(feats):
        v = phi_te[:, j]
        rows.append({
            "cond": cond, "model": model, "feature": f, "group": group_of(f),
            "share": float(np.abs(v).sum() / abs_sum),
            "mean_signed": float(v.mean()),
            "mean_abs": float(np.abs(v).mean()),
            "dir_frac": float(max((v > 0).mean(), (v < 0).mean())),
            "share_train": float(np.abs(phi_tr[:, j]).sum() / np.abs(phi_tr).sum()),
        })
    sm = pd.DataFrame(rows).sort_values("share", ascending=False).reset_index(drop=True)
    sm["rank"] = np.arange(1, len(sm) + 1)

    tidy = pd.DataFrame(phi_te, columns=feats)
    tidy.insert(0, "row", np.arange(len(Xte)))
    tidy.insert(0, "cond", cond)
    tidy.insert(0, "model", model)
    tidy["y"] = yte
    tidy["raw"] = raw_te
    tidy["base"] = ev
    return sm, tidy, dict(cond=cond, model=model, n_feat=p, base=ev,
                          err_test=err_te, err_train=err_tr)


def reversal(cond: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """单模型预测重筛反转对，并给出主案例 Δφ。"""
    t = pd.read_csv(SPLIT_DIR / "test.csv", encoding="utf-8-sig", low_memory=False)
    t["row"] = np.arange(len(t))
    t["pair"] = t.protein_a + "|" + t.protein_b
    for m in ("rf", "xgb_noimp"):
        t[m] = pd.read_csv(MDL / cond / m / "test_pred.csv",
                           encoding="utf-8-sig")["p"].to_numpy()
    # 两个模型都判对才留，比旧的「三选二」更严
    t["ok"] = ((t.rf > 0.5).astype(int) == t.y) & \
              ((t.xgb_noimp > 0.5).astype(int) == t.y)

    cand = []
    for (doi, pair), g in t.groupby(["paper_doi", "pair"]):
        pos, neg = g[g.y == 1], g[g.y == 0]
        for _, r1 in pos.iterrows():
            for _, r0 in neg.iterrows():
                if not (r1.ok and r0.ok):
                    continue
                cand.append({
                    "paper_doi": doi, "pair": pair,
                    "sid_y1": r1.sid, "row_y1": int(r1.row),
                    "sid_y0": r0.sid, "row_y0": int(r0.row),
                    "p_rf_y1": r1.rf, "p_rf_y0": r0.rf,
                    "p_xgb_y1": r1.xgb_noimp, "p_xgb_y0": r0.xgb_noimp,
                    "gap": float(abs(r1.rf - r0.rf) + abs(r1.xgb_noimp - r0.xgb_noimp)),
                })
    c = pd.DataFrame(cand)
    if len(c):
        c = c.sort_values("gap", ascending=False).reset_index(drop=True)
    return t, c, {}


def case_table(cond: str, top: dict, tidy_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in ("rf", "xgb_noimp"):
        v = tidy_all[(tidy_all.cond == cond) & (tidy_all.model == m)]
        # 特征清单必须取本档本模型自己的：tidy_all 是四档拼接的宽表，
        # 直接按列筛会把别档独有的特征也当成当前特征（缺失值为 NaN）。
        raw = pd.read_csv(MDL / cond / m / "X_test_raw.csv", encoding="utf-8-sig")
        feats = raw.columns.tolist()
        r1 = v[v.row == top["row_y1"]][feats].to_numpy(float)[0]
        r0 = v[v.row == top["row_y0"]][feats].to_numpy(float)[0]
        val1 = raw.iloc[top["row_y1"]][feats].to_numpy(float)
        val0 = raw.iloc[top["row_y0"]][feats].to_numpy(float)
        f = pd.DataFrame({"model": m, "feature": feats,
                          "phi_y1": r1, "phi_y0": r0, "dphi": r1 - r0,
                          "value_y1": val1, "value_y0": val0})
        f["group"] = f.feature.map(group_of)
        f["abs_dphi"] = f.dphi.abs()
        rows.append(f.sort_values("abs_dphi", ascending=False))
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="c08,c12,c16,c20")
    ap.add_argument("--models", default="rf,xgb_noimp")
    ap.add_argument("--case-cond", default="c16")
    a = ap.parse_args()
    conds = a.conds.split(",")

    summaries, tidies, checks = [], [], []
    for cond in conds:
        for m in a.models.split(","):
            sm, tidy, chk = run_shap(cond, m)
            summaries.append(sm); tidies.append(tidy); checks.append(chk)
            print(f"  {cond}/{m:11s} base={chk['base']:+.3f} "
                  f"自检 test={chk['err_test']:.1e} train={chk['err_train']:.1e} "
                  f"| top1 {sm.iloc[0].feature} ({sm.iloc[0].share:.1%})")

    pd.concat(summaries, ignore_index=True).to_csv(
        OUT / "shap_grid_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(tidies, ignore_index=True).to_csv(
        OUT / "shap_grid_values.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(OUT / "shap_checks.csv", index=False,
                                encoding="utf-8-sig")

    tidy_all = pd.concat(tidies, ignore_index=True)
    for cond in conds:
        t, c, _ = reversal(cond)
        c.insert(0, "cond", cond)
        if cond == conds[0]:
            allc = [c]
        else:
            allc.append(c)
        print(f"  {cond} 反转对候选 {len(c)} 组"
              + (f"，首选 gap={c.iloc[0].gap:.3f}" if len(c) else ""))
    pd.concat(allc, ignore_index=True).to_csv(
        OUT / "reversal_candidates.csv", index=False, encoding="utf-8-sig")

    cc = a.case_cond
    t, c, _ = reversal(cc)
    if len(c):
        case = case_table(cc, c.iloc[0].to_dict(), tidy_all)
        case.to_csv(OUT / "reversal_case.csv", index=False, encoding="utf-8-sig")
        print(f"\n  主案例（{cc}）: {c.iloc[0].pair} | "
              f"{c.iloc[0].sid_y1} vs {c.iloc[0].sid_y0} | gap {c.iloc[0].gap:.3f}")
        print(case.head(6)[["model", "feature", "dphi", "group"]].round(4).to_string(index=False))
        # 自检：同一蛋白对，delta 类特征应完全相同，Δφ ≈ 0
        dl = case[case.group == "delta"]
        print(f"  delta 特征值最大差 {np.nanmax(np.abs(dl.value_y1 - dl.value_y0)):.3e}"
              f" | Δφ 最大绝对 {dl.abs_dphi.max():.3e}")
    print(f"\n[out] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
