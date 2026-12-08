"""蛋白轴 Step 1.3 fallback：Little's MCAR 检验（本地实现）。

为什么需要这个脚本
------------------
工作流 Step 1.3 要求调用 `littles_mcar` 端点取得 MCAR 判定。该端点**当前有缺陷**：
只要表里存在部分缺失的列就抛 `array must not contain infs or NaNs`（对干净的合成
MCAR 数据同样崩溃，已在 2026-09-27 复核）。无缺失时它能正常返回 `tested=false`。
（与温度轴的实现同源、各自持有：四轴相互独立，各轴目录自带一份。）

因此本脚本按 Little (1988) 的原定义在本地实现同一检验，作为可审计的替代：

    H0: 数据是 MCAR
    统计量  d² = Σ_p n_p (x̄_p − μ̂)ᵀ Σ̂_p⁻¹ (x̄_p − μ̂)
    自由度  df = Σ_p d_p − d
    μ̂, Σ̂ 由 EM 在含缺失的数据上估得（多元正态假设）

用法
----
    python 01_discovery/scripts/littles_mcar.py --data <csv> [--out <json>]
    python 01_discovery/scripts/littles_mcar.py --selftest    # 合成数据验证

`--selftest` 用已知真值验证实现：MCAR 合成数据应不拒绝（p > 0.05），
在 y 缺失依赖于 x 的 MAR 数据上应拒绝（p < 0.05）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[2]


def em_mvn(X, max_iter=2000, tol=1e-9):
    """EM 估计含缺失多元正态的均值与协方差（行主序）。"""
    n, p = X.shape
    obs = ~np.isnan(X)
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    # 用成对完整观测初始化协方差
    Sig = np.eye(p)
    for i in range(p):
        for j in range(i, p):
            m = obs[:, i] & obs[:, j]
            if m.sum() > 2:
                c = np.cov(X[m, i], X[m, j])[0, 1]
                if np.isfinite(c):
                    Sig[i, j] = Sig[j, i] = c
    for _ in range(max_iter):
        Xf = X.copy()
        corr = np.zeros((p, p))
        for r in range(n):
            o, m = obs[r], ~obs[r]
            if not m.any():
                continue
            if o.any():
                So = Sig[np.ix_(o, o)]
                Xf[np.ix_([r], m)] = (mu[m] + Sig[np.ix_(m, o)]
                                      @ np.linalg.pinv(So) @ (X[r, o] - mu[o]))
                C = Sig[np.ix_(m, m)] - Sig[np.ix_(m, o)] @ np.linalg.pinv(So) @ Sig[np.ix_(o, m)]
                corr[np.ix_(m, m)] += C
            else:
                Xf[np.ix_([r], m)] = mu[m]
        mu_new = Xf.mean(axis=0)
        D = Xf - mu_new
        Sig_new = (D.T @ D + corr) / n
        if np.abs(mu_new - mu).max() < tol and np.abs(Sig_new - Sig).max() < tol:
            mu, Sig = mu_new, Sig_new
            break
        mu, Sig = mu_new, Sig_new
    return mu, Sig


def littles_mcar(X):
    """Little's MCAR 检验。X: DataFrame（可含 NaN）。

    注意：参与检验的是**全部变量**，不只是部分缺失的那些。完全观测的变量正是
    提供对照的对象——检验的核心就是"在 b 缺失的子群里，a 的均值是否与总体不同"。
    只把部分缺失列纳入会退化成 df=0、无法判定（本实现初版即栽在这里）。
    """
    partial = [c for c in X.columns if X[c].isna().any() and X[c].notna().any()]
    if not partial:
        return {"tested": False,
                "reason": "没有部分缺失的列，Little's MCAR 检验无对象",
                "n_valid_columns": 0, "per_variable_tests": []}
    keep = list(X.columns)                    # 全部变量都参与
    V = X[keep].to_numpy(dtype=float)
    n, d = V.shape
    if d < 2:
        return {"tested": False,
                "reason": f"只有 {d} 个数值变量，无法构成 MCAR 检验", "n_valid_columns": d}
    mu, Sig = em_mvn(V)
    obs = ~np.isnan(V)
    # 按缺失模式分组
    pat = np.array(["".join("1" if o else "0" for o in row) for row in obs])
    d2, df, detail = 0.0, 0, []
    for q in np.unique(pat):
        idx = np.where(pat == q)[0]
        o = np.array([c == "1" for c in q])
        if len(idx) < 2 or o.sum() == 0:
            continue
        if o.sum() == 1:                      # 单变量模式：退化为均值差检验
            j = int(np.where(o)[0][0])
            s2 = Sig[j, j] / len(idx)
            if s2 > 0:
                diff = float(np.mean(V[idx, j]) - mu[j])
                d2 += diff ** 2 / s2
                df += 1
                detail.append({"pattern": q, "n": int(len(idx)),
                               "vars": [keep[j]]})
            continue
        xbar = np.nanmean(V[idx][:, o], axis=0)
        So = Sig[np.ix_(o, o)]
        diff = xbar - mu[o]
        d2 += len(idx) * float(diff @ np.linalg.pinv(So) @ diff)
        df += int(o.sum())
        detail.append({"pattern": q, "n": int(len(idx)),
                       "vars": [keep[j] for j in np.where(o)[0]]})
    df -= d
    if df <= 0:
        return {"tested": False,
                "reason": f"自由度非正（df={df}），无法判定", "n_valid_columns": d}
    p = float(stats.chi2.sf(d2, df))
    return {"tested": True, "method": "Little (1988), EM-estimated MVN",
            "statistic": float(d2), "df": int(df), "p_value": p,
            "significant": bool(p < 0.05), "n_rows": int(n),
            "n_valid_columns": d, "columns": keep,
            "per_pattern": detail,
            "verdict": ("拒绝 MCAR —— 数据是 MAR 或 MNAR" if p < 0.05
                        else "不拒绝 MCAR（不等于证明 MCAR）")}


def selftest():
    """用已知真值的合成数据验证实现。"""
    rng = np.random.default_rng(20260927)
    n, ok = 300, 0
    # ① MCAR：缺失与任何变量无关
    Z = rng.normal(size=(n, 3))
    Z[rng.choice(n, 30, replace=False), 0] = np.nan
    Z[rng.choice(n, 30, replace=False), 1] = np.nan
    r1 = littles_mcar(pd.DataFrame(Z, columns=list("abc")))
    good = r1["tested"] and r1["p_value"] > 0.05
    print(f"  ① 合成 MCAR → p={r1['p_value']:.4f}  {'✓ 未拒绝' if good else '✗ 误拒'}")
    ok += good
    # ② MAR：b 缺失依赖于 a 的高低
    rng2 = np.random.default_rng(7)
    Z2 = rng2.normal(size=(n, 3))
    Z2[Z2[:, 0] > 0.5, 1] = np.nan
    r2 = littles_mcar(pd.DataFrame(Z2, columns=list("abc")))
    good2 = r2["tested"] and r2["p_value"] < 0.05
    print(f"  ② 合成 MAR  → p={r2['p_value']:.4g}  {'✓ 拒绝' if good2 else '✗ 未拒绝'}")
    ok += good2
    print(f"\n  自测：{ok}/2 通过")
    return 0 if ok == 2 else 1


def main():
    ap = argparse.ArgumentParser(description="Little's MCAR 检验（本地 fallback）")
    ap.add_argument("--data", default=None, help="含缺失的 CSV")
    ap.add_argument("--out", default=None, help="输出 JSON")
    ap.add_argument("--selftest", action="store_true", help="合成数据验证实现")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.data:
        raise SystemExit("需要 --data 或 --selftest")
    df = pd.read_csv(a.data, encoding="utf-8-sig", low_memory=False)
    num = df.select_dtypes(include=[np.number])
    r = littles_mcar(num)
    out = Path(a.out) if a.out else WS / "01_discovery/littles_mcar.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[littles] {out}")
    for k, v in r.items():
        if not isinstance(v, (list, dict)):
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
