"""折内变换：在一折的训练集上 fit 插补 + 构造，再无损套用到 val / test。

## 为什么不能把 `feat_construct` 直接作用到 val / test

网关的 `feat_construct` 有两个统计量是**从输入表现算**的：

1. `one_hot` 用 `pd.get_dummies(df[col], ...)` 取水平 —— 在 val / test 上跑，会把
   val / test 的类别清单泄进特征空间。
2. `gaussian` 的 `sigma: 0.0` 是"自动"哨兵，取 `(a-b)` 的池化标准差
   （`np.nanstd`）—— 同样现算。

实测：`pair_key_strict` 三套 × 5 折共 15 折，**每一折的 val 或 test 都有训练集
没见过的新水平** —— 例如 `c_np_core` 的 `iron oxide (SPION)`、`c_np_shape` 的
`triangular prism`、`c_np_synthesis_method` 的 `Turkevich method`。所以必须在一折
的训练集上 fit 一次，再把变换原样套用；未见的 one-hot 水平一律映射成全 0，等价于
spec 里的 `handle_unknown="zero"`。

## 与端点的对齐

各算子的语义是逐行照抄 `servers/feature-generation/core.py` 的 `construct_features`
写的，包括几个容易漏的细节：

- `ratio` 把分母的 0 换成 NaN（不是直接相除得 inf）
- `sqrt` 先 `clip(lower=0)`
- `polynomial` 在 `interaction_only=True` 时丢掉与既有列同名的项；否则把它们改名成
  `_poly_<原名>`
- `gaussian` 在 `sigma` 为 `None` / `""` / `0` 时用 `(a-b)` 的池化标准差；若算出来
  `<= 0` 则退回 1.0
- `ratio` 与 `interaction` **不做** `exclude` 检查（`one_hot` / `log1p` / `sqrt` /
  `polynomial` / `gaussian` 做）

`fit()` 在训练折上的输出必须与端点产物逐位一致 —— `05_selected/scripts/01_select_features.py`
里有断言强制校验这一点，不一致就直接失败，不会静默放过。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures


def _split_csv(v) -> list[str]:
    """把 "a,b" 或 ["a","b"] 统一成列表（与端点 `_split_csv` 同义）。"""
    if not v:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return [s.strip() for s in str(v).split(",") if s.strip()]


class FoldTransform:
    """在训练折上 fit、可原样套用到任意表的 插补 + 构造 变换。"""

    def __init__(self) -> None:
        self.medians: dict[str, float] = {}   # 数值列 -> 中位数
        self.fills: dict[str, str] = {}       # 字符串列 -> 众数
        self.impute_cols: list[str] = []
        self.state: dict = {}
        self.columns_out: list[str] = []
        self.fitted: bool = False
        # 不插补口径：缺失值保留为 NaN 并沿构造传播（供 xgb/tabpfn 原生吃缺失）。
        # 由 `transform_without_imputation` 临时置位，正常路径恒为 False。
        self.no_impute: bool = False

    # ---------------------------------------------------------------- fit
    def fit(self, df_train: pd.DataFrame, spec: list[dict],
            id_columns=(), target_columns=()) -> "FoldTransform":
        """在训练折上 fit：先记插补值，再跑一遍 spec 记录水平 / sigma / 列序。

        端点 `imp_impute_median` 对**字符串列也插补**，用的是众数（`mode()[0]`），
        不是只处理数值列 —— 实测 `c_np_synthesis_method` 的 21 个 NaN 被填成
        `citrate reduction (chloroauric acid and sodium citrate)`，正是众数。
        漏掉这一步会让 one-hot 列整列对不上。
        """
        exclude = set(_split_csv(id_columns)) | set(_split_csv(target_columns))
        cand = [c for c in df_train.columns if c not in exclude]
        num = df_train[cand].select_dtypes(include=[np.number])
        self.impute_cols = list(num.columns)
        self.medians = {c: float(num[c].median()) for c in self.impute_cols}
        obj = df_train[cand].select_dtypes(include=["object", "category"])
        self.fills = {}
        for c in obj.columns:
            m = obj[c].dropna().mode()
            if len(m):
                self.fills[c] = str(m.iloc[0])
        imp = self._impute(df_train)
        out, state = self._run(imp, spec, exclude, None)
        self.state = state
        self.columns_out = list(out.columns)
        self.fitted = True
        return self

    # ---------------------------------------------------------- transform
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """套用已 fit 的变换，并把列序对齐到训练折的产物。"""
        assert self.fitted, "必须先 fit"
        exclude = set(self.state["exclude"])
        out, _ = self._run(self._impute(df), self.state["spec"], exclude, self.state)
        for c in self.columns_out:
            if c not in out.columns:
                out[c] = 0.0          # 训练折没见过的 one-hot 水平 → 全 0
        return out[self.columns_out]

    def transform_without_imputation(self, df: pd.DataFrame) -> pd.DataFrame:
        """与 `transform` 同语义，但**跳过插补**：缺失保留为 NaN 并沿构造传播。

        复用同一份已 fit 的 `state`（spec / one-hot 水平 / gaussian sigma 全部一致），
        所以输出的**列集合与列序和 `transform` 完全相同** —— 这正是"特征集与原模型
        保持一致"所要求的：唯一差别只是没有把缺失填成中位数/众数。

        传播规则（逐算子）：
        - `ratio` / `interaction` / `log1p` / `sqrt` / `gaussian`：pandas 与 numpy
          的算术天然传播 NaN，无需特殊处理。
        - `polynomial`：`PolynomialFeatures` 拒绝 NaN，故填 0 计算后按 `powers_`
          逐列掩回（见 `_run`）。
        - `one_hot`：源列缺失的行，哑变量置 NaN 而不是 0。
        """
        assert self.fitted, "必须先 fit"
        prev, self.no_impute = self.no_impute, True
        try:
            exclude = set(self.state["exclude"])
            out, _ = self._run(df, self.state["spec"], exclude, self.state)
        finally:
            self.no_impute = prev
        for c in self.columns_out:
            if c not in out.columns:
                out[c] = 0.0
        return out[self.columns_out]

    def fit_transform_train(self, df_train: pd.DataFrame, spec: list[dict],
                            id_columns=(), target_columns=()) -> pd.DataFrame:
        """fit 并把训练折自身的产物返回（用于与端点做一致性校验）。"""
        self.fit(df_train, spec, id_columns, target_columns)
        return self.transform(df_train)

    # ------------------------------------------------------------ internals
    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c, m in self.medians.items():
            if c in df.columns:
                df[c] = df[c].fillna(m)
        for c, v in self.fills.items():
            if c in df.columns:
                df[c] = df[c].fillna(v)
        return df

    def _run(self, df: pd.DataFrame, spec: list[dict], exclude: set,
             state: dict | None):
        """按 spec 顺序应用算子。`state is None` 时是 fit 阶段（边算边记）。"""
        fitting = state is None
        if fitting:
            state = {"one_hot": {}, "gaussian": {}, "exclude": sorted(exclude)}
        df = df.copy()
        for op in spec or []:
            kind = (op or {}).get("op")
            if kind == "one_hot":
                for col in op.get("columns", []):
                    if col not in df.columns or col in exclude:
                        continue
                    if fitting:
                        d = pd.get_dummies(df[col], prefix=col,
                                           drop_first=bool(op.get("drop_first", True)))
                        names = [str(c) for c in d.columns]
                        # 从哑变量名反解出水平：前缀长度已知，切割是精确的
                        lv = {n: n[len(col) + 1:] for n in names}
                        state["one_hot"][col] = {"names": names, "levels": lv,
                                                 "dtype": str(df[col].dtype)}
                        dummies = d.astype(int)
                    else:
                        info = state["one_hot"].get(col)
                        if info is None:
                            continue
                        dummies = pd.DataFrame(index=df.index)
                        # 不插补口径：源列缺失的行，哑变量留空（NaN）而不是全 0 ——
                        # 全 0 会被读成"属于被 drop 掉的基准水平"，等于把缺失伪装成信息。
                        miss = df[col].isna() if self.no_impute else None
                        for n in info["names"]:
                            v = (df[col].astype(str)
                                 == info["levels"][n]).astype(int)
                            if miss is not None and bool(miss.any()):
                                v = v.astype(float)
                                v[miss] = np.nan
                            dummies[n] = v
                    df = pd.concat([df, dummies], axis=1)
            elif kind == "ratio":
                num, den = op.get("numerator"), op.get("denominator")
                if num not in df.columns or den not in df.columns:
                    continue
                name = op.get("name") or f"{num}_per_{den}"
                df[name] = (df[num] / df[den].replace(0, np.nan)).astype(float)
            elif kind == "interaction":
                a, b = op.get("a"), op.get("b")
                if a not in df.columns or b not in df.columns:
                    continue
                name = op.get("name") or f"{a}_x_{b}"
                df[name] = df[a].astype(float) * df[b].astype(float)
            elif kind in ("log1p", "sqrt"):
                for col in op.get("columns", []):
                    if col not in df.columns or col in exclude:
                        continue
                    suffix = op.get("suffix", "_log" if kind == "log1p" else "_sqrt")
                    v = df[col].astype(float)
                    df[col + suffix] = np.log1p(v) if kind == "log1p" else np.sqrt(v.clip(lower=0))
            elif kind == "polynomial":
                cols = [c for c in op.get("columns", [])
                        if c in df.columns and c not in exclude]
                if not cols:
                    continue
                interaction_only = bool(op.get("interaction_only", True))
                pf = PolynomialFeatures(
                    degree=int(op.get("degree", 2)),
                    interaction_only=interaction_only,
                    include_bias=bool(op.get("include_bias", False)))
                sub = df[cols].astype(float)
                missing = sub.isna()
                # `PolynomialFeatures` 内部走 `check_array`，默认 force_all_finite=True，
                # 遇到 NaN 直接抛错。所以先用 0 填出数值，再按 `powers_` 给出的各输入列
                # 指数，把"用到了缺失输入"的输出列逐列掩回 NaN。
                # 无缺失时 `sub.fillna(0.0)` 与 `sub` 等价、且掩码不触发，因此正常的
                # （已插补）路径逐位不变。
                mat = pf.fit_transform(sub.fillna(0.0))
                names = list(pf.get_feature_names_out(cols))
                poly = pd.DataFrame(mat, columns=names, index=df.index)
                if bool(missing.to_numpy().any()):
                    powers = pf.powers_
                    for j, nm in enumerate(names):
                        used = [cols[k] for k in range(len(cols)) if powers[j, k] > 0]
                        if not used:
                            continue
                        m = missing[used].to_numpy().any(axis=1)
                        if m.any():
                            poly.iloc[m, j] = np.nan
                if interaction_only:
                    poly = poly.drop(columns=[c for c in cols if c in poly.columns],
                                     errors="ignore")
                else:
                    poly = poly.rename(columns={c: f"_poly_{c}" for c in names
                                                if c in df.columns})
                df = pd.concat([df, poly], axis=1)
            elif kind == "gaussian":
                a, b = op.get("a"), op.get("b")
                if a not in df.columns or b not in df.columns:
                    continue
                if a in exclude or b in exclude:
                    continue
                name = op.get("name") or f"gauss_{a}_{b}"
                va, vb = df[a].astype(float), df[b].astype(float)
                if fitting:
                    sigma = op.get("sigma")
                    if sigma in (None, "", 0):
                        sigma = float(np.nanstd((va - vb).to_numpy()))
                    sigma = float(sigma)
                    if sigma <= 0:
                        sigma = 1.0
                    state["gaussian"][name] = sigma     # ← 只在训练折上定一次
                else:
                    sigma = state["gaussian"].get(name)
                    if sigma is None:
                        continue
                df[name] = np.exp(-((va - vb) ** 2) / (2.0 * sigma ** 2))
        state["spec"] = spec
        return df, state

    # -------------------------------------------------------------- 持久化
    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "medians": self.medians,
            "fills": self.fills,
            "impute_cols": self.impute_cols,
            "columns_out": self.columns_out,
            "state": self.state,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "FoldTransform":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        t = cls()
        t.medians = d["medians"]
        t.fills = d.get("fills", {})
        t.impute_cols = d["impute_cols"]
        t.columns_out = d["columns_out"]
        t.state = d["state"]
        t.fitted = True
        return t
