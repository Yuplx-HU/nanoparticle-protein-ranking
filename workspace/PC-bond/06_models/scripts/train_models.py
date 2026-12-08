"""Step 8/9 — 逐折训练：fold-val 上贝叶斯调参，外层 test 出指标。

## 流程（Step 8 闸门已签核）

对 `pair_key_strict` 每一套的每一折（`05_selected` 已按同一分组切好）：

    ① 读 05_selected/pair_key_strict/set_i/fold_k/ 下的
         X_train_selected.csv   该折训练矩阵（该折自己选出的特征）
         X_val_selected.csv     该折验证矩阵（同一变换、同一特征）
         X_test_selected.csv    外层测试矩阵
    ② 标准化：StandardScaler 只在 fold_train 上 fit，套用到 val / test
    ③ 在 fold_val 上做**贝叶斯**超参搜索
       —— 用 `PredefinedSplit` 把"唯一一折"喂给搜索器，让每个候选超参直接在
          fold_val 上评分，严格对应"在验证集上进行超参检索"
    ④ 取最优超参，在 fold_train 上重新拟合，在外层 test 上出指标
    ⑤ 落盘到 06_models/pair_key_strict/set_i/fold_k/<model>/

汇总：`06_models/summary.json` —— 每个模型在 `套 × 折` 上的外层 test 指标
均值 ± 离散。

## 三条必须说明的口径

1. **外层 test 被用了 5 次**（每折一次）。这仍然合法，因为**没有任何决策**依据这
   些数字 —— 超参是在 fold_val 上定的。但因此不能再把外层 test 当作"只看过一次"。
2. **用单个 fold-val（53~104 行）调参会过拟合验证集。** 选出的超参偏向该集合的
   噪声，代价是 test 指标可能偏悲观。这是该设计的固有属性，不是 bug。
3. **折间验证集不互斥。** Route C 下蛋白对 {A,B} 同时出现在 A 所在折和 B 所在折的
   验证集里（实测每行平均落在 1.87~1.91 折）。所以均值的解释是"平均而言，当某几个
   蛋白是新的时该流程表现如何"，但**折间离散不能当独立同分布的标准误**。

## 为什么不用网关的 `/train_models`

它的结构是"在 X_train 上做内部 CV 调参 + 在 X_test 上评估"，装不下我们需要的
"fold-val 调参、外层 test 出指标"两层留出。step-09 本就写明调用方自己持有
leakage-safe Pipeline、直接调用 `traditional-ml-trainer` 库。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import PredefinedSplit
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SEL_ROOT = WS / "05_selected"
OUT = WS / "06_models"
LIB_DIR = WS.parents[1] / "servers" / "traditional-ml-trainer"   # 上游 bioai-lab-skills 的精简副本

TARGET = "y"


def runkey(split: str, ablation: str, val_split: str = "byprotein") -> str:
    """落盘用的划分键，须与 `01_select_features.py` 的目录名逐字一致。

        05 折内筛选 → `<划分>-fold-<验证集划分>`
        05b 整套筛选 → `<划分>-global-<验证集划分>`（由 05b 自己落盘）
    """
    base = f"{split}-fold-{val_split}"
    return base if ablation == "allfeat" else f"{base}__{ablation}"


DEFAULT_MODELS = ["rf", "svm", "xgb_noimp"]   # tabpfn_noimp 由 06b 在 tg2 环境训练
# 当前唯一口径是 allfeat（全特征、不做筛选），xgb/tabpfn 取**不插补**那一支：
#   rf / svm                 → 读已插补矩阵（这两个估计器不接受 NaN）
#   xgb_noimp / tabpfn_noimp → 读未插补矩阵，缺失保留为 NaN
DEFAULT_SEARCH = "bayes"
DEFAULT_TRIALS = 25
RANDOM_STATE = 1412

# 读 `X_*_selected_noimp.csv`（**同一份列清单**、但不插补）的模型。
# 这些估计器原生支持缺失值，缺失保留为 NaN 直接送入。
NOIMP_MODELS = {"xgb_noimp"}


def base_model(model: str) -> str:
    """`xgb_noimp` 与 `xgb` 共用同一套超参搜索空间，只有输入口径不同。"""
    return model[:-len("_noimp")] if model.endswith("_noimp") else model


def load_lib():
    """把 traditional-ml-trainer 与它的 core 载入（目录名带连字符，没法常规 import）。"""
    assert LIB_DIR.is_dir(), f"找不到库目录 {LIB_DIR}"
    sys.path.insert(0, str(LIB_DIR))
    # Optuna 默认每个 trial 往 stderr 刷一行 INFO，25 trials × 3 模型 × 15 折
    # 会把真正的输出淹掉，降到 WARNING。
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except Exception:
        pass
    import model_parameters as mp  # noqa: E402

    spec = importlib.util.spec_from_file_location("tmt_core", LIB_DIR / "core.py")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return mp, core


def make_searcher(mp, model: str, X_all: np.ndarray, n_val: int, search: str,
                  n_trials: int, seed: int = RANDOM_STATE):
    """构造搜索器，用 PredefinedSplit 让**每个候选都在 fold_val 上评分**。

    默认的 `cv=StratifiedKFold(5)` 是在 fold_train 内部再切 5 折做内部 CV ——
    那是另一套方法论。这里要的是"在验证集上检索"，所以把唯一一折（train → val）
    喂进去。
    """
    bm = base_model(model)          # xgb_noimp → xgb：超参空间与估计器都按基名取
    fixed, search_space, cfg = {
        "rf": mp.rf_parameters, "ert": mp.ert_parameters, "svm": mp.svm_parameters,
        "gbdt": mp.gbdt_parameters, "xgb": mp.xgb_parameters, "lgb": mp.lgb_parameters,
        "hgb": mp.hgb_parameters, "mlp": mp.mlp_parameters, "logreg": mp.logreg_parameters,
        "knn": mp.knn_parameters, "lda": mp.lda_parameters, "qda": mp.qda_parameters,
        "gnb": mp.gnb_parameters, "gp": mp.gp_parameters, "ada": mp.ada_parameters,
        "lsvc": mp.lsvc_parameters,
    }[bm]("classification", "bayes" if search == "nosearch" else search, seed)

    n_tr = len(X_all) - n_val
    test_fold = np.r_[np.full(n_tr, -1, dtype=int), np.zeros(n_val, dtype=int)]
    # n_jobs 只在估计器真的支持时才注入 —— SVC 没有这个参数，无条件加上会
    # TypeError（实测踩过）。小样本下也用不着树内并行，反而和外层抢核。
    probe = mp.create_estimator("classification", bm, **fixed)
    if "n_jobs" in probe.get_params():
        fixed = {**fixed, "n_jobs": 1}
    cfg = {**cfg, "cv": PredefinedSplit(test_fold), "n_jobs": 1}
    # `n_iter` 只有「采样型」搜索器认（RandomizedSearchCV / OptunaSearchCV 等）；
    # GridSearchCV 与 HalvingGridSearchCV 的候选数由网格本身决定，传了会 TypeError。
    if search not in ("grid", "halving"):
        cfg["n_iter"] = int(n_trials)
    est = mp.create_estimator("classification", bm, **fixed)
    # `--nosearch`：传空搜索空间，库回落到 `_IdentitySearch`（不调参、用默认超参）。
    # 它是「超参搜索到底有没有用」的直接对照。
    space = {} if search == "nosearch" else search_space
    return mp.create_searcher(search, est, space, cfg), fixed, space


def metrics(core, y_true, y_pred, y_proba=None, y_score=None) -> dict:
    """分类指标：ACC / Precision / Recall / F1（weighted + macro）/ AUROC / MCC。

    底层 `core.calculate_classification_metrics` 只给 accuracy、precision/recall/f1
    （单一 average）与 auc，**没有 MCC**，也没有 macro 那一组；这里补齐。
    MCC 只用 `y_true`/`y_pred`（混淆矩阵口径），不需要概率。

    ★ `y_score` 是**AUC 专用**的评分序列。凡是估计器同时有 `decision_function`，
    就应当传它 —— `SVC(probability=True)` 的 Platt 概率是另做交叉验证拟合出来的，
    它会在决策分数上饱和（实测 80–90% 的配对平局，AUC 被压向 0.5），个别折
    `probA_ > 0` 时甚至与决策分数**反向**（AUC 变成 1−真值）。svm 的 ACC/P/R/F1/MCC
    一直走 `predict()`（决策分数取符号），所以只有 AUC 受这个影响。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    m = core.calculate_classification_metrics(
        pd.Series(y_true), pd.Series(y_pred), y_proba, average_method="weighted")
    # 同一批 y_pred 再算一组 macro（类别不平衡时 macro 与 weighted 会分开）
    m.update({k: v for k, v in core.calculate_classification_metrics(
        pd.Series(y_true), pd.Series(y_pred), None,
        average_method="macro").items() if k != "accuracy"})
    m["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    if y_score is not None and len(np.unique(y_true)) > 1:
        m["auc"] = float(roc_auc_score(y_true, y_score))
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in m.items()}


def auc_score_source(est) -> str:
    """本估计器的 AUC 该走哪个分数：有 decision_function 就必须用它。"""
    return "decision_function" if hasattr(est, "decision_function") else "predict_proba"


def auc_score(est, X):
    """按 `auc_score_source` 取 AUC 用的评分序列；没有概率也没有决策函数则 None。"""
    if hasattr(est, "decision_function"):
        return est.decision_function(X)
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)[:, 1]
    return None


def load_fold_variant(fold_dir: Path, noimp: bool) -> dict:
    """读某折的特征矩阵，返回按口径准备好的数组。

    - `noimp=False` → `X_*_selected.csv`（已插补），并在 fold_train 上 fit 标准化。
    - `noimp=True`  → `X_*_selected_noimp.csv`（**同一份列清单**，缺失保留为 NaN），
      且**不做标准化**：`StandardScaler` 不接受 NaN；树模型对单调变换不敏感、
      TabPFN 内部自带归一化，所以这一步在这里既不可行也无必要。
    """
    suffix = "_noimp" if noimp else ""
    tr = pd.read_csv(fold_dir / f"X_train_selected{suffix}.csv",
                     encoding="utf-8-sig", low_memory=False)
    va = pd.read_csv(fold_dir / f"X_val_selected{suffix}.csv",
                     encoding="utf-8-sig", low_memory=False)
    te = pd.read_csv(fold_dir / f"X_test_selected{suffix}.csv",
                     encoding="utf-8-sig", low_memory=False)
    feats = [c for c in tr.columns if c != TARGET]
    for nm, d in (("train", tr), ("val", va), ("test", te)):
        assert list(d.columns) == list(tr.columns), f"{nm} 列与 train 不一致"
    n_missing = int(tr[feats].isna().to_numpy().sum())
    if not noimp:
        assert n_missing == 0, "已插补口径不该有缺失，插补应在 05 阶段完成"

    X_tr = tr[feats].to_numpy(dtype=float)
    X_va = va[feats].to_numpy(dtype=float)
    X_te = te[feats].to_numpy(dtype=float)
    y_tr = tr[TARGET].to_numpy(dtype=int)
    y_va = va[TARGET].to_numpy(dtype=int)
    y_te = te[TARGET].to_numpy(dtype=int)

    scaler = None
    if not noimp:
        scaler = StandardScaler().fit(X_tr)      # 只在 fold_train 上 fit
        X_tr, X_va, X_te = (scaler.transform(X_tr), scaler.transform(X_va),
                            scaler.transform(X_te))
    return {"X_tr": X_tr, "y_tr": y_tr, "X_va": X_va, "y_va": y_va,
            "X_te": X_te, "y_te": y_te, "feats": feats, "scaler": scaler,
            "X_all": np.vstack([X_tr, X_va]), "y_all": np.r_[y_tr, y_va],
            "n_missing_train": n_missing}


def run_fold(mp, core, fold_dir: Path, out: Path, models: list[str],
             search: str, n_trials: int, seed: int = RANDOM_STATE) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    cache: dict[bool, dict] = {}

    def variant(model: str) -> dict:
        """按模型取对应口径的矩阵；同口径只读一次盘 / 只标准化一次。"""
        noimp = model in NOIMP_MODELS
        if noimp not in cache:
            cache[noimp] = load_fold_variant(fold_dir, noimp)
        return cache[noimp]

    for model in models:
        V = variant(model)
        bm = base_model(model)
        X_all, y_all = V["X_all"], V["y_all"]
        searcher, fixed, space = make_searcher(mp, model, X_all, len(V["y_va"]),
                                               search, n_trials, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            searcher.fit(X_all, y_all)
        best = {k: (v.item() if hasattr(v, "item") else v)
                for k, v in dict(searcher.best_params_).items()}

        # 自己用最优超参在 fold_train 上重拟合 —— 不用 searcher.best_estimator_，
        # 因为 refit=True 会让它在 train+val 上重拟合，那个模型见过 val
        est = mp.create_estimator("classification", bm, **{**fixed, **best})
        est.fit(V["X_tr"], V["y_tr"])
        p_te = est.predict(V["X_te"])
        p_va = est.predict(V["X_va"])
        pr_te = est.predict_proba(V["X_te"]) if hasattr(est, "predict_proba") else None
        pr_va = est.predict_proba(V["X_va"]) if hasattr(est, "predict_proba") else None
        sc_te, sc_va = auc_score(est, V["X_te"]), auc_score(est, V["X_va"])
        auc_src = auc_score_source(est)

        mdir = out / model
        mdir.mkdir(parents=True, exist_ok=True)
        joblib.dump(est, mdir / "model.joblib")
        if V["scaler"] is not None:
            joblib.dump(V["scaler"], mdir / "scaler.joblib")
        info = {
            "model": model, "base_model": bm, "search": search, "n_iter": n_trials,
            "no_imputation": model in NOIMP_MODELS,
            "n_missing_fold_train": V["n_missing_train"],
            "n_features": len(V["feats"]), "features": V["feats"],
            "n_fold_train": len(V["y_tr"]), "n_fold_val": len(V["y_va"]),
            "n_outer_test": len(V["y_te"]),
            "best_params": best, "fixed_params": fixed,
            # `nosearch` 走 `_IdentitySearch`，它不设 best_score_（值为 None）
        "best_cv_score_on_val": (
            float(bs) if (bs := getattr(searcher, "best_score_", None)) is not None
            else None),
            "val_metrics": metrics(core, V["y_va"], p_va, pr_va, sc_va),
            "test_metrics": metrics(core, V["y_te"], p_te, pr_te, sc_te),
            "auc_score_source": auc_src,
            "val_y_mean": float(V["y_va"].mean()),
            "test_y_mean": float(V["y_te"].mean()),
            "note": ("超参由 fold_val 选出；模型用这些超参在 fold_train 上重新拟合；"
                     "外层 test 只用于本文件记录的指标，未参与任何选择"
                     + ("；**不做插补**：缺失保留为 NaN 直接送入估计器，特征列与"
                        "已插补口径逐列相同" if model in NOIMP_MODELS else "")),
        }
        (mdir / "best_params.json").write_text(
            json.dumps({k: info[k] for k in
                        ("model", "search", "n_iter", "best_params", "fixed_params",
                         "best_cv_score_on_val")}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        (mdir / "metrics.json").write_text(json.dumps(info, ensure_ascii=False,
                                                      indent=2), encoding="utf-8")
        res[model] = info
        tag = "  [不插补]" if model in NOIMP_MODELS else ""
        print(f"      {model:12s} n_feat={len(V['feats']):3d} | "
              f"val f1w={info['val_metrics'].get('f1_weighted', float('nan')):.3f} | "
              f"test f1w={info['test_metrics'].get('f1_weighted', float('nan')):.3f} "
              f"auc={info['test_metrics'].get('auc', float('nan')):.3f} | "
              f"best_params={best}{tag}")
    return res


def reeval_fold(core, fold_dir: Path, out: Path, models: list[str]) -> dict:
    """**只推理、不训练**：从已落盘的 `model.joblib` 重放预测，刷新 `metrics.json`。

    用途：给已经训好的折补算新指标（例如 MCC、macro 那一组）。重放是确定性的，
    且这里刻意用**落盘的 `features` 列清单**与**落盘的 `scaler.joblib`**，而不是
    重新 fit 标准化器 —— 保证送进估计器的输入与当初训练时逐位一致，因此旧指标
    保持不变，只是多出新键。

    环境约束：xgboost 只在 bioai 环境、tabpfn 只在 tg2 环境，所以本函数只处理
    **当前环境可加载**的模型目录，加载失败就跳过（由另一个环境补上）。
    """
    res: dict = {}
    for model in models:
        mdir = out / model
        mf = mdir / "model.joblib"
        if not mf.is_file():
            print(f"      {model:12s} [跳过] 无 model.joblib")
            continue
        info = json.loads((mdir / "metrics.json").read_text(encoding="utf-8"))
        noimp = bool(info.get("no_imputation", model in NOIMP_MODELS))
        feats = info["features"]
        suffix = "_noimp" if noimp else ""
        va = pd.read_csv(fold_dir / f"X_val_selected{suffix}.csv",
                         encoding="utf-8-sig", low_memory=False)
        te = pd.read_csv(fold_dir / f"X_test_selected{suffix}.csv",
                         encoding="utf-8-sig", low_memory=False)
        assert all(c in va.columns and c in te.columns for c in feats), \
            f"{model}: 落盘 features 与矩阵列不匹配"
        X_va = va[feats].to_numpy(dtype=float)
        X_te = te[feats].to_numpy(dtype=float)
        y_va = va[TARGET].to_numpy(dtype=int)
        y_te = te[TARGET].to_numpy(dtype=int)
        sc = mdir / "scaler.joblib"
        if sc.is_file():
            scaler = joblib.load(sc)
            X_va, X_te = scaler.transform(X_va), scaler.transform(X_te)
        try:
            est = joblib.load(mf)
        except Exception as e:                 # 当前环境装不出这个估计器
            print(f"      {model:12s} [跳过] 本环境无法加载：{type(e).__name__}")
            continue

        p_va, p_te = est.predict(X_va), est.predict(X_te)
        pr_va = est.predict_proba(X_va) if hasattr(est, "predict_proba") else None
        pr_te = est.predict_proba(X_te) if hasattr(est, "predict_proba") else None
        sc_va, sc_te = auc_score(est, X_va), auc_score(est, X_te)
        info["val_metrics"] = metrics(core, y_va, p_va, pr_va, sc_va)
        info["test_metrics"] = metrics(core, y_te, p_te, pr_te, sc_te)
        info["auc_score_source"] = auc_score_source(est)
        info["metrics_reeval"] = True
        (mdir / "metrics.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        res[model] = info
        tm = info["test_metrics"]
        print(f"      {model:12s} re-eval | test acc={tm['accuracy']:.3f} "
              f"f1w={tm['f1_weighted']:.3f} auc={tm.get('auc', float('nan')):.3f} "
              f"mcc={tm['mcc']:+.3f}")
    return res


def collect_from_disk(set_dir: Path) -> tuple[list[str], dict]:
    """读该套每折已落盘的 `metrics.json`，汇总成 `per_fold`。

    汇总从**磁盘**读而不是只用本次跑过的模型，是为了让 `--models xgb` 这类增量
    调用能补模型：重跑 xgb 后，汇总里仍然带着之前跑过的 rf/svm，不会被覆盖成
    只剩 xgb。代价是汇总变成"磁盘状态的函数"，重跑前删掉旧目录才能清干净。
    """
    folds = sorted([d for d in set_dir.iterdir()
                    if d.is_dir() and d.name.startswith("fold_")],
                   key=lambda d: int(d.name.split("_")[1]))
    found = sorted({p.name for f in folds for p in f.iterdir()
                    if p.is_dir() and (p / "metrics.json").is_file()})
    per_fold = {}
    for f in folds:
        per_fold[f.name] = {}
        for m in found:
            fp = f / m / "metrics.json"
            if fp.is_file():
                per_fold[f.name][m] = json.loads(fp.read_text(encoding="utf-8"))
    return found, per_fold


SUMMARY_KEYS = ["accuracy", "auc", "mcc",
                "precision_weighted", "recall_weighted", "f1_weighted",
                "precision_macro", "recall_macro", "f1_macro"]


def summarize_sets(split: str, sets: list[Path], search: str,
                   n_trials: int) -> dict:
    """从磁盘读每折 `metrics.json`，写出每套与全局 summary。

    与训练解耦：这样 `--summary-only` 能在 TabPFN 这类由**别的环境**（它有 torch，
    本环境没有）写出的折级 metrics.json 落盘后，把结果并进同一份 summary。
    """
    allsets = {}
    for s in sets:
        # s 是 05_selected/<split>/<set>；折级 metrics.json 在 06_models 下
        all_models, per_fold = collect_from_disk(OUT / split / s.name)
        summ = {"split": split, "set": s.name, "search": search,
                "n_trials": n_trials, "models": {}}
        for model in all_models:
            agg = {}
            for scope in ("test_metrics", "val_metrics"):
                for k in SUMMARY_KEYS:
                    vals = [per_fold[f][model][scope][k] for f in per_fold
                            if k in per_fold[f][model][scope]]
                    if vals:
                        agg[f"{scope.replace('_metrics','')}_{k}"] = {
                            "mean": float(np.mean(vals)),
                            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                            "min": float(np.min(vals)), "max": float(np.max(vals)),
                            "per_fold": [round(float(v), 4) for v in vals],
                        }
            agg["n_features_per_fold"] = [per_fold[f][model]["n_features"]
                                          for f in per_fold]
            agg["n_features_mean"] = float(np.mean(agg["n_features_per_fold"]))
            probe = per_fold[list(per_fold)[0]][model]
            agg["tuned"] = bool(probe.get("tuned", True))
            agg["search"] = probe.get("search", search)
            summ["models"][model] = agg
        summ["fold_definitions"] = json.loads(
            (s / "folds.json").read_text(encoding="utf-8"))
        summ["note"] = ("指标是每折在各自 fold_train 上拟合、在**外层 test** 上评估。"
                        "折间验证集不互斥，std 不是独立同分布标准误。外层 test 被看了 "
                        "5 次但未参与任何选择。`tuned=false` 的模型（如 TabPFN）没有"
                        "任何超参搜索，其折间 test 差异不来自调参。")
        (s / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
        allsets[s.name] = summ
    return allsets


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 8/9 逐折训练 + 贝叶斯调参")
    ap.add_argument("--split", default="pair_key_strict")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--search", default=DEFAULT_SEARCH,
                    help="HPO 策略：bayes（真贝叶斯）| optuna | random | grid | halving")
    ap.add_argument("--n-trials", type=int, default=DEFAULT_TRIALS)
    ap.add_argument("--seed", type=int, default=RANDOM_STATE,
                    help="超参检索与模型拟合的随机种子（多种子重复实验用）")
    ap.add_argument("--tag", default=None,
                    help="落盘键追加的后缀，用于在同一套配置下区分多次实验"
                         "（如超参搜索算法的对比：--tag bayes / --tag random）")
    ap.add_argument("--sel-root", default="05_selected",
                    help="特征矩阵的来源目录：05_selected（折内筛选）或 05b_global（整套筛选）")
    ap.add_argument("--only", default=None, help="只跑一套（调试）")
    ap.add_argument("--ablation", default="allfeat",
                    choices=["allfeat", "none", "noNP", "protOnly", "coatOnly",
                             "permNP", "allfeat_noNP"],
                    help="★ allfeat（默认，当前唯一在用）= 全特征且不做筛选，读写裸的 <划分> 目录；其余为历史消融，数据已清理")
    ap.add_argument("--val-split", default="byprotein", choices=["byprotein", "random"],
                    help="验证集划分方式，须与 05 一致：byprotein（默认）读裸的 <划分> 目录，"
                         "random 读 <划分>__valrandom。两者都只用 fold_val 调参，"
                         "outer_test 均未被 fit 过")
    ap.add_argument("--summary-only", action="store_true",
                    help="不训练，只从磁盘重算每套与全局汇总（用于并入 TabPFN 等"
                         "由别的环境写出的折级 metrics.json）")
    ap.add_argument("--reeval", action="store_true",
                    help="不训练、不调参：从已落盘的 model.joblib **重放预测**，"
                         "刷新折级 metrics.json（用于补算新指标，如 MCC/macro）")
    a = ap.parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip()]

    if a.summary_only:
        mp = core = None
    else:
        mp, core = load_lib()
        if not a.reeval:
            from model_parameters import SEARCH_STRATEGIES  # noqa: E402
            assert a.search in SEARCH_STRATEGIES + ("nosearch",), \
                f"{a.search} 不在 {SEARCH_STRATEGIES}"

    global SEL_ROOT
    SEL_ROOT = WS / "05_selected"   # 下面按 --sel-root 的形态再调整
    # 特征目录名即落盘键：`05_selected/pair_key_strict-global-random/`
    # → `06_models/pair_key_strict-global-random/`。一一对应，不会互相覆盖。
    sel_dir = Path(a.sel_root)
    if a.sel_root == "05_selected":
        rk = sub = runkey(a.split, a.ablation, a.val_split)
    else:
        # 指向具体划分目录：把 SEL_ROOT 退到其父目录，sub 用目录名。
        # ★ 落盘键 `rk` 必须仍带上搜索策略，否则同一划分下跑多个策略会写进
        #   同一个目录、后一个覆盖前一个（多种子实验踩过这个坑）。
        SEL_ROOT = WS / sel_dir.parent
        sub = sel_dir.name
        rk = f"{sub}__hpo_{a.search}"
    # ★ `--tag` 只改**落盘键**（06_models 下的目录名），不动 `sub` ——
    #   `sub` 是 05_selected 里的特征目录，那里没有 tag 这一层。
    if a.tag:
        rk = f"{rk}__{a.tag}"
    root = SEL_ROOT / sub
    assert root.is_dir(), f"先跑 01_select_features.py：{root} 不存在"
    # ★ 不能按 `startswith("set_")` 过滤：lopo 的套名是蛋白号（P00698…），
    #   加了过滤会静默地一套都不跑。
    sets = sorted([d for d in root.iterdir()
                   if d.is_dir() and not d.name.startswith(".")])
    if a.only:
        sets = [d for d in sets if d.name == a.only]
        assert sets, f"没有名为 {a.only} 的套"

    if a.reeval:
        print(f"[step9] 只重放推理（不训练、不调参）| 落盘键 {rk} | {len(sets)} 套 | 模型 {models}")
        for s in sets:
            folds = sorted([d for d in s.iterdir()
                            if d.is_dir() and d.name.startswith("fold_")],
                           key=lambda d: int(d.name.split("_")[1]))
            print(f"\n══ {rk}/{s.name} ══ {len(folds)} 折")
            for f in folds:
                print(f"  ── {f.name}", flush=True)
                reeval_fold(core, f, OUT / rk / s.name / f.name, models)
    elif not a.summary_only:
        print(f"[step9] 划分 {a.split} | 消融 {a.ablation} | 落盘键 {rk} | {len(sets)} 套 | 模型 {models} | "
              f"HPO {a.search} × {a.n_trials} trials | 在 fold_val 上调参")
        for s in sets:
            folds = sorted([d for d in s.iterdir()
                            if d.is_dir() and d.name.startswith("fold_")],
                           key=lambda d: int(d.name.split("_")[1]))
            print(f"\n══ {rk}/{s.name} ══ {len(folds)} 折")
            for f in folds:
                print(f"  ── {f.name}", flush=True)
                run_fold(mp, core, f, OUT / rk / s.name / f.name,
                         models, a.search, a.n_trials, a.seed)
    else:
        print(f"[step9] 只重算汇总（不训练）| 落盘键 {rk} | {len(sets)} 套")

    allsets = summarize_sets(rk, sets, a.search, a.n_trials)
    for s in sets:
        print(f"  ── {s.name} 外层 test 指标（折均 ± 折间离散）")
        for model, m in allsets[s.name]["models"].items():
            tag = "" if m["tuned"] else "  [无调参]"
            print(f"     {model:8s} f1w {m['test_f1_weighted']['mean']:.3f}"
                  f"±{m['test_f1_weighted']['std']:.3f} | "
                  f"auc {m['test_auc']['mean']:.3f}±{m['test_auc']['std']:.3f} | "
                  f"acc {m['test_accuracy']['mean']:.3f} | "
                  f"特征数 {m['n_features_mean']:.1f}{tag}")

    (OUT / f"summary_{rk}.json").write_text(json.dumps({
        "split": rk, "outer_split": a.split, "ablation": a.ablation,
        "search": a.search, "n_trials": a.n_trials,
        "sets": allsets,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ★ 全局 `summary.json` 做成**跨划分的合并视图**：原来这里直接覆写 summary.json，
    #   跑第二个划分就会把第一个划分的结果冲掉。顶层仍保留 pair_key_strict 的
    #   `sets`，免得已经引用过旧结构的分析脚本失效。
    merged: dict = {}
    for f in sorted(OUT.glob("summary_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        merged[d.get("split", f.stem)] = {
            "search": d.get("search"), "n_trials": d.get("n_trials"),
            "sets": d.get("sets", {})}
    out_obj: dict = {"splits": merged, "n_splits": len(merged)}
    if "pair_key_strict" in merged:
        out_obj["split"] = "pair_key_strict"
        out_obj["sets"] = merged["pair_key_strict"]["sets"]
    (OUT / "summary.json").write_text(
        json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {OUT/f'summary_{rk}.json'} | 合并视图 {OUT/'summary.json'}"
          f"（含 {len(merged)} 个划分）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
