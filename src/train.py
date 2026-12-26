"""Train, tune, compare and save the model.  Run:  python -m src.train"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, features
from .features import FEATURES

# Volatility-type inputs are log-transformed so they match the log target.
LOG_COLS = ["vol_1", "vol_7", "vol_14", "vol_30", "vol_90", "vol_std_30",
            "ret_std_14", "ret_std_30", "bb_width_20", "atr_14", "liquidity",
            "market_vol_7", "btc_vol_7"]


def matrix(df):
    X = df[FEATURES].copy()
    X[LOG_COLS] = np.log(X[LOG_COLS] + config.EPS)
    return X


def log_y(df):
    return np.log(df["target"] + config.EPS)


def predict(model, df):
    return np.clip(np.exp(model.predict(matrix(df))) - config.EPS, 0, None)


def before(df, date):
    """Rows whose whole target window ends before `date` (prevents leakage)."""
    return df[df["date"] < pd.Timestamp(date) - pd.Timedelta(days=config.HORIZON)]


def between(df, start, end):
    d = df[df["date"] >= start]
    return before(d, end) if end else d


def metrics(y, p):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p))}


def candidates():
    """Model name -> list of (parameters, unfitted estimator)."""
    def ridge(a):
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler(), Ridge(alpha=a))

    def forest(leaf, depth):
        return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
            n_estimators=150, min_samples_leaf=leaf, max_depth=depth,
            max_features=0.5, n_jobs=-1, random_state=42))

    def boost(lr, leaves, iters):
        return HistGradientBoostingRegressor(
            learning_rate=lr, max_leaf_nodes=leaves, max_iter=iters,
            min_samples_leaf=200, l2_regularization=1.0,
            early_stopping=False, random_state=42)

    return {
        "Ridge": [({"alpha": a}, ridge(a)) for a in (0.1, 1, 10, 100)],
        "RandomForest": [({"min_samples_leaf": l, "max_depth": d}, forest(l, d))
                         for l, d in ((50, 12), (100, 10))],
        "GradientBoosting": [({"learning_rate": r, "max_leaf_nodes": n, "max_iter": i},
                              boost(r, n, i))
                             for r, n, i in ((0.03, 15, 300), (0.05, 15, 300),
                                             (0.03, 31, 300), (0.02, 15, 800))],
    }


def baselines(df):
    return {"Baseline: last 7 days": df["vol_7"], "Baseline: last 30 days": df["vol_30"]}


def main():
    clean = pd.read_csv(config.CLEAN, parse_dates=["date"])
    data = features.build(clean).dropna(subset=["target"])
    train = before(data, config.VALID_START)
    valid = between(data, config.VALID_START, config.TEST_START)
    test = between(data, config.TEST_START, None)
    print(f"train {len(train):,} | validation {len(valid):,} | test {len(test):,}")

    # 1) Tune on validation only.  The test set is not looked at here.
    tuning, best = [], {}
    for name, grid in candidates().items():
        for params, est in grid:
            est.fit(matrix(train), log_y(train))
            m = metrics(valid["target"], predict(est, valid))
            tuning.append({"model": name, "params": params, **m})
            if name not in best or m["RMSE"] < best[name][0]:
                best[name] = (m["RMSE"], params, est)
            print(name, params, {k: round(v, 5) for k, v in m.items()})
    winner = min(best, key=lambda n: best[n][0])

    # 2) Refit each tuned model on train + validation, then score the test set once.
    trval = before(data, config.TEST_START)
    results, fitted = {}, {}
    for name, p in baselines(valid).items():
        results[name] = {"validation": metrics(valid["target"], p),
                         "test": metrics(test["target"], baselines(test)[name])}
    for name, (_, params, est) in best.items():
        v = metrics(valid["target"], predict(est, valid))
        est.fit(matrix(trval), log_y(trval))
        fitted[name] = est
        results[name] = {"validation": v, "test": metrics(test["target"], predict(est, test))}
    model = fitted[winner]
    pred = predict(model, test)
    print("Selected on validation:", winner)
    print(json.dumps(results, indent=1))

    # 3) Low / Medium / High levels, from each coin's own pre-test history.
    q = trval.groupby("crypto_name")["target"].quantile([1 / 3, 2 / 3]).unstack()
    enough = trval.groupby("crypto_name").size() >= 180
    levels = {c: (float(r.iloc[0]), float(r.iloc[1])) for c, r in q.iterrows() if enough[c]}
    fallback = tuple(float(x) for x in trval["target"].quantile([1 / 3, 2 / 3]))
    hi = test["crypto_name"].map(lambda c: levels.get(c, fallback)[1]).to_numpy()
    actual_hi, pred_hi = test["target"].to_numpy() > hi, pred > hi
    tp = (actual_hi & pred_hi).sum()
    high = {"precision": float(tp / max(pred_hi.sum(), 1)),
            "recall": float(tp / max(actual_hi.sum(), 1)),
            "share_of_days_actually_high": float(actual_hi.mean())}

    t = test.assign(pred=pred)
    per_coin = pd.DataFrame([
        {"coin": c, "rows": len(g), "MAE": mean_absolute_error(g.target, g.pred),
         "R2": r2_score(g.target, g.pred),
         "baseline_MAE": mean_absolute_error(g.target, g.vol_7)}
        for c, g in t.groupby("crypto_name") if len(g) >= 30])
    per_coin.to_csv(config.REPORTS / "per_coin_metrics.csv", index=False)

    imp = permutation_importance(
        model, matrix(test.sample(min(5000, len(test)), random_state=1)),
        log_y(test.sample(min(5000, len(test)), random_state=1)),
        n_repeats=5, random_state=1)
    imp = pd.Series(imp.importances_mean, index=FEATURES).sort_values()

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5)); imp.tail(12).plot.barh()
    plt.title("Permutation importance (test set)"); plt.tight_layout()
    plt.savefig(config.FIGURES / "feature_importance.png", dpi=130); plt.close()

    plt.figure(figsize=(6, 6)); plt.scatter(test["target"], pred, s=3, alpha=0.2)
    lim = [1e-4, max(test["target"].max(), pred.max())]
    plt.plot(lim, lim, "k--", lw=1); plt.xscale("log"); plt.yscale("log")
    plt.xlabel("actual"); plt.ylabel("predicted"); plt.title("Test set"); plt.tight_layout()
    plt.savefig(config.FIGURES / "actual_vs_predicted.png", dpi=130); plt.close()

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, coin in zip(axes, ["Bitcoin", "Ethereum", "Dogecoin"]):
        g = t[t.crypto_name == coin].set_index("date")[["target", "pred"]].asfreq("D")
        ax.plot(g.target, label="actual"); ax.plot(g.pred, label="predicted")
        ax.set_title(coin); ax.legend()
    plt.tight_layout(); plt.savefig(config.FIGURES / "test_forecasts.png", dpi=130); plt.close()

    summary = {
        "selected": winner, "params": best[winner][1], "results": results,
        "tuning": tuning, "high_volatility_detection": high,
        "rows": {"train": len(train), "validation": len(valid), "test": len(test)},
        "test_range": [str(test.date.min().date()), str(test.date.max().date())],
        "median_coin_R2": float(per_coin.R2.median()),
        "coins_beating_baseline": int((per_coin.MAE < per_coin.baseline_MAE).sum()),
        "coins_scored": len(per_coin),
        "top_features": imp.tail(5)[::-1].round(4).to_dict(),
    }
    (config.REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2))
    config.MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": winner, "levels": levels, "fallback": fallback,
                 "test_mae": results[winner]["test"]["MAE"]}, config.MODEL, compress=3)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("tuning", "results")}, indent=1))


if __name__ == "__main__":
    main()
