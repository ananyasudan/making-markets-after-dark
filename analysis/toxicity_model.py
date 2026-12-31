"""Toxic-flow predictor and decay test.

Question for each trade: if this incoming order hit a market maker's quote, did the
market maker lose money after 10 seconds? Label "toxic" = realized spread < 0, where
    realized (bps) = half-spread - impact,   impact = dir * (mid_10s - mid) / mid.
Features come only from the book and history BEFORE the trade (cpp/tools/features.cpp).

Models: logistic regression (interpretable baseline) and gradient-boosted trees.
Every evaluation is out of sample by NIGHT (never random rows), so no future leaks in.

Decay test (the main point):
  1. Fixed model: train once on the first 3 nights, then score every later night. Does
     accuracy fall as the gap since training grows?
  2. Rolling retrain: before each test night, retrain on the 3 nights just before it.
  3. Coefficient drift: which signals change between training windows?
  4. Day -> night transfer: does a model trained on regular daytime trading work overnight?
January nights, once downloaded, are picked up automatically (any night_*.csv file).

    python3 analysis/toxicity_model.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FEAT = ROOT / "data" / "processed" / "features"
RESULTS = ROOT / "results"
TRAIN_WINDOW = 3          # nights per training set
DAY_SAMPLE = 300_000      # daytime rows used to train the day model (memory/speed)
SEED = 7

FEATURES = ["log_spread_bps", "spread_ticks_c", "imb1", "imb5", "hit_queue", "opp_queue",
            "s_flow1", "s_flow10", "s_flow60", "log_ntr10", "ret1", "ret10", "ret60", "log_vol60",
            "log_upd1", "log_upd10", "log_since_bbo", "log_since_trade", "last_same_dir",
            "ref_ret10", "ref_ret60", "log_price"]


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def prepare(path: Path, session: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    et = pd.to_datetime(d.ts_ns, utc=True).dt.tz_convert("America/New_York")
    mins = et.dt.hour * 60 + et.dt.minute
    if session == "night":
        keep = (mins >= 21 * 60 + 5) | (mins < 3 * 60 + 50)
        d["minute_of_session"] = np.where(mins >= 21 * 60, mins - 21 * 60, mins + 3 * 60)
    else:  # regular daytime session only
        keep = (mins >= 9 * 60 + 35) & (mins < 15 * 60 + 55)
        d["minute_of_session"] = mins - (9 * 60 + 30)
    d = d[keep & d.mid.notna() & d.mid_10s.notna() & d.spread_bps.notna()].copy()
    d["impact10"] = d.dir * (d.mid_10s - d.mid) / d.mid * 1e4
    d["realized10"] = d.spread_bps / 2 - d.impact10
    d["toxic"] = (d.realized10 < 0).astype(int)
    d["log_spread_bps"] = np.log(d.spread_bps.clip(lower=1e-3))
    d["spread_ticks_c"] = d.spread_ticks.clip(upper=20)
    for c in ("flow1", "flow10", "flow60"):
        d["s_" + c] = slog(d[c])
    for c, src in (("log_ntr10", "ntr10"), ("log_vol60", "vol60"), ("log_upd1", "upd1"), ("log_upd10", "upd10"),
                   ("log_since_bbo", "since_bbo_ms"), ("log_since_trade", "since_trade_ms")):
        d[c] = np.log1p(d[src])
    d["log_price"] = np.log(d.mid)
    for c in ("ret1", "ret10", "ret60", "ref_ret10", "ref_ret60"):
        d[c] = d[c].clip(-50, 50)
    d["night"] = path.stem.split("_")[-1]
    return d


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, C=1.0))


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=SEED)


def evaluate(model, test: pd.DataFrame) -> dict:
    p = model.predict_proba(test[FEATURES])[:, 1]
    y = test.toxic.to_numpy()
    cut = np.quantile(p, 0.8)
    hi = p >= cut
    base = y.mean()
    brier = np.mean((p - y) ** 2)
    return {
        "auc": roc_auc_score(y, p),
        "brier_skill": 1 - brier / (base * (1 - base)),
        "toxic_rate": base,
        "mean_pred": p.mean(),
        # Economics: realized spread (bps) a market maker would have earned on trades the
        # model flagged as riskiest 20% vs. the rest. A useful model separates these.
        "realized_top20": test.realized10.to_numpy()[hi].mean(),
        "realized_rest": test.realized10.to_numpy()[~hi].mean(),
        "realized_all": test.realized10.mean(),
    }


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    night_files = sorted(FEAT.glob("night_*.csv"))
    nights = {f.stem.split("_")[-1]: prepare(f, "night") for f in night_files}
    names = list(nights)
    all_n = pd.concat(nights.values())
    print(f"{len(names)} nights, {len(all_n):,} trades; toxic rate {all_n.toxic.mean():.1%}; "
          f"mean realized spread {all_n.realized10.mean():.2f} bps")
    print("toxic rate by night:", {k: f"{v.toxic.mean():.1%}" for k, v in nights.items()})

    rows = []
    fixed_train = pd.concat([nights[n] for n in names[:TRAIN_WINDOW]])
    fixed = {"logit": logit().fit(fixed_train[FEATURES], fixed_train.toxic),
             "gbm": gbm().fit(fixed_train[FEATURES], fixed_train.toxic)}
    coefs = {}
    for i in range(TRAIN_WINDOW, len(names)):
        test = nights[names[i]]
        roll_train = pd.concat([nights[n] for n in names[i - TRAIN_WINDOW:i]])
        roll = {"logit": logit().fit(roll_train[FEATURES], roll_train.toxic),
                "gbm": gbm().fit(roll_train[FEATURES], roll_train.toxic)}
        coefs[names[i]] = roll["logit"][-1].coef_[0]
        for kind, models in (("fixed", fixed), ("rolling", roll)):
            for mname, m in models.items():
                rows.append({"test_night": names[i], "nights_after_training": i - TRAIN_WINDOW + 1,
                             "scheme": kind, "model": mname, **evaluate(m, test)})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "toxicity_decay.csv", index=False)

    pd.set_option("display.width", 170)
    print("\nOUT-OF-SAMPLE RESULTS BY TEST NIGHT (AUC: 0.5 = coin flip)")
    piv = res.pivot_table(index=["test_night", "nights_after_training"], columns=["scheme", "model"], values="auc")
    print(piv.round(3).to_string())

    print("\nDECAY: fixed model's AUC vs. nights since training (OLS slope per night)")
    for mname in ("logit", "gbm"):
        x = res[(res.scheme == "fixed") & (res.model == mname)]
        lr = stats.linregress(x.nights_after_training, x.auc)
        print(f"  {mname:5s}: slope {lr.slope:+.4f} AUC/night (p={lr.pvalue:.2f}); "
              f"first test night {x.auc.iloc[0]:.3f}, last {x.auc.iloc[-1]:.3f}")

    print("\nFIXED vs ROLLING RETRAIN (paired over test nights)")
    for mname in ("logit", "gbm"):
        f = res[(res.scheme == "fixed") & (res.model == mname)].set_index("test_night")
        r = res[(res.scheme == "rolling") & (res.model == mname)].set_index("test_night")
        diff = r.auc - f.auc
        w = stats.wilcoxon(diff) if len(diff) >= 5 else None
        print(f"  {mname:5s}: rolling - fixed AUC mean {diff.mean():+.4f}, rolling better on {(diff > 0).sum()}/{len(diff)} "
              f"nights" + (f", Wilcoxon p={w.pvalue:.2f}" if w else ""))
        print(f"         calibration (fixed): predicted toxic rate {f.mean_pred.mean():.1%} vs actual {f.toxic_rate.mean():.1%}; "
              f"Brier skill fixed {f.brier_skill.mean():+.3f}, rolling {r.brier_skill.mean():+.3f}")

    print("\nECONOMICS (rolling GBM): realized spread a market maker earns, bps per trade")
    g = res[(res.scheme == "rolling") & (res.model == "gbm")]
    print(g[["test_night", "realized_top20", "realized_rest", "realized_all"]].round(2).to_string(index=False))
    t = stats.ttest_rel(g.realized_rest, g.realized_top20)
    print(f"  riskiest 20% avg {g.realized_top20.mean():.2f} bps vs rest {g.realized_rest.mean():.2f} bps "
          f"(paired t p={t.pvalue:.4f}, {len(g)} nights)")

    print("\nCOEFFICIENT DRIFT (logistic, standardized; each column = 3-night training window ending before that night)")
    cd = pd.DataFrame(coefs, index=FEATURES)
    cd["mean"] = cd.mean(axis=1)
    cd["sd"] = cd.drop(columns="mean").std(axis=1)
    cd["sign_flips"] = (np.sign(cd.drop(columns=["mean", "sd"])).nunique(axis=1) > 1)
    cd = cd.reindex(cd["mean"].abs().sort_values(ascending=False).index)
    cd.to_csv(RESULTS / "toxicity_coef_drift.csv")
    print(cd[["mean", "sd", "sign_flips"]].round(3).to_string())

    # Day -> night transfer.
    day_files = sorted(FEAT.glob("day_*.csv"))
    if day_files:
        print("\nDAY -> NIGHT TRANSFER (test night after all training data)")
        day = {f.stem.split("_")[-1]: prepare(f, "day") for f in day_files}
        trows = []
        for test_night in names:
            prior_days = [k for k in day if k < test_night]
            prior_nights = [n for n in names if n < test_night][-TRAIN_WINDOW:]
            if not prior_days or len(prior_nights) < TRAIN_WINDOW:
                continue
            dtrain = pd.concat([day[k] for k in prior_days]).sample(n=DAY_SAMPLE, random_state=SEED)
            ntrain = pd.concat([nights[n] for n in prior_nights])
            test = nights[test_night]
            for src, tr in (("day-trained", dtrain), ("night-trained", ntrain)):
                m = gbm().fit(tr[FEATURES], tr.toxic)
                trows.append({"test_night": test_night, "train": src, "train_days": ",".join(prior_days)
                              if src == "day-trained" else ",".join(prior_nights), **evaluate(m, test)})
        tr = pd.DataFrame(trows)
        tr.to_csv(RESULTS / "toxicity_day_to_night.csv", index=False)
        print(tr[["test_night", "train", "train_days", "auc", "brier_skill", "mean_pred", "toxic_rate"]]
              .round(3).to_string(index=False))
        print("  daytime toxic rate:", {k: f"{v.toxic.mean():.1%}" for k, v in day.items()})


if __name__ == "__main__":
    main()
