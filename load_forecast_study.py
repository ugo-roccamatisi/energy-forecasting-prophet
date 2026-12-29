"""Is Prophet a good forecaster of electricity demand? (article: report/article_electricity.pdf)

Hourly demand of PJM East, 2002-2018. Two problems:
  years ahead   only the calendar is known (training up to 1 January 2016, test up to August 2018)
  day ahead     the demand of the previous days is also known, 24 hours are forecast at once

Data: PJME_hourly.csv from https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption
  python load_forecast_study.py            # the two problems, about 10 minutes
  python load_forecast_study.py --years    # also forecasts each year from 2011 to 2017
"""
import argparse
import logging

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd
from prophet import Prophet

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
SPLIT = "2016-01-01"


# ---------------------------------------------------------------- data
def load(path="PJME_hourly.csv"):
    """Regular hourly series. Timestamps mark the END of the hour: 00:00 belongs to the previous day."""
    s = pd.read_csv(path, parse_dates=["Datetime"]).groupby("Datetime").PJME_MW.mean().sort_index()
    grid = pd.date_range(s.index[0], s.index[-1], freq="h")
    df = pd.DataFrame({"y": s.reindex(grid)})
    df["real"] = df.y.notna()                               # clock changes: filled, never scored
    df["y"] = df.y.interpolate()
    start = df.index - pd.Timedelta(hours=1)
    df["day"], df["hour"], df["dow"] = start.normalize(), start.hour, start.dayofweek
    df["doy"] = start.dayofyear - 1 + start.hour / 24
    off = holidays.US(years=range(2002, 2020))
    off = pd.DatetimeIndex([d for d, n in off.items() if any(k in n for k in (
        "New Year", "Memorial", "Independence", "Labor", "Thanksgiving", "Christmas"))])
    df["off"] = df.day.isin(off).astype(int)
    return df


def fourier(phase, order):
    a = 2 * np.pi * np.asarray(phase)[:, None] * np.arange(1, order + 1)
    return np.concatenate([np.sin(a), np.cos(a)], 1)


# ---------------------------------------------------------------- years ahead: calendar only
def last_year(df, train, test):
    """Same hour of the same weekday, 52 weeks earlier (or 104, 156...) within the training period."""
    k = np.ceil((test.index - train.index[-1]) / pd.Timedelta(days=364)).astype(int)
    return df.y.reindex(test.index - k * pd.Timedelta(days=364)).values


def calendar_table(train, test, years=5):
    """Mean of the same hour, day type and season (31-day window) over the last years."""
    tr = train[train.index > train.index[-1] - pd.Timedelta(days=round(365.25 * years))]
    kind = lambda d: np.where((d.dow == 6) | (d.off == 1), 2, np.where(d.dow == 5, 1, 0))
    total, count = np.zeros((3, 24, 366)), np.zeros((3, 24, 366))
    pos = (kind(tr), tr.hour.values, tr.doy.astype(int).values)
    np.add.at(total, pos, tr.y.values)
    np.add.at(count, pos, 1)
    wide = lambda a: sum(np.roll(a, k, axis=2) for k in range(-15, 16))
    return (wide(total) / wide(count))[kind(test), test.hour.values, test.doy.astype(int).values]


def calendar_design(d, interactions=True):
    day, year = fourier(d.hour / 24, 6), fourier(d.doy / 365.25, 4)
    dow = np.eye(7)[d.dow][:, 1:]
    off, rest = d.off.values[:, None], ((d.dow >= 5) | (d.off == 1)).values[:, None].astype(float)
    parts = [np.ones((len(d), 1)), day, year, dow, off]
    if interactions:                                        # the shape of the day changes with season and day type
        parts += [(day[:, :, None] * year[:, None, :]).reshape(len(d), -1), day * rest, year * rest,
                  (day[:, :, None] * dow[:, None, :]).reshape(len(d), -1)]
    return np.concatenate(parts, 1)


def ridge(a, b, lam=10.0):
    return np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ b)


def calendar_regression(train, test, years=5, interactions=True):
    tr = train[train.index > train.index[-1] - pd.Timedelta(days=round(365.25 * years))]
    coef = ridge(calendar_design(tr, interactions), np.log(tr.y.values))
    return np.exp(calendar_design(test, interactions) @ coef)


GBM = dict(objective="l2", learning_rate=.05, num_leaves=31, min_child_samples=100, subsample=.7, subsample_freq=1,
           colsample_bytree=.8, verbose=-1, n_jobs=1)


def calendar_gbm(train, test, years=5, trees=300, seed=0):
    tr = train[train.index > train.index[-1] - pd.Timedelta(days=round(365.25 * years))]
    cols = ["hour", "dow", "doy", "off"]
    m = lgb.LGBMRegressor(n_estimators=trees, random_state=seed, **GBM).fit(tr[cols], np.log(tr.y))
    return np.exp(m.predict(test[cols]))


def prophet(train, test, off=False, seasons=False, scale=.05):
    """seasons: one daily profile per season and day type instead of a single one for the whole year."""
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=not seasons,
                seasonality_mode="multiplicative", changepoint_prior_scale=scale, uncertainty_samples=0)
    if off:
        m.add_country_holidays(country_name="US")

    def frame(d):
        f = pd.DataFrame({"ds": d.index, "y": d.y.values})
        if seasons:
            quarter = (d.day.dt.month.values % 12) // 3
            rest = (d.dow.values >= 5) | (d.off.values == 1)
            for q in range(4):
                for r in (0, 1):
                    f[f"q{q}r{r}"] = (quarter == q) & (rest == bool(r))
        return f
    if seasons:
        for q in range(4):
            for r in (0, 1):
                m.add_seasonality(name=f"day_q{q}r{r}", period=1, fourier_order=6, condition_name=f"q{q}r{r}")
    m.fit(frame(train[train.real]))
    return m.predict(frame(test)).yhat.values


# ---------------------------------------------------------------- day ahead: the previous days are known
def daily(df):
    """Days x 24 hours."""
    n = len(df) // 24
    assert (df.hour.values[:n * 24].reshape(n, 24) == np.arange(24)).all()
    return df.y.values[:n * 24].reshape(n, 24), pd.DatetimeIndex(df.day.values[:n * 24:24])


def day_ahead(df, split=SPLIT, trees=600, seeds=(0,), first="2007-01-01"):
    """Every forecast is made at midnight for the 24 hours that follow. Returns {name: (days, 24)}, test days."""
    y, days = daily(df)
    ly = np.log(y)
    info = df.groupby("day")[["dow", "off"]].first().reindex(days)
    off = info.off.values
    i_test = np.where(days >= split)[0]
    i_train = np.where((days >= first) & (days < split))[0]
    out = {"same hour, day before": y[i_test - 1], "same hour, week before": y[i_test - 7]}
    base = df.iloc[:len(days) * 24]
    prof = calendar_design(base).reshape(len(days), 24, -1)

    # one linear regression per hour: last two days, same day of the previous week, calendar
    def design(i, h):
        year = fourier(days[i].dayofyear / 365.25, 4)
        kind = np.concatenate([np.eye(7)[info.dow.values[i]][:, 1:], off[i][:, None], off[i - 1][:, None], off[i - 7][:, None]], 1)
        last = ly[i - 1][:, [23]]
        return np.concatenate([np.ones((len(i), 1)), ly[i - 1], ly[i - 2], ly[i - 7][:, [h]], ly[i - 7].mean(1, keepdims=True), year, kind,
                               (last[:, :, None] * year[:, None, :]).reshape(len(i), -1), last * kind], 1)
    out["linear regression"] = np.exp(np.stack([design(i_test, h) @ ridge(design(i_train, h), ly[i_train, h], .01) for h in range(24)], 1))

    def table(i):
        h = np.tile(np.arange(24), len(i))
        r = np.repeat(i, 24)
        f = {"hour": h, "dow": info.dow.values[r], "doy": days.dayofyear.values[r], "off": off[r], "off_before": off[r - 1],
             "off_week": off[r - 7]}
        for k in (1, 2, 3, 7, 14):
            f[f"lag{k}"] = ly[r - k, h]
        for k in (1, 2, 7):
            f[f"mean{k}"] = ly[r - k].mean(1)
        for q in range(24):                                 # shape of the two previous days
            f[f"last{q}"] = ly[r - 1, q] - ly[r - 1, 23]
            f[f"prev{q}"] = ly[r - 2, q] - ly[r - 1, 23]
        f["level"] = ly[r - 1, 23]
        f["week"] = f["lag7"] - ly[r - 7].mean(1)
        f["max1"], f["min1"] = ly[r - 1].max(1), ly[r - 1].min(1)
        f["ramp"] = ly[r - 1, 23] - ly[r - 2, 23]
        return pd.DataFrame(f)
    # target: change from the last value known (trees do not extrapolate a level)
    a, b = table(i_train), table(i_test)
    t = ly[i_train].ravel() - a["level"]
    for s in seeds:
        m = lgb.LGBMRegressor(n_estimators=trees, random_state=s, **GBM).fit(a, t)
        out["LightGBM", s] = np.exp(m.predict(b) + b["level"].values).reshape(-1, 24)
    return out, days[i_test]


def corrected(pred, y, days_index):
    """Calendar forecast shifted by its own mean error of the previous day (log scale). pred covers day-1 too."""
    err = np.log(y[days_index - 1]) - np.log(pred[:-1])
    return pred[1:] * np.exp(err.mean(1, keepdims=True))


def mape(p, y):
    return 100 * np.mean(np.abs(p - y) / y)


def years_ahead(df, start, end, seeds=5):
    train, test = df[df.index <= start], df[(df.index > start) & (df.index <= end)]
    out = {"last year repeated": [last_year(df, train, test)], "table of averages": [calendar_table(train, test, 3)],
           "linear regression, single daily profile": [calendar_regression(train, test, 3, False)],
           "linear regression": [calendar_regression(train, test, 3)],
           "LightGBM": [calendar_gbm(train, test, 3, 100, s) for s in range(seeds)],
           "Prophet, default": [prophet(train, test)], "Prophet, holidays": [prophet(train, test, off=True)],
           "Prophet, holidays and seasonal profiles": [prophet(train, test, off=True, seasons=True)]}
    return out, test


def report(title, forecasts, y, real):
    print("\n" + title)
    for name, preds in forecasts.items():
        e = [np.abs(p - y)[real] for p in preds]
        print(f"  {name:42s} MAPE {np.mean([100 * np.mean(a / y[real]) for a in e]):5.2f} %   "
              f"MAE {np.mean([a.mean() for a in e]):5.0f} MW   RMSE {np.mean([np.sqrt((a ** 2).mean()) for a in e]):5.0f} MW")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--years", action="store_true")
    args = p.parse_args()
    df = load()
    long, test = years_ahead(df, pd.Timestamp(SPLIT), df.index[-1])
    report("Years ahead, January 2016 to August 2018", long, test.y.values, test.real.values)

    y, days = daily(df)
    raw, test_days = day_ahead(df, trees=1500, seeds=range(5))
    i = np.searchsorted(days, test_days)
    short = {k: [v] for k, v in raw.items() if not isinstance(k, tuple)}
    short["LightGBM"] = [v for k, v in raw.items() if isinstance(k, tuple)]
    for name in ("Prophet, default", "Prophet, holidays and seasonal profiles"):
        cal = long[name][0].reshape(-1, 24)                 # the first test day has no forecast for the day before
        short[name + ", corrected"] = [np.concatenate([cal[:1], corrected(cal, y, i[1:])])]
    report("Day ahead, same days", short, y[i], df.real.values[:len(days) * 24].reshape(-1, 24)[i])

    if args.years:
        for year in range(2011, 2018):
            f, test = years_ahead(df, pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01"), 1)
            report(f"Year {year}, forecast from the previous years", f, test.y.values, test.real.values)


if __name__ == "__main__":
    main()
