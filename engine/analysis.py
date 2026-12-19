from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sources as S

CONTEXT = {
    "^GSPC": "شاخص اصلی بورس آمریکا",
    "^IXIC": "بورس فناوری آمریکا (نزدک)",
    "NVDA": "شرکت انویدیا",
    "^VIX": "شاخص ترس بازار",
    "^TNX": "نرخ بهره ۱۰ ساله آمریکا",
    "^IRX": "نرخ بهره ۳ ماهه آمریکا",
    "DX-Y.NYB": "قدرت دلار",
    "CL=F": "نفت خام",
    "GC=F": "طلا",
    "^HSI": "بورس هنگ‌کنگ (چین)",
    "000001.SS": "بورس شانگهای (چین)",
    "ZW=F": "گندم",
    "NG=F": "گاز طبیعی",
}
RATES = ("^TNX", "^IRX")
STRESS = ["^VIX", "CL=F", "GC=F", "DX-Y.NYB", "ZW=F", "NG=F"]


def _safe_yf_download(tickers, years):
    if not tickers:
        return pd.DataFrame()
    try:
        raw = yf.download(
            tickers,
            period=f"{max(int(years), 1)}y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            group_by="column",
        )
        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" not in raw.columns.get_level_values(0):
                return pd.DataFrame()
            close = raw["Close"]
        else:
            if "Close" not in raw.columns:
                return pd.DataFrame()
            close = raw[["Close"]]
            if len(tickers) == 1:
                close.columns = [tickers[0]]
        if isinstance(close, pd.Series):
            close = close.to_frame(name=tickers[0])
        if not isinstance(close, pd.DataFrame) or close.empty:
            return pd.DataFrame()
        close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
        close = close.dropna(axis=1, how="all")
        return close
    except Exception:
        return pd.DataFrame()


def load_prices(target, years):
    is_fx = S.is_iran_free_usd(target)
    ctx_tickers = [t for t in CONTEXT if t != target]
    tickers = ctx_tickers if is_fx else [target] + ctx_tickers

    close = _safe_yf_download(tickers, years)
    fx_meta = None

    if is_fx:
        fx_res = S.load_iran_fx_series(years=years)
        if isinstance(fx_res, tuple) and len(fx_res) == 2:
            fx_series, fx_meta = fx_res
        elif isinstance(fx_res, pd.Series):
            fx_series = fx_res
            fx_meta = {"rate_irt": float(fx_series.iloc[-1]) if len(fx_series) else None, "source": "series"}
        else:
            raise ValueError("امکان دریافت سری زمانی نرخ دلار بازار آزاد وجود نداشت.")

        if fx_series is None or not isinstance(fx_series, pd.Series) or len(fx_series) == 0:
            raise ValueError("امکان دریافت سری زمانی نرخ دلار بازار آزاد وجود نداشت.")

        fx_series = fx_series.copy()
        fx_series.index = pd.to_datetime(fx_series.index).tz_localize(None).normalize()
        fx_series = fx_series[~fx_series.index.duplicated(keep="last")].sort_index()

        if close is None or not isinstance(close, pd.DataFrame) or close.empty:
            close = pd.DataFrame({target: fx_series})
        else:
            close = close[~close.index.duplicated(keep="last")].sort_index()
            union_idx = close.index.union(fx_series.index).sort_values()
            close = close.reindex(union_idx).ffill()
            close[target] = fx_series.reindex(union_idx).ffill()
        close = close.dropna(subset=[target])
    else:
        if (
            close is None
            or not isinstance(close, pd.DataFrame)
            or close.empty
            or target not in close.columns
            or close[target].dropna().empty
        ):
            raise ValueError("برای این نماد داده‌ای دریافت نشد.")
        close = close[~close.index.duplicated(keep="last")].sort_index()
        close = close.dropna(subset=[target]).ffill()

    return close, fx_meta


def heat(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build_features(close, target):
    c = close[target]
    f = pd.DataFrame(index=close.index)
    for n in (1, 3, 5, 10, 20):
        f[f"own_ret{n}"] = c.pct_change(n)
    f["own_sma10"] = c / c.rolling(10).mean() - 1
    f["own_sma50"] = c / c.rolling(50).mean() - 1
    f["own_heat"] = heat(c)
    f["own_vol20"] = c.pct_change().rolling(20).std()
    for t in close.columns:
        if t == target:
            continue
        s = close[t]
        if t in RATES:
            f[f"{t}_d5"], f[f"{t}_d20"] = s.diff(5), s.diff(20)
        else:
            f[f"{t}_r5"], f[f"{t}_r20"] = s.pct_change(5), s.pct_change(20)
    if "^VIX" in close and target != "^VIX":
        f["vix_level"] = close["^VIX"]
    if "^TNX" in close and "^IRX" in close:
        f["curve"] = close["^TNX"] - close["^IRX"]
    return f.replace([np.inf, -np.inf], np.nan)


def fit_predict(Xtr, ytr, Xte):
    gb = GradientBoostingClassifier(
        n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0
    ).fit(Xtr, ytr)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000)).fit(Xtr, ytr)
    return gb.predict_proba(Xte)[:, 1], lr.predict_proba(Xte)[:, 1]


def max_drop(curve):
    return float((curve / curve.cummax() - 1).min())


def load_hourly(target):
    if S.is_iran_free_usd(target):
        return None
    try:
        h = yf.download(target, period="10d", interval="1h", auto_adjust=True, progress=False)
        if h is None or not isinstance(h, pd.DataFrame) or h.empty:
            return None
        if isinstance(h.columns, pd.MultiIndex):
            h.columns = h.columns.get_level_values(0)
        if "Close" not in h:
            return None
        s = h["Close"].dropna()
        return s if len(s) > 12 else None
    except Exception:
        return None


def _at_or_before(s, ts):
    s2 = s[s.index <= ts]
    return float(s2.iloc[-1]) if len(s2) else None


def timeframes(c, hourly):
    rows = []
    if hourly is not None:
        old = _at_or_before(hourly, hourly.index[-1] - pd.Timedelta(hours=12))
        if old:
            rows.append(dict(name="۱۲ ساعت", change=float(hourly.iloc[-1]) / old - 1))
    last = float(c.iloc[-1])
    if len(c) > 2:
        rows.append(dict(name="۱ روز", change=last / float(c.iloc[-2]) - 1))
    for name, days in (("۱ ماه", 30), ("۶ ماه", 182), ("۱ سال", 365)):
        old = _at_or_before(c, c.index[-1] - pd.Timedelta(days=days))
        if old:
            rows.append(dict(name=name, change=last / old - 1))
    for r in rows:
        r["up"] = r["change"] > 0
    return rows


def compute(target, years, horizon=63, margin=0.04, fee=0.001, folds=4, test_share=0.4):
    close, fx_meta = load_prices(target, years)
    f = build_features(close, target)
    extra_res = S.load_extra(close, target, fx_meta=fx_meta)
    if not isinstance(extra_res, tuple) or len(extra_res) != 3:
        raise ValueError("خروجی نامعتبر از S.load_extra")
    extra, status, info = extra_res
    if extra is not None and isinstance(extra, pd.DataFrame) and not extra.empty:
        f = f.join(extra)
    c = close[target]
    fut = c.shift(-horizon)
    y = (fut > c).astype(float).where(fut.notna())
    ret = c.pct_change().shift(-1)
    data = f.join(y.rename("y")).dropna()
    if len(data) < 500:
        raise ValueError("داده‌ی کافی نیست. تعداد سال‌ها را بیشتر کنید.")
    Xd, yd = data.drop(columns="y"), data["y"].astype(int)

    n = len(Xd)
    edges = np.linspace(int(n * (1 - test_share)), n, folds + 1).astype(int)
    ps, ags, ths, idxs = [], [], [], []
    for i in range(folds):
        a, b = edges[i], edges[i + 1]
        tr_end = max(a - horizon, 60)
        rate = float(yd.iloc[:tr_end].mean())
        pg, pl = fit_predict(Xd.iloc[:tr_end], yd.iloc[:tr_end], Xd.iloc[a:b])
        ix = Xd.index[a:b]
        ps.append(pd.Series((pg + pl) / 2, index=ix))
        ags.append(pd.Series((pg > 0.5) & (pl > 0.5), index=ix))
        ths.append(pd.Series(rate + margin, index=ix))
        idxs.append(ix)
    p, agree, th = pd.concat(ps), pd.concat(ags), pd.concat(ths)
    smooth = p.rolling(5, min_periods=1).mean()
    pos = ((smooth > th) & agree).astype(int)
    r = ret.reindex(p.index).fillna(0)
    strat = pos * r - pos.diff().abs().fillna(0) * fee
    s_curve, h_curve = (1 + strat).cumprod(), (1 + r).cumprod()

    rows = []
    for k, ix in enumerate(idxs, 1):
        acc = float(((p.loc[ix] > 0.5).astype(int) == yd.loc[ix]).mean())
        base = float(max(yd.loc[ix].mean(), 1 - yd.loc[ix].mean()))
        rows.append(
            dict(
                period=k,
                start=ix[0].date(),
                end=ix[-1].date(),
                acc=acc,
                base=base,
                strat=float((1 + strat.loc[ix]).prod() - 1),
                hold=float((1 + r.loc[ix]).prod() - 1),
            )
        )
    folds_df = pd.DataFrame(rows)
    edge_folds = int((folds_df.acc > folds_df.base).sum())
    mean_edge = float((folds_df.acc - folds_df.base).mean())
    s_end, h_end = float(s_curve.iloc[-1]), float(h_curve.iloc[-1])
    dd_s, dd_h = max_drop(s_curve), max_drop(h_curve)
    reliable = edge_folds >= 3 and mean_edge >= 0.01 and (s_end > h_end or dd_s > dd_h * 0.7)
    synthetic = bool(S.is_iran_free_usd(target) and (fx_meta or {}).get("synthetic_history", True))
    if synthetic:
        reliable = False   # تاریخچه‌ی واقعی نداریم؛ آزمون مدل بی‌معناست

    feat_ok = f.dropna()
    last5 = feat_ok.iloc[-5:]
    pg, pl = fit_predict(Xd, yd, last5)
    p_today = float(((pg + pl) / 2).mean())
    agree_today = bool(pg[-1] > 0.5 and pl[-1] > 0.5)
    thr_today = float(yd.mean()) + margin

    if S.is_iran_free_usd(target) and fx_meta and fx_meta.get("rate_irt") is not None:
        price = float(fx_meta["rate_irt"])
        as_of = datetime.now(timezone.utc).date()
    else:
        price = float(c.iloc[-1])
        as_of = feat_ok.index[-1].date()

    sma50, sma200 = float(c.rolling(50).mean().iloc[-1]), float(c.rolling(200).mean().iloc[-1])
    vol20 = float(c.pct_change().rolling(20).std().iloc[-1])
    q05 = float(c.pct_change(20).quantile(0.05))

    tf = timeframes(c, load_hourly(target))
    n_up = sum(x["up"] for x in tf)
    ch = {x["name"]: x["change"] for x in tf}
    both_long_down = ch.get("۶ ماه", 0) < 0 and ch.get("۱ سال", 0) < 0
    tf_ok = (n_up / max(len(tf), 1) >= 0.6) and not both_long_down

    ctx = []
    for t in close.columns:
        if t == target or t not in CONTEXT:
            continue
        s = close[t].dropna()
        if len(s) < 30:
            continue
        if t in RATES:
            ctx.append(
                dict(
                    name=CONTEXT[t],
                    last=float(s.iloc[-1]),
                    change=float(s.iloc[-1] - s.iloc[-21]),
                    kind="rate",
                )
            )
        else:
            ctx.append(
                dict(
                    name=CONTEXT[t],
                    last=float(s.iloc[-1]),
                    change=float(s.iloc[-1] / s.iloc[-21] - 1),
                    kind="pct",
                )
            )

    stress = []
    for t in STRESS:
        if t not in close.columns or t == target or t not in CONTEXT:
            continue
        s = close[t].dropna()
        r5 = s.pct_change(5).dropna()
        if len(r5) < 100 or r5.std() == 0:
            continue
        z = float((r5.iloc[-1] - r5.mean()) / r5.std())
        stress.append(dict(name=CONTEXT[t], z=z, ch5=float(r5.iloc[-1]), abnormal=abs(z) > 2))
    vix_pct = None
    if "^VIX" in close.columns and target != "^VIX":
        v = close["^VIX"].dropna()
        vix_pct = float((v < v.iloc[-1]).mean())
    n_abn = sum(x["abnormal"] for x in stress)
    extreme = (vix_pct is not None and vix_pct > 0.9) or n_abn >= 3

    return dict(
        target=target,
        horizon=horizon,
        as_of=as_of,
        p_today=p_today,
        agree_today=agree_today,
        thr=thr_today,
        folds=folds_df,
        edge_folds=edge_folds,
        mean_edge=mean_edge,
        reliable=reliable,
        s_curve=s_curve,
        h_curve=h_curve,
        s_end=s_end,
        h_end=h_end,
        dd_s=dd_s,
        dd_h=dd_h,
        price=price,
        sma50=sma50,
        sma200=sma200,
        heat=float(feat_ok["own_heat"].iloc[-1]),
        vol20=vol20,
        vol_med=float(f["own_vol20"].median()),
        q05=q05,
        close=c,
        tf=tf,
        n_up=n_up,
        tf_total=len(tf),
        tf_ok=tf_ok,
        ctx=ctx,
        stress=stress,
        vix_pct=vix_pct,
        n_abn=n_abn,
        extreme=extreme,
        used=[CONTEXT[t] for t in close.columns if t != target and t in CONTEXT],
        status=status,
        info=info,
        synthetic_history=synthetic,
    )


def risk_plan(capital, risk_pct, stop_pct, q05, max_share=0.25, tranches=4):
    ideal = capital * (risk_pct / 100) / (stop_pct / 100)
    size = min(ideal, capital * max_share)
    return dict(
        size=size,
        per_tranche=size / tranches,
        capped=ideal > size,
        loss_at_stop=size * stop_pct / 100,
        loss_bad_month=size * abs(q05),
    )