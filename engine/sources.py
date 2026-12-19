"""منابع داده‌ی غیر از یاهو. هر منبع جدا و با مدیریت خطا؛ اگر یکی در دسترس نبود بقیه کار می‌کنند.

نکته‌ی مجوز: داده‌ی FRED عمداً استفاده نشده، چون شرایط استفاده‌ی آن آموزش مدل یادگیری ماشین با داده‌اش را ممنوع کرده است.
"""
import json
import os
import threading
import time
from datetime import datetime, timezone

import pandas as pd
import requests

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fa-IR,fa;q=0.9,en-US;q=0.8,en;q=0.7",
}
SLEEP = 5.5  # GDELT می‌خواهد بین درخواست‌ها حدود ۵ ثانیه فاصله باشد

_FX_LOCK = threading.Lock()
_FX_INFLIGHT = None
_FX_CACHE: dict[str, object] = {
    "rate_irt": None,
    "source": None,
    "expires_at": 0.0,
    "fetched_at": None,
    "error": None,
}
_FX_TTL_SECONDS = 45.0
_DATA_DIR = os.environ.get("IRAN_FX_DIR") or os.path.dirname(os.path.abspath(__file__))
_HISTORY_FILE = os.path.join(_DATA_DIR, "iran_fx_history.json")
_MANUAL_FX_FILE = os.path.join(_DATA_DIR, "iran_fx_manual.json")

CRYPTO_IDS = {
    "BTC-USD": "bitcoin",
    "ETH-USD": "ethereum",
    "SOL-USD": "solana",
    "XRP-USD": "ripple",
    "BNB-USD": "binancecoin",
    "DOGE-USD": "dogecoin",
    "ADA-USD": "cardano",
}

TONE_QUERIES = [
    ("تنش سیاسی و جنگ", "(war OR sanctions OR conflict OR terrorism) sourcelang:english"),
    ("شوک اقلیمی", "(drought OR flood OR heatwave OR wildfire OR hurricane) sourcelang:english"),
]


def is_crypto(t):
    return t in CRYPTO_IDS or (str(t).endswith("-USD") and not str(t).startswith("^"))


def is_iran_free_usd(t):
    return str(t).upper() in {"USD_FREE_IRT", "USDT_IRT", "USD_IRT"}


def safe(fn, *a):
    try:
        return fn(*a), None
    except Exception as e:  # noqa: BLE001
        return None, str(e)[:120]


def _get_json(url, params=None, headers=None, timeout=10):
    hdrs = dict(UA)
    if headers:
        hdrs.update(headers)
    r = requests.get(url, params=params, headers=hdrs, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _parse_positive_irt(val, unit=None):
    """unit: "rial" (تقسیم بر ۱۰)، "toman" (بدون تغییر) یا None (حدس از روی بزرگی عدد)."""
    if isinstance(val, dict):
        for k in ("lastPrice", "price", "latest", "bestSell", "bestBuy", "bidPrice", "askPrice"):
            if k in val and val[k] is not None:
                val = val[k]
                break
    num = float(str(val).replace(",", "").strip())
    if not pd.notna(num) or num <= 0:
        raise ValueError("نرخ نامعتبر")
    if unit == "rial":
        return num / 10.0
    if unit == "toman":
        return num
    if num > 1_500_000:  # حدس: به ریال برگشته
        num = num / 10.0
    return num


def _last_known():
    h = _load_history_map()
    return h[sorted(h)[-1]] if h else None


def _sanity_unit(num):
    """اگر عدد تازه نسبت به آخرین نرخ ثبت‌شده ۱۰ برابر کم یا زیاد بود، واحد را اصلاح می‌کند."""
    ref = _last_known()
    if not ref:
        return num
    for k in (1.0, 0.1, 10.0):
        if 0.5 <= num * k / ref <= 2.0:
            return num * k
    return num


def _fetch_wallex_usdt_irt(timeout=8):
    # تلاش اول: markets
    try:
        data = _get_json(
            "https://api.wallex.ir/v1/markets",
            headers={"Referer": "https://wallex.ir/", "Origin": "https://wallex.ir"},
            timeout=timeout,
        )
        symbols = ((data or {}).get("result") or {}).get("symbols") or {}
        for sym_key in ("USDTIRT", "USDT-IRT", "USDT_IRT"):
            if sym_key in symbols and isinstance(symbols[sym_key], dict):
                item = symbols[sym_key]
                stats = item.get("stats") or item
                for field in ("lastPrice", "bidPrice", "askPrice", "price"):
                    if stats.get(field) is not None:
                        return _parse_positive_irt(stats[field])
    except Exception:
        pass

    # تلاش دوم: currencies/stats
    data2 = _get_json(
        "https://api.wallex.ir/v1/currencies/stats",
        headers={"Referer": "https://wallex.ir/", "Origin": "https://wallex.ir"},
        timeout=timeout,
    )
    items = ((data2 or {}).get("result") or {})
    if isinstance(items, dict):
        for k, v in items.items():
            if "USDT" in str(k).upper() and isinstance(v, dict):
                for field in ("price", "lastPrice", "irtPrice", "toman"):
                    if v.get(field) is not None:
                        return _parse_positive_irt(v[field])
    raise ValueError("قیمت USDTIRT در والکس یافت نشد")


def _fetch_nobitex_usdt_irt(timeout=8):
    for base in ("https://api.nobitex.ir", "https://apiv2.nobitex.ir"):
        try:
            data = _get_json(
                f"{base}/market/stats",
                params={"srcCurrency": "usdt", "dstCurrency": "rls"},
                headers={"Referer": "https://nobitex.ir/", "Origin": "https://nobitex.ir"},
                timeout=timeout,
            )
            stats_all = (data or {}).get("stats") or {}
            stats = stats_all.get("usdt-rls") or stats_all.get("USDT-RLS") or stats_all.get("usdt-irt") or {}
            for field in ("latest", "bestSell", "bestBuy", "dayClose"):
                if stats.get(field) is not None:
                    return _parse_positive_irt(stats[field], unit="rial")
        except Exception:
            continue
    raise ValueError("دسترسی به API نوبیتکس برقرار نشد")


def _fetch_ramzinex_usdt_irt(timeout=8):
    endpoints = [
        ("https://publicapi.ramzinex.com/exchange/api/v1.0/exchange/orderbooks/11/buys_sells", "orderbook"),
        ("https://publicapi.ramzinex.com/exchange/api/v1.0/exchange/markets", "markets"),
    ]
    for url, mode in endpoints:
        try:
            data = _get_json(
                url,
                headers={
                    "Referer": "https://ramzinex.com/",
                    "Origin": "https://ramzinex.com",
                },
                timeout=timeout,
            )
            if mode == "orderbook":
                buys = (((data or {}).get("data") or {}).get("buys")) or []
                if buys and len(buys[0]) > 0:
                    return _parse_positive_irt(buys[0][0])
            else:
                m_list = (((data or {}).get("data") or {}).get("markets")) or ((data or {}).get("data")) or []
                if isinstance(m_list, list):
                    for m in m_list:
                        if not isinstance(m, dict):
                            continue
                        pair = str(m.get("pair") or m.get("name") or m.get("symbol") or "").upper()
                        if "USDT" in pair and ("IRR" in pair or "IRT" in pair or "RLS" in pair or "TMN" in pair):
                            for f in ("sell", "buy", "last_price", "price"):
                                if m.get(f) is not None:
                                    return _parse_positive_irt(m[f])
        except Exception:
            continue
    raise ValueError("دسترسی به API رمزینکس محدود شد (403 یا پاسخ نامعتبر)")


def _load_history_map() -> dict[str, float]:
    if not os.path.exists(_HISTORY_FILE):
        return {}
    try:
        with open(_HISTORY_FILE, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        out = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                try:
                    fv = float(v)
                    if fv > 0:
                        out[str(k)] = fv
                except (TypeError, ValueError):
                    continue
        return out
    except Exception:
        return {}


def _save_history_map(hist: dict[str, float]) -> None:
    try:
        ordered = dict(sorted(hist.items()))
        with open(_HISTORY_FILE, "w", encoding="utf-8") as fh:
            json.dump(ordered, fh, ensure_ascii=False, indent=2)
    except Exception:
        pass


def set_manual_iran_fx_rate(rate_irt: float) -> dict:
    """ثبت نرخ دستی بازار آزاد توسط کاربر برای مواقعی که دسترسی شبکه به صرافی‌ها مسدود است."""
    val = _parse_positive_irt(rate_irt)
    ts_now = datetime.now(timezone.utc).isoformat()
    payload = {"rate_irt": float(val), "updated_at": ts_now, "date": ts_now[:10]}
    with open(_MANUAL_FX_FILE, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    record_iran_fx_today(val)
    with _FX_LOCK:
        _FX_CACHE["rate_irt"] = float(val)
        _FX_CACHE["source"] = "نرخ دستی واردشده توسط کاربر"
        _FX_CACHE["fetched_at"] = ts_now
        _FX_CACHE["expires_at"] = time.monotonic() + _FX_TTL_SECONDS
        _FX_CACHE["error"] = None
    return {
        "rate_irt": float(val),
        "source": "نرخ دستی واردشده توسط کاربر",
        "fetched_at": ts_now,
        "stale": False,
        "error": None,
    }


def get_manual_iran_fx_rate() -> dict | None:
    """نرخ دستی از فایل iran_fx_manual.json؛ فیلدها: rate_irt و date (YYYY-MM-DD)."""
    if not os.path.exists(_MANUAL_FX_FILE):
        return None
    try:
        with open(_MANUAL_FX_FILE, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        val = float(raw.get("rate_irt"))
        if not val > 0:
            return None
        day = str(raw.get("date") or str(raw.get("updated_at") or "")[:10])
        try:
            age = (datetime.now(timezone.utc).date() - datetime.fromisoformat(day).date()).days
            stale = age > 3
        except Exception:
            stale = True
        return {
            "rate_irt": val,
            "source": f"نرخ دستی ({day or 'بدون تاریخ'})",
            "fetched_at": day or None,
            "stale": stale,
            "error": None,
        }
    except Exception:
        return None


def record_iran_fx_today(rate_irt: float, dt: datetime | None = None) -> None:
    if rate_irt is None or rate_irt <= 0:
        return
    day_str = (dt or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    with _FX_LOCK:
        hist = _load_history_map()
        hist[day_str] = round(float(rate_irt), 2)
        _save_history_map(hist)


def get_iran_free_usd_irt(force_refresh: bool = False) -> dict:
    """دریافت نرخ لحظه‌ای دلار بازار آزاد / تتر به تومان با کش TTL، Single-Flight و Fallback چندمنبعه‌ای."""
    global _FX_INFLIGHT

    now = time.monotonic()
    with _FX_LOCK:
        cached_rate = _FX_CACHE["rate_irt"]
        expires_at = float(_FX_CACHE["expires_at"] or 0.0)
        if not force_refresh and cached_rate is not None and now < expires_at:
            return {
                "rate_irt": float(cached_rate),
                "source": str(_FX_CACHE["source"]),
                "fetched_at": _FX_CACHE["fetched_at"],
                "stale": False,
                "error": _FX_CACHE.get("error"),
            }

        if _FX_INFLIGHT is not None:
            wait_event, holder = _FX_INFLIGHT
            is_leader = False
        else:
            wait_event = threading.Event()
            holder = object()
            _FX_INFLIGHT = (wait_event, holder)
            is_leader = True

    if not is_leader:
        wait_event.wait(timeout=12.0)
        with _FX_LOCK:
            if _FX_CACHE["rate_irt"] is not None:
                still_fresh = time.monotonic() < float(_FX_CACHE["expires_at"] or 0.0)
                return {
                    "rate_irt": float(_FX_CACHE["rate_irt"]),
                    "source": str(_FX_CACHE["source"]),
                    "fetched_at": _FX_CACHE["fetched_at"],
                    "stale": not still_fresh,
                    "error": _FX_CACHE.get("error"),
                }
        raise RuntimeError("دریافت نرخ بازار آزاد ایران ناموفق بود.")

    providers = [
        ("Wallex (USDT/IRT)", _fetch_wallex_usdt_irt),
        ("Nobitex (USDT/RLS)", _fetch_nobitex_usdt_irt),
        ("Ramzinex (USDT/IRT)", _fetch_ramzinex_usdt_irt),
    ]

    errors = []
    try:
        for src_name, fn in providers:
            try:
                rate_val = _sanity_unit(fn(timeout=7))
                ts_now = datetime.now(timezone.utc).isoformat()
                record_iran_fx_today(rate_val)
                with _FX_LOCK:
                    _FX_CACHE["rate_irt"] = rate_val
                    _FX_CACHE["source"] = src_name
                    _FX_CACHE["fetched_at"] = ts_now
                    _FX_CACHE["expires_at"] = time.monotonic() + _FX_TTL_SECONDS
                    _FX_CACHE["error"] = None
                return {
                    "rate_irt": float(rate_val),
                    "source": src_name,
                    "fetched_at": ts_now,
                    "stale": False,
                    "error": None,
                }
            except Exception as e:
                errors.append(f"{src_name}: {str(e)[:80]}")
                continue

        err_summary = " | ".join(errors) if errors else "نامشخص"

        manual = get_manual_iran_fx_rate()
        if manual is not None:
            manual["error"] = err_summary
            return manual

        with _FX_LOCK:
            if _FX_CACHE["rate_irt"] is not None:
                _FX_CACHE["error"] = err_summary
                return {
                    "rate_irt": float(_FX_CACHE["rate_irt"]),
                    "source": f"{_FX_CACHE['source']} (کش قدیمی)",
                    "fetched_at": _FX_CACHE["fetched_at"],
                    "stale": True,
                    "error": err_summary,
                }

        hist = _load_history_map()
        if hist:
            last_day = sorted(hist.keys())[-1]
            return {
                "rate_irt": float(hist[last_day]),
                "source": f"تاریخچه ذخیره شده ({last_day})",
                "fetched_at": last_day,
                "stale": True,
                "error": err_summary,
            }

        raise RuntimeError(f"هیچ‌یک از منابع نرخ بازار آزاد ایران در دسترس نبودند. ({err_summary})")
    finally:
        with _FX_LOCK:
            if _FX_INFLIGHT is not None and _FX_INFLIGHT[1] is holder:
                _FX_INFLIGHT = None
            wait_event.set()


def _tgju_usd_history(years):
    """تاریخچه‌ی واقعی دلار آزاد از TGJU، با بسته‌ی اختیاری yfinance-ir (ریال به تومان). اگر نصب نباشد خطا می‌دهد."""
    import yfinance_ir as yfi  # noqa: PLC0415

    h = yfi.Ticker("USD").history(period=f"{max(int(years), 1)}y")
    s = h["Close"].astype(float) / 10.0
    s.index = pd.to_datetime(h.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")].dropna().sort_index()


def load_iran_fx_series(years: int = 5) -> tuple[pd.Series, dict]:
    """سری زمانی روزانه‌ی دلار بازار آزاد (تومان).

    meta["synthetic_history"] اگر True باشد یعنی تاریخچه واقعی نیست (شکل منحنی از USDIRR=X یاهو و مقیاس‌شده تا نرخ امروز)
    و نباید برای مدل و سیگنال به آن اعتماد کرد.
    """
    now_dt = datetime.now(timezone.utc)
    end_ts = pd.Timestamp(now_dt.date())
    start_ts = end_ts - pd.DateOffset(years=int(years))

    try:
        live_info = get_iran_free_usd_irt()
        live_rate = float(live_info["rate_irt"])
    except Exception as e:
        live_info = {"rate_irt": None, "source": "ناموفق", "stale": True, "error": str(e)}
        live_rate = None
    meta = dict(live_info)
    meta["synthetic_history"] = True
    meta["history_source"] = None

    hist_map = _load_history_map()
    if live_rate is not None and not live_info.get("stale"):
        hist_map[end_ts.strftime("%Y-%m-%d")] = round(live_rate, 2)
        _save_history_map(hist_map)
    s_hist = pd.Series(
        {pd.to_datetime(k): float(v) for k, v in hist_map.items() if pd.to_datetime(k) >= start_ts}, dtype=float
    ).sort_index()

    # ۱) تاریخچه‌ی واقعی TGJU (اختیاری)
    try:
        t = _tgju_usd_history(years)
        if len(t) >= 520 and (live_rate is None or 0.8 <= float(t.iloc[-1]) / live_rate <= 1.25):
            if live_rate is not None:
                t.loc[end_ts] = live_rate
            meta.update(synthetic_history=False, history_source="TGJU (بسته‌ی yfinance-ir)")
            return t.sort_index().ffill().dropna(), meta
    except Exception:
        pass

    # ۲) تاریخچه‌ی واقعی ثبت‌شده توسط خود برنامه (هر روز یک نقطه)
    if len(s_hist) >= 520:
        full_idx = pd.date_range(start=s_hist.index.min(), end=end_ts, freq="B")
        s_out = s_hist.reindex(s_hist.index.union(full_idx)).ffill().reindex(full_idx).dropna()
        meta.update(synthetic_history=False, history_source="تاریخچه‌ی ثبت‌شده‌ی روزانه")
        return s_out, meta

    # ۳) پروکسی یاهو: شکل منحنی USDIRR=X با مقیاس نرخ امروز (غیرواقعی)
    try:
        import yfinance as yf

        yf_df = yf.download("USDIRR=X", period=f"{max(int(years), 5)}y", interval="1d", auto_adjust=True, progress=False)
        if yf_df is not None and not yf_df.empty and "Close" in yf_df:
            close_s = yf_df["Close"]
            if isinstance(close_s, pd.DataFrame):
                close_s = close_s.iloc[:, 0]
            close_s.index = pd.to_datetime(close_s.index).tz_localize(None).normalize()
            close_s = close_s.dropna().astype(float)
            if len(close_s) > 10:
                anchor_end = live_rate if live_rate is not None else (
                    float(s_hist.iloc[-1]) if len(s_hist) else float(close_s.iloc[-1]) / 10.0)
                pct = close_s.pct_change().fillna(0.0).clip(-0.15, 0.15)
                rel = (1.0 + pct).cumprod()
                rel = rel / float(rel.iloc[-1]) * anchor_end
                combined = pd.concat([rel[rel.index < s_hist.index.min()], s_hist]) if len(s_hist) else rel
                s_series = combined[~combined.index.duplicated(keep="last")].sort_index()
                if live_rate is not None:
                    s_series.loc[end_ts] = live_rate
                meta.update(synthetic_history=True, history_source="شکل منحنی از USDIRR=X یاهو (غیرواقعی)")
                return s_series.sort_index().ffill().dropna(), meta
    except Exception:
        pass

    if len(s_hist) == 0:
        raise ValueError("امکان ساخت سری زمانی نرخ دلار بازار آزاد ایران وجود نداشت.")
    full_idx = pd.date_range(start=s_hist.index.min(), end=end_ts, freq="B")
    s_out = s_hist.reindex(s_hist.index.union(full_idx)).ffill().reindex(full_idx).dropna()
    meta.update(synthetic_history=True, history_source="فقط چند نقطه‌ی ثبت‌شده")
    return s_out, meta


def fear_greed():
    """شاخص ترس و طمع کریپتو (Alternative.me)، روزانه از ۲۰۱۸."""
    j = _get_json("https://api.alternative.me/fng/", {"limit": 0, "format": "json"})
    rows = j["data"]
    s = pd.Series({pd.to_datetime(int(d["timestamp"]), unit="s").normalize(): float(d["value"]) for d in rows})
    return s.sort_index()


def coingecko_price(target):
    """قیمت لحظه‌ای از یک منبع مستقل برای مقایسه با یاهو (CoinGecko، بدون کلید)."""
    cid = CRYPTO_IDS.get(target)
    if not cid:
        raise ValueError("نماد پشتیبانی نمی‌شود")
    j = _get_json("https://api.coingecko.com/api/v3/simple/price", {"ids": cid, "vs_currencies": "usd"})
    return float(j[cid]["usd"])


def gdelt_tone(query, days=90):
    """میانگین لحن خبرهای جهانی درباره‌ی یک موضوع (GDELT). منفی‌تر یعنی خبرها تلخ‌تر."""
    j = _get_json(
        "https://api.gdeltproject.org/api/v2/doc/doc",
        {"query": query, "mode": "timelinetone", "format": "json", "timespan": f"{days}d"},
        timeout=30,
    )
    data = j["timeline"][0]["data"]
    s = pd.Series({pd.to_datetime(d["date"], format="%Y%m%dT%H%M%SZ"): float(d["value"]) for d in data})
    return s.sort_index()


def tone_summary(name, s):
    w = s.rolling(7, min_periods=5).mean().dropna()
    z = float((w.iloc[-1] - w.mean()) / w.std()) if len(w) > 10 and w.std() > 0 else 0.0
    return dict(name=name, recent=float(s.tail(7).mean()), base=float(s.mean()), z=z, flag=z < -2)


def load_extra(close, target, fx_meta=None):
    """برمی‌گرداند: (ویژگی‌های اضافه‌ی مدل، وضعیت منابع، اطلاعات نمایشی)."""
    ci = close.index.tz_localize(None) if getattr(close.index, "tz", None) is not None else close.index
    extra = pd.DataFrame(index=close.index)
    status = [dict(name="Yahoo Finance", role="قیمت همه‌ی بازارها، نرخ بهره، شاخص‌ها", ok=True, note="منبع اصلی بازارهای جهانی")]
    info = {}

    if is_iran_free_usd(target):
        meta = fx_meta or {}
        rate_irt = meta.get("rate_irt")
        src = meta.get("source", "بازار آزاد ایران")
        stale = bool(meta.get("stale", False))
        err = meta.get("error")
        status.append(
            dict(
                name="بازار آزاد / تتر به تومان",
                role="نرخ واقعی دلار آزاد / تتر (تومان)",
                ok=rate_irt is not None and not stale,
                note=(
                    f"{rate_irt:,.0f} تومان از {src}"
                    + (f" (کش قدیمی - خطا: {err})" if stale and err else (" (کش قدیمی)" if stale else " (لحظه‌ای)"))
                    if rate_irt is not None
                    else f"دریافت نشد ({err or 'نامشخص'})"
                ),
            )
        )
        info["iran_fx"] = meta
        syn = bool(meta.get("synthetic_history", True))
        status.append(dict(name="تاریخچه‌ی نرخ دلار آزاد", role="برای آموزش و آزمون مدل", ok=not syn,
                           note=(meta.get("history_source") or "نامشخص") + (" ← مدل اعتبار ندارد" if syn else "")))

    if is_crypto(target):
        fg, err = safe(fear_greed)
        if fg is None:
            status.append(dict(name="Alternative.me", role="شاخص ترس و طمع کریپتو", ok=False, note="دریافت نشد"))
        else:
            lag = fg.copy()
            lag.index = lag.index + pd.Timedelta(days=1)
            al = lag.reindex(lag.index.union(ci)).ffill().reindex(ci)
            used = float(al.notna().mean()) >= 0.85
            if used:
                extra["fear_greed"] = al.values
                extra["fg_chg7"] = al.diff(7).values
            info["fg"] = float(fg.iloc[-1])
            status.append(
                dict(
                    name="Alternative.me",
                    role="شاخص ترس و طمع کریپتو",
                    ok=True,
                    note="در مدل استفاده شد" if used else "فقط نمایش (سابقه‌ی کافی نیست)",
                )
            )

        cg, err = safe(coingecko_price, target)
        if cg is None:
            status.append(dict(name="CoinGecko", role="قیمت مستقل برای مقایسه", ok=False, note="دریافت نشد"))
        else:
            yprice = float(close[target].iloc[-1])
            diff = cg / yprice - 1
            info["cg_price"], info["cg_diff"] = cg, float(diff)
            good = abs(diff) < 0.02
            status.append(
                dict(
                    name="CoinGecko",
                    role="قیمت مستقل برای مقایسه",
                    ok=good,
                    note=f"اختلاف با یاهو {diff:+.2%}" + ("" if good else " (زیاد است، داده را بررسی کنید)"),
                )
            )

    tones = []
    for k, (name, q) in enumerate(TONE_QUERIES):
        if k:
            time.sleep(SLEEP)
        s, err = safe(gdelt_tone, q)
        if s is not None and len(s) > 20:
            tones.append(tone_summary(name, s))
    info["tones"] = tones
    status.append(
        dict(
            name="GDELT",
            role="لحن خبرهای جهانی (سیاست و اقلیم)",
            ok=bool(tones),
            note="فقط نمایش و هشدار" if tones else "دریافت نشد",
        )
    )
    return extra, status, info