"""اجرای روزانه: برای هر بازار و هر افق، تحلیل را می‌سازد و JSON را در web/data می‌نویسد.

متغیر محیطی ONLY (مثلاً usd_ir): فقط همان بازار به‌روز می‌شود.
"""
import datetime as dt
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
import report  # noqa: E402
import sources as S  # noqa: E402
import yfinance as yf  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "data")
MARKETS = [
    ("btc", "بیت‌کوین", "BTC-USD"), ("eth", "اتریوم", "ETH-USD"), ("gold", "طلا", "GC=F"),
    ("silver", "نقره", "SI=F"), ("oil", "نفت خام", "CL=F"), ("nvda", "انویدیا", "NVDA"),
    ("spx", "شاخص بورس آمریکا", "^GSPC"), ("eurusd", "یورو به دلار", "EURUSD=X"),
    ("usd_ir", "دلار بازار آزاد (تومان)", "USD_FREE_IRT"),
]
HORIZONS = (21, 63, 126)
YEARS = 10


def retry(fn, tries=3, wait=20):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            print(f"  تلاش {i + 1} ناموفق: {str(e)[:100]}")
            if i == tries - 1:
                raise
            time.sleep(wait)


def install_caches():
    """هر منبع در یک اجرا فقط یک‌بار دریافت می‌شود."""
    orig_prices, orig_tone = A.load_prices, S.gdelt_tone
    orig_fg, orig_cg = S.fear_greed, S.coingecko_price
    memo, last = {}, {"t": 0.0}

    def cached(key, fn, *a, gap=0.0):
        if key not in memo:
            wait = gap - (time.time() - last["t"])
            if wait > 0:
                time.sleep(wait)
            try:
                memo[key] = ("ok", retry(lambda: fn(*a)))
            except Exception as e:  # noqa: BLE001
                memo[key] = ("err", e)
            last["t"] = time.time()
        kind, val = memo[key]
        if kind == "err":
            raise val
        return val.copy() if hasattr(val, "copy") else val

    A.load_prices = lambda t, y: cached(("p", t, y), orig_prices, t, y)
    S.gdelt_tone = lambda q, days=90: cached(("g", q, days), orig_tone, q, days, gap=5.5)
    S.fear_greed = lambda: cached(("fg",), orig_fg)
    S.coingecko_price = lambda t: cached(("cg", t), orig_cg, t)
    S.SLEEP = 0


def get_headlines(tk):
    if S.is_iran_free_usd(tk):
        return []
    try:
        out = []
        for it in yf.Ticker(tk).news[:6]:
            t = it.get("title") or (it.get("content") or {}).get("title")
            if t:
                out.append(t)
        return out
    except Exception:  # noqa: BLE001
        return []


def shared_from_files(out):
    """بخش‌های جهانی را از یک فایل موجود برمی‌دارد (وقتی فقط دلار آزاد را به‌روز می‌کنیم)."""
    for f in sorted(glob.glob(os.path.join(out, "*_63.json"))):
        if os.path.basename(f).startswith("usd_ir"):
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
            return dict(ctx=d.get("ctx", []), stress=d.get("stress", []), tones=d.get("tones", []),
                        vix_pct=d.get("vix_pct"), extreme=d.get("extreme", False))
        except Exception:  # noqa: BLE001
            continue
    return None


def write(out, mid, hz, data):
    with open(os.path.join(out, f"{mid}_{hz}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def run_normal(out, mid, name, tk, horizons, years, now, shared_box):
    ok = 0
    headlines = get_headlines(tk)
    for hz in horizons:
        print(f"== {name} ({tk}) افق {hz}")
        try:
            R = A.compute(tk, years, horizon=hz)
            if not shared_box and not R.get("synthetic_history"):
                shared_box.update(report.shared_from(R))
            write(out, mid, hz, report.build(R, name, tk, hz, headlines, now))
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"  خطا: {str(e)[:200]} (فایل قبلی، اگر بود، نگه داشته شد)")
    return ok


def run_fx(out, mid, name, tk, horizons, years, now, shared_box):
    """دلار آزاد: اگر تاریخچه‌ی واقعی داریم مثل بقیه؛ وگرنه فقط نرخ لحظه‌ای."""
    real, meta = False, None
    try:
        _, meta = S.load_iran_fx_series(years)
        real = not meta.get("synthetic_history", True)
    except Exception as e:  # noqa: BLE001
        print(f"  سری دلار آزاد ساخته نشد: {str(e)[:150]}")
        try:
            meta = S.get_iran_free_usd_irt()
            meta["synthetic_history"], meta["history_source"] = True, "در دسترس نیست"
        except Exception as e2:  # noqa: BLE001
            print(f"  نرخ لحظه‌ای هم دریافت نشد: {str(e2)[:150]}")
    if real:
        return run_normal(out, mid, name, tk, horizons, years, now, shared_box)
    if meta is None or meta.get("rate_irt") is None:
        print("  هیچ نرخی برای دلار آزاد نیست؛ این بازار رد شد.")
        return 0
    print(f"== {name}: فقط نرخ لحظه‌ای (تاریخچه‌ی واقعی نیست)")
    shared = dict(shared_box) if shared_box else shared_from_files(out)
    write(out, mid, 63, report.build_live_only(name, tk, now, meta, shared, 63))
    for hz in horizons:   # فایل‌های قدیمیِ افق‌های دیگر نباید بمانند
        if hz != 63:
            try:
                os.remove(os.path.join(out, f"{mid}_{hz}.json"))
            except FileNotFoundError:
                pass
    return 1


def main(markets=MARKETS, horizons=HORIZONS, years=YEARS, out=OUT, only=None):
    os.makedirs(out, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    only = only if only is not None else os.environ.get("ONLY", "").strip()
    todo = [m for m in markets if not only or m[0] in only.split(",")]
    ok_count, shared_box, fx = 0, {}, []
    for mid, name, tk in todo:
        if S.is_iran_free_usd(tk):
            fx.append((mid, name, tk))
            continue
        ok_count += run_normal(out, mid, name, tk, horizons, years, now, shared_box)
    for mid, name, tk in fx:
        ok_count += run_fx(out, mid, name, tk, horizons, years, now, shared_box)

    idx = []   # فهرست همیشه از همه‌ی بازارها ساخته می‌شود، حتی اگر فقط یکی به‌روز شده باشد
    for mid, name, tk in markets:
        hzs = [h for h in horizons if os.path.exists(os.path.join(out, f"{mid}_{h}.json"))]
        if hzs:
            idx.append(dict(id=mid, name=name, ticker=tk, horizons=hzs))
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(dict(generated_at=now, markets=idx, hz_names={str(k): v for k, v in report.HZ_NAME.items()}),
                  f, ensure_ascii=False, separators=(",", ":"))
    print(f"تمام شد: {ok_count} فایل ساخته شد.")
    return ok_count


if __name__ == "__main__":
    install_caches()
    sys.exit(0 if main() > 0 else 1)
