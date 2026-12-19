"""ساخت خروجی JSON ساده برای وب‌اپ از نتیجه‌ی analysis.compute (منطق حکم نهایی اینجاست)."""
import datetime as dt
import math

import numpy as np
import pandas as pd

HZ_NAME = {21: "یک ماه آینده", 63: "سه ماه آینده", 126: "شش ماه آینده"}


def fg_label(v):
    return "ترس شدید" if v < 25 else "ترس" if v < 45 else "خنثی" if v <= 55 else "طمع" if v <= 75 else "طمع شدید"


def verdict(R, hz):
    p, thr, HL = R["p_today"], R["thr"], HZ_NAME[hz]
    if not R["reliable"]:
        return dict(color="amber", icon="⏸", title="فعلاً وارد نشوید",
                    text="مدل در امتحان‌های گذشته از یک حدس ساده بهتر نبود، پس به سیگنالش اعتماد نمی‌کنیم. صبرکردن هم یک تصمیم است."), False
    if R["extreme"]:
        return dict(color="red", icon="⚠", title="فعلاً صبر کنید",
                    text="بازارهای جهانی ترسیده‌اند یا شوک غیرعادی دارند. در چنین روزهایی ریسک بالاست."), False
    if not R["tf_ok"]:
        return dict(color="amber", icon="⏸", title="فعلاً صبر کنید",
                    text="قیمت در بازه‌های کوتاه و بلند هم‌جهت نیست. ورود در این حالت پرریسک است."), False
    if p > thr and R["agree_today"]:
        return dict(color="green", icon="✅", title="خرید تدریجی و کم‌حجم",
                    text=f"مدل، بازه‌ها و بازار هم‌نظرند. احتمال بالاتر بودن قیمت در {HL} حدود {p:.0%} است. قسطی و با حد ضرر وارد شوید."), True
    return dict(color="amber", icon="⏸", title="فعلاً صبر کنید",
                text=f"احتمال بالاتر بودن قیمت در {HL} فقط {p:.0%} است و برای خرید کافی نیست."), False


def tiles(R):
    t_model = ("✅", "قابل اعتماد") if R["reliable"] else ("⛔", "اعتماد نیست")
    if R["extreme"]:
        calm = ("⛔", "ترس بالا")
    elif R["vol20"] > R["vol_med"] * 1.2:
        calm = ("⚠", "پرنوسان")
    else:
        calm = ("✅", "آرام")
    return [
        dict(icon=t_model[0], big=t_model[1], small=f"مدل ({R['edge_folds']} از ۴ دوره بهتر از حدس)"),
        dict(icon="✅" if R["tf_ok"] else "⚠", big=f"{R['n_up']} از {R['tf_total']}", small="بازه‌ها صعودی‌اند"),
        dict(icon=calm[0], big=calm[1], small="حال‌وهوای بازار"),
    ]


def facts(R):
    price, s50, s200 = R["price"], R["sma50"], R["sma200"]
    if price > s50 and price > s200:
        trend = "قیمت بالاتر از میانگین ۵۰ و ۲۰۰ روزه است؛ **روند کلی صعودی**."
    elif price < s50 and price < s200:
        trend = "قیمت پایین‌تر از میانگین ۵۰ و ۲۰۰ روزه است؛ **روند کلی نزولی**."
    else:
        trend = "قیمت بین دو میانگین است؛ **روند مشخص نیست**."
    h = R["heat"]
    hs = ("**داغ**: کوتاه‌مدت زیاد بالا رفته و ممکن است استراحت یا ریزش کند." if h > 70 else
          "**سرد**: زیاد پایین آمده؛ گاهی برمی‌گردد، ولی ریزش هم می‌تواند ادامه پیدا کند." if h < 30 else "**معمولی**.")
    vs = "**بیشتر از معمول**، یعنی ریسک بالاتر." if R["vol20"] > R["vol_med"] * 1.2 else "**در حد معمول**."
    out = [f"**روند:** {trend} (میانگین یعنی متوسط قیمت چند ماه اخیر)",
           f"**داغی بازار ({h:.0f} از ۱۰۰):** {hs}",
           f"**نوسان:** روزی حدود {R['vol20']:.1%} بالا و پایین می‌شود؛ {vs}"]
    fg = R["info"].get("fg")
    if fg is not None:
        out.append(f"**ترس و طمع کریپتو ({fg:.0f} از ۱۰۰):** {fg_label(fg)}. وقتی همه می‌ترسند قیمت‌ها ناپایدارند و وقتی همه طمع دارند احتمال ریزش بیشتر است.")
    return out


def plan(buy_ok):
    if buy_ok:
        return ["مبلغ را از تب «چقدر بخرم؟» حساب کنید و در ۴ قسط، هفته‌ای یکی بخرید.",
                "همان روز اول حد ضرر را بنویسید.",
                "هر چند روز یک بار همین صفحه را ببینید؛ تحلیل خودکار به‌روز می‌شود.",
                "اگر دو ماه پشت‌سرهم سیگنال منفی شد یا به حد ضرر رسید، کم‌کم بفروشید."]
    return ["فعلاً وارد نشوید. فقط وقتی هر سه شرط با هم برقرار شد اقدام کنید: مدل قابل اعتماد باشد، بازه‌ها هم‌جهت باشند و بازار آرام باشد."]


def _pick(n, step):
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx


def curves(R):
    s, h = R["s_curve"], R["h_curve"]
    pk = _pick(len(s), 5)
    return dict(dates=[s.index[i].strftime("%Y-%m-%d") for i in pk],
                model=[round(100 * float(s.iloc[i]), 1) for i in pk],
                hold=[round(100 * float(h.iloc[i]), 1) for i in pk])


def prices(R):
    c = R["close"]
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    tail = c.index[-1100:]
    pk = _pick(len(tail), 4)
    ix = [tail[i] for i in pk]
    return dict(dates=[d.strftime("%Y-%m-%d") for d in ix], close=[float(c.loc[d]) for d in ix],
                sma50=[float(sma50.loc[d]) for d in ix], sma200=[float(sma200.loc[d]) for d in ix])


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, (pd.Timestamp, dt.date, dt.datetime)):
        return str(o)[:10]
    return o


UNITS = {"USD_FREE_IRT": "تومان"}


def shared_from(R):
    """بخش‌های جهانی که به خود بازار وابسته نیستند (برای حالت «فقط نرخ لحظه‌ای»)."""
    return dict(ctx=R["ctx"], stress=R["stress"], tones=R["info"].get("tones", []),
                vix_pct=R["vix_pct"], extreme=bool(R["extreme"]))


def build_live_only(name, ticker, generated_at, meta, shared=None, hz=63):
    """برای دلار آزاد وقتی تاریخچه‌ی واقعی نداریم: فقط نرخ لحظه‌ای، بدون مدل و سیگنال."""
    shared = shared or {}
    rate = meta.get("rate_irt")
    stale = bool(meta.get("stale"))
    notes = ["تاریخچه‌ی واقعی و بلندمدت نرخ دلار آزاد در دسترس نیست، پس مدل پیش‌بینی و سیگنال خرید برای این بازار اجرا نمی‌شود. "
             "فقط نرخ لحظه‌ای، ماشین‌حساب ریسک و وضعیت بازارهای جهانی نمایش داده می‌شود."]
    if stale:
        notes.append(f"نرخ لحظه‌ای از صرافی‌ها دریافت نشد و از «{meta.get('source', 'نامشخص')}» استفاده شده است؛ ممکن است قدیمی باشد.")
    notes.append("نرخ از قیمت تتر در صرافی‌های ایرانی گرفته می‌شود و با دلار آزاد کمی فرق دارد.")
    src = meta.get("source") or "نامشخص"
    day = str(meta.get("fetched_at") or "")[:10] or "—"
    out = dict(
        mode="live_only", name=name, ticker=ticker, horizon=hz, horizon_name=HZ_NAME[hz], generated_at=generated_at,
        as_of=day, price=rate, unit="تومان",
        verdict=dict(color="amber", icon="⏸", title="تحلیل مدل برای این بازار در دسترس نیست",
                     text="چون تاریخچه‌ی واقعی نرخ نداریم، سیگنال نمی‌دهیم. می‌توانید نرخ لحظه‌ای و ریسک را ببینید."),
        buy_ok=False,
        tiles=[dict(icon="💵", big=f"{rate:,.0f}" if rate else "—", small="نرخ فعلی (تومان)"),
               dict(icon="⛔", big="مدل غیرفعال", small="تاریخچه‌ی واقعی نیست"),
               dict(icon="⛔" if shared.get("extreme") else "✅", big="ترس بالا" if shared.get("extreme") else "آرام", small="بازارهای جهانی")],
        facts=[f"**منبع نرخ:** {src}", f"**تاریخ نرخ:** {day}" + (" (قدیمی)" if stale else "")],
        notes=notes, fx=meta,
        risk=dict(vol20=None, q05=None, suggested_stop=10.0),
        ctx=shared.get("ctx", []), stress=shared.get("stress", []), tones=shared.get("tones", []),
        vix_pct=shared.get("vix_pct"), extreme=bool(shared.get("extreme")), fg=None,
        status=[dict(name="صرافی‌های ایرانی (تتر)", role="نرخ لحظه‌ای دلار آزاد", ok=rate is not None and not stale, note=src),
                dict(name="تاریخچه‌ی نرخ دلار آزاد", role="برای آموزش و آزمون مدل", ok=False,
                     note=(meta.get("history_source") or "نامشخص") + " ← مدل اعتبار ندارد")],
        headlines=[], plan=["برای دلار آزاد فعلاً فقط نرخ لحظه‌ای را دنبال کنید و از ماشین‌حساب ریسک برای تعیین مبلغ استفاده کنید."], used=[],
    )
    return clean(out)


def build(R, name, ticker, hz, headlines, generated_at):
    meta = (R.get("info") or {}).get("iran_fx")
    if R.get("synthetic_history") and meta is not None:
        return build_live_only(name, ticker, generated_at, meta, shared_from(R), hz)
    V, buy_ok = verdict(R, hz)
    unit = UNITS.get(ticker, "")
    notes = []
    if meta:
        if meta.get("stale"):
            notes.append(f"نرخ لحظه‌ای از صرافی‌ها دریافت نشد و از «{meta.get('source', 'نامشخص')}» استفاده شده است.")
        notes.append(f"تاریخچه‌ی نرخ: {meta.get('history_source') or 'نامشخص'}. نرخ لحظه‌ای از قیمت تتر در صرافی‌های ایرانی گرفته می‌شود و با دلار آزاد کمی فرق دارد.")
    folds = [dict(period=int(r.period), start=str(r.start), end=str(r.end), better=bool(r.acc > r.base),
                  strat=float(r.strat), hold=float(r.hold)) for r in R["folds"].itertuples()]
    out = dict(
        name=name, ticker=ticker, horizon=hz, horizon_name=HZ_NAME[hz], generated_at=generated_at,
        as_of=str(R["as_of"]), price=float(R["price"]), verdict=V, buy_ok=buy_ok, tiles=tiles(R), facts=facts(R),
        p_today=float(R["p_today"]), thr=float(R["thr"]),
        tf=R["tf"], tf_ok=bool(R["tf_ok"]), n_up=int(R["n_up"]), tf_total=int(R["tf_total"]),
        folds=folds, edge_folds=int(R["edge_folds"]), mean_edge=float(R["mean_edge"]), reliable=bool(R["reliable"]),
        s_end=float(R["s_end"]), h_end=float(R["h_end"]), dd_s=float(R["dd_s"]), dd_h=float(R["dd_h"]),
        curves=curves(R), prices=prices(R),
        risk=dict(vol20=float(R["vol20"]), q05=float(R["q05"]),
                  suggested_stop=round(min(max(2.5 * R["vol20"] * 100, 2.0), 25.0), 1)),
        ctx=R["ctx"], stress=R["stress"], tones=R["info"].get("tones", []), vix_pct=R["vix_pct"],
        extreme=bool(R["extreme"]), fg=R["info"].get("fg"), status=R["status"], headlines=headlines,
        plan=plan(buy_ok), used=R["used"], unit=unit, notes=notes, fx=meta,
    )
    return clean(out)
