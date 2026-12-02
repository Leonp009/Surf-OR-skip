"""Surf or Skip: builds the daily app page (site/index.html) from the latest Open-Meteo forecast.
Runs every day on GitHub Actions. Models were trained in my Colab notebook."""
import json, os
import numpy as np
import pandas as pd
import requests
import lightgbm as lgb

cfg = json.load(open("models/config.json"))
app_cols, wind_cols = cfg["app_cols"], cfg["wind_cols"]
LO, HI, MAXWIND = cfg["LO"], cfg["HI"], cfg["MAXWIND"]
KMIN, KMAX, GMAX = cfg["KMIN"], cfg["KMAX"], cfg["GMAX"]
LAT, LON = cfg["LAT"], cfg["LON"]

surf_model = lgb.Booster(model_file="models/surf_model.txt")
speed_model = lgb.Booster(model_file="models/wind_speed_model.txt")
gust_model = lgb.Booster(model_file="models/wind_gust_model.txt")
# the page template is split in three parts (style, page, script) to keep the files small
APP_TEMPLATE = "".join(open(f"template/{n}").read() for n in ["1_style.html", "2_page.html", "3_script.html"])


def wind_features(d):
    W = pd.DataFrame(index=d.index)
    W["app_wind"] = d["wind_speed_10m"]
    W["app_gust"] = d["wind_gusts_10m"]
    W["app_dir_sin"] = np.sin(np.deg2rad(d["wind_direction_10m"]))
    W["app_dir_cos"] = np.cos(np.deg2rad(d["wind_direction_10m"]))
    W["app_onshore"] = np.cos(np.deg2rad(d["wind_direction_10m"] - 315)) * d["wind_speed_10m"]
    W["app_pressure"] = d["pressure_msl"]
    W["app_pressure_change_24h"] = d["pressure_msl"] - d["pressure_msl"].shift(24)
    W["app_wave_height"] = d["wave_height"]
    W["month_sin"] = np.sin(2 * np.pi * W.index.month / 12)
    W["month_cos"] = np.cos(2 * np.pi * W.index.month / 12)
    W["hour"] = W.index.hour
    return W


import time

def get_json(url, params, tries=4):
    """Fetch JSON from Open-Meteo; retry a few times if the server is slow."""
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            print(f"Attempt {i+1} failed: {e}")
            if i == tries - 1:
                raise
            time.sleep(20 * (i + 1))

# ---------- 1) latest forecast: yesterday + next 7 days ----------
p = {"latitude": LAT, "longitude": LON, "past_days": 1, "forecast_days": 7, "timezone": "GMT"}
waves = get_json("https://marine-api.open-meteo.com/v1/marine",
                 {**p, "hourly": "wave_height,wave_period,wave_direction"})
weather = get_json("https://api.open-meteo.com/v1/forecast",
                   {**p, "hourly": "wind_speed_10m,wind_direction_10m,pressure_msl,wind_gusts_10m",
                    "daily": "sunrise,sunset", "wind_speed_unit": "ms"})
f = pd.DataFrame(waves["hourly"]).merge(pd.DataFrame(weather["hourly"]), on="time")
f["time"] = pd.to_datetime(f["time"])
f = f.set_index("time")

# daylight: only hours that start after sunrise and end before sunset (no kiting or surfing in the dark)
sun = pd.DataFrame({"rise": pd.to_datetime(weather["daily"]["sunrise"]),
                    "set": pd.to_datetime(weather["daily"]["sunset"])},
                   index=pd.to_datetime(weather["daily"]["time"]).date)
day_of = f.index.date
f["daylight"] = [(t >= sun.loc[d, "rise"]) and (t + pd.Timedelta("1h") <= sun.loc[d, "set"])
                 if d in sun.index else False for t, d in zip(f.index, day_of)]

# ---------- 2) same features as in step 8 + my model ----------
F = pd.DataFrame(index=f.index)
F["app_wave_height"] = f["wave_height"]
F["app_wave_period"] = f["wave_period"]
F["app_wave_dir_sin"] = np.sin(np.deg2rad(f["wave_direction"]))
F["app_wave_dir_cos"] = np.cos(np.deg2rad(f["wave_direction"]))
F["app_wind_speed"] = f["wind_speed_10m"]
F["app_wind_dir_sin"] = np.sin(np.deg2rad(f["wind_direction_10m"]))
F["app_wind_dir_cos"] = np.cos(np.deg2rad(f["wind_direction_10m"]))
F["app_wind_onshore"] = np.cos(np.deg2rad(f["wind_direction_10m"] - 315)) * f["wind_speed_10m"]
F["app_pressure"] = f["pressure_msl"]
F["app_pressure_change_24h"] = f["pressure_msl"] - f["pressure_msl"].shift(24)
F["month_sin"] = np.sin(2 * np.pi * F.index.month / 12)
F["month_cos"] = np.cos(2 * np.pi * F.index.month / 12)
F["hour"] = F.index.hour
F = F.dropna(subset=["app_wave_height", "app_wind_speed"])
F["model"] = surf_model.predict(F[app_cols])
F["wave_dir"] = f["wave_direction"]
F["wind_dir"] = f["wind_direction_10m"]
F["gust"] = f["wind_gusts_10m"]
FW = wind_features(f).loc[F.index]                       # wind features from step 24
F["k_speed"] = speed_model.predict(FW[wind_cols])                     # my wind model (m/s)
F["k_gust"] = gust_model.predict(FW[wind_cols])
F["daylight"] = f["daylight"]

# ---------- 3) surf rating per hour (0-100%), a rule of thumb on top of the model ----------
wave_s = np.interp(F["model"], [0.3, 0.8, 1.1, 1.8, 2.5, 3.2], [0, 0.5, 1, 1, 0.4, 0])
wind_s = np.interp(F["app_wind_speed"], [0, 3, 6, 8, 12], [1, 1, 0.75, 0.5, 0])
onshore = np.clip(np.cos(np.deg2rad(F["wind_dir"] - 315)), 0, None)
dir_s = 1 - 0.4 * onshore * np.clip(F["app_wind_speed"] / 8, 0, 1)
per_s = np.interp(F["app_wave_period"], [2.5, 4, 6, 8], [0.6, 0.8, 1, 1])
F["score"] = (100 * wave_s * wind_s * dir_s * per_s).round()

# ---------- 3b) kite rating per hour (0-100%), based on MY WIND MODEL ----------
KN = 1.944                                                     # m/s -> knots
kn, gkn = F["k_speed"] * KN, F["k_gust"] * KN
side = np.cos(np.deg2rad(F["wind_dir"] - 315))                  # +1 onshore, 0 cross-shore, -1 offshore
k_wind = np.interp(kn, [KMIN - 4, KMIN, KMIN + 4, KMAX - 4, KMAX, KMAX + 6], [0, 0.5, 1, 1, 0.6, 0])
k_dir = np.interp(side, [-1, -0.5, -0.2, 0.5, 1], [0, 0.3, 1, 1, 0.8])  # offshore = 0, near-offshore = marginal
k_gust = np.interp(gkn - kn, [6, 10, 16], [1, 0.8, 0.4])
F["kite"] = (100 * k_wind * k_dir * k_gust).round()
F["kite_ok"] = (kn >= KMIN) & (kn <= KMAX) & (gkn <= GMAX) & (side >= -0.5)   # the tested rule from step 25

# ---------- 4) Belgian time, one card per day ----------
F.index = F.index.tz_localize("UTC").tz_convert("Europe/Brussels")
today = pd.Timestamp.now(tz="Europe/Brussels").normalize()
F = F[F.index >= today]

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
def compass(deg): return COMPASS[int(((deg % 360) + 22.5) // 45) % 8]
def circ_mean(deg): return float(np.degrees(np.arctan2(np.sin(np.deg2rad(deg)).mean(),
                                                       np.cos(np.deg2rad(deg)).mean())) % 360)
def wind_type(deg):
    c = np.cos(np.deg2rad(deg - 315))
    return "onshore" if c > 0.5 else ("offshore" if c < -0.5 else "cross-shore")

days = []
for i, (date, g) in enumerate(F.groupby(F.index.date)):
    s = g[(g.index.hour >= 9) & (g.index.hour <= 17) & g["daylight"].astype(bool)]   # 9:00-18:00, daylight only
    if len(s) < 3:
        continue
    model_h, app_h, wind = s["model"].mean(), s["app_wave_height"].mean(), s["app_wind_speed"].mean()
    surf = (LO <= model_h <= HI) and wind < MAXWIND           # the tested rule from step 13
    roll = s["score"].rolling(3).mean()
    end = roll.idxmax()
    best = f"{end.hour - 2:02d}:00–{end.hour + 1:02d}:00"
    score = int(round(roll.max()))
    if surf:
        text = f"Go surf! Best window {best}." if score >= 60 else f"Surfable, but not epic. Best window {best}."
    elif model_h < LO:
        text = "Too small: the waves stay under 0.8 m."
    elif model_h > HI:
        text = "Too big and stormy: stay on the beach."
    else:
        text = "Too windy: the waves will be messy."
    wd = circ_mean(s["wind_dir"])
    kroll = s["kite"].rolling(3).mean()
    ok3 = s["kite_ok"].astype(int).rolling(3).sum() >= 3          # 3 good hours in a row (tested rule)
    kite_ok = bool(ok3.any())
    kend = kroll.where(ok3).idxmax() if kite_ok else kroll.idxmax()   # best window among the good ones
    kscore = int(round(kroll[kend]))
    kwin = s.loc[kend - pd.Timedelta("2h"):kend]
    kbest = f"{kend.hour - 2:02d}:00–{kend.hour + 1:02d}:00"
    kwind, kgust = kwin["k_speed"].mean() * KN, kwin["k_gust"].mean() * KN
    kdir = circ_mean(kwin["wind_dir"])
    offshore = wind_type(kdir) == "offshore"
    if kite_ok and kscore >= 50:
        ktext = f"Go kiting! Best window {kbest}."
    elif kite_ok:
        ktext = f"Kiteable, but marginal (light or nearly offshore wind). Best window {kbest}."
    elif offshore and kwind >= 12:
        ktext = "Offshore wind: dangerous, it blows you away from the beach."
    elif kwind < KMIN:
        ktext = "Not enough wind to kite."
    elif kwind > KMAX or kgust > GMAX:
        ktext = "Too much wind: dangerous conditions."
    else:
        ktext = "Gusty, unstable wind: not a good session."
    size = "12–14 m" if kwind < 15 else "10–12 m" if kwind < 20 else "8–9 m" if kwind < 25 else "6–7 m"
    days.append({
        "label": pd.Timestamp(date).strftime("%A %d %B"), "short": pd.Timestamp(date).strftime("%a"),
        "day": pd.Timestamp(date).strftime("%d"), "surf": bool(surf), "score": score, "text": text,
        "model": round(model_h, 2), "app": round(app_h, 2), "wind": round(wind, 1),
        "wind_dir": round(wd), "wind_name": compass(wd), "wind_type": wind_type(wd),
        "wave_dir": round(circ_mean(s["wave_dir"])), "wave_name": compass(circ_mean(s["wave_dir"])),
        "period": round(s["app_wave_period"].mean(), 1), "pressure": round(s["app_pressure"].mean()),
        "kite": bool(kite_ok), "kscore": kscore, "ktext": ktext, "kbest": kbest,
        "kwind": round(kwind), "kgust": round(kgust), "kdir": round(kdir), "kdir_name": compass(kdir),
        "kdir_type": wind_type(kdir), "ksize": size,
        "confidence": "High" if i <= 1 else ("Medium" if i <= 3 else "Low"),
        "hours": [{"h": int(t.hour), "model": round(r["model"], 2), "app": round(r["app_wave_height"], 2),
                   "score": int(r["score"]), "wind": round(r["app_wind_speed"], 1),
                   "kn": round(r["k_speed"] * KN, 1), "akn": round(r["app_wind_speed"] * KN, 1),
                   "gkn": round(r["k_gust"] * KN, 1), "kscore": int(r["kite"])} for t, r in g.iterrows()],
    })

meta = {"lo": LO, "hi": HI, "maxwind": MAXWIND, "kmin": KMIN, "kmax": KMAX,
        "updated": pd.Timestamp.now(tz="Europe/Brussels").strftime("%A %d %B, %H:%M")}

# ---------- 5) the app ----------
html = APP_TEMPLATE.replace("__DATA__", json.dumps(days)).replace("__META__", json.dumps(meta))
os.makedirs("site", exist_ok=True)
with open("site/index.html", "w") as fh:
    fh.write(html)
print("site/index.html written,", len(days), "days")
