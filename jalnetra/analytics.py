"""Recharge and extraction analytics: daily/seasonal recharge index, water-table slope,
rainfall correlation, stage of groundwater extraction (%), and CGWB aquifer risk classification."""
import numpy as np
import pandas as pd

# Nagpur district IMD monthly normal rainfall (mm) used only when no rainfall CSV is uploaded
_NAGPUR_NORMAL_RAIN_MM = {
    1: 15.0, 2: 18.0, 3: 16.0, 4: 12.0, 5: 20.0, 6: 175.0,
    7: 315.0, 8: 295.0, 9: 185.0, 10: 55.0, 11: 14.0, 12: 8.0,
}


def cgwb_risk_category(stage_pct: float) -> str:
    """Official CGWB groundwater assessment category from stage of extraction (%)."""
    if stage_pct < 70.0:
        return "Safe"
    if stage_pct < 90.0:
        return "Semi-Critical"
    if stage_pct <= 100.0:
        return "Critical"
    return "Over-Exploited"


def compute_station_analytics(df_station: pd.DataFrame, rainfall_df: pd.DataFrame | None = None) -> dict:
    """Compute recharge, slope, rainfall correlation, extraction stage (%), and risk for one station."""
    v = df_station[df_station["valid"]].sort_values("ts").copy()
    if len(v) < 10:
        return {"ok": False, "reason": "Not enough valid readings (need >= 10)."}

    daily = (
        v.set_index("ts")["depth_bgl"]
        .resample("1D")
        .mean()
        .dropna()
        .rename("depth")
        .to_frame()
    )
    daily["recharge_m"] = -daily["depth"].diff()  # positive = water table rising (recharge)
    daily["month"] = daily.index.month
    daily["season"] = np.where(daily["month"].isin([6, 7, 8, 9]), "Monsoon (Jun-Sep)", "Non-Monsoon (Oct-May)")

    # 1. Daily & seasonal recharge index
    rec_days = daily["recharge_m"].dropna()
    daily_recharge_index = float(rec_days.mean()) if len(rec_days) else 0.0
    pos_recharge = float(rec_days.clip(lower=0).sum())
    neg_drawdown = float((-rec_days).clip(lower=0).sum())

    monsoon_rec = float(daily.loc[daily["season"] == "Monsoon (Jun-Sep)", "recharge_m"].clip(lower=0).sum())
    dry_draw = float((-daily.loc[daily["season"] == "Non-Monsoon (Oct-May)", "recharge_m"]).clip(lower=0).sum())
    seasonal_recharge_index = round(monsoon_rec / max(dry_draw, 0.1), 2)

    # 2. Water-table slope (m/day and m/year; positive depth slope = falling table)
    t_days = (daily.index - daily.index[0]).total_seconds() / 86400.0
    slope_full = float(np.polyfit(t_days, daily["depth"].to_numpy(), 1)[0]) if len(daily) >= 2 else 0.0
    recent_30 = daily.tail(30)
    if len(recent_30) >= 5:
        t30 = (recent_30.index - recent_30.index[0]).total_seconds() / 86400.0
        slope_30d = float(np.polyfit(t30, recent_30["depth"].to_numpy(), 1)[0])
    else:
        slope_30d = slope_full

    # 3. Rainfall correlation (monthly recharge vs uploaded rainfall or Nagpur IMD normal)
    monthly = daily.resample("ME").agg(depth=("depth", "mean"), recharge_m=("recharge_m", "sum"))
    if rainfall_df is not None and len(rainfall_df):
        r_m = rainfall_df.set_index("date")["rainfall_mm"].resample("ME").sum()
        joined = monthly.join(r_m, how="inner").dropna()
        rain_source = "Uploaded rainfall CSV"
    else:
        monthly["rainfall_mm"] = monthly.index.month.map(_NAGPUR_NORMAL_RAIN_MM)
        joined = monthly.dropna()
        rain_source = "Nagpur IMD monthly normal (proxy)"

    if len(joined) >= 3 and joined["rainfall_mm"].std() > 0 and joined["recharge_m"].std() > 0:
        rain_corr = float(joined["rainfall_mm"].corr(joined["recharge_m"]))
    else:
        rain_corr = 0.0

    # 4. Stage of groundwater extraction (%) & CGWB risk classification
    stage_pct = float((neg_drawdown / max(pos_recharge, 0.25)) * 100.0)
    stage_pct = min(stage_pct, 250.0)
    risk = cgwb_risk_category(stage_pct)

    return {
        "ok": True,
        "daily": daily,
        "monthly": joined,
        "daily_recharge_index": daily_recharge_index,
        "seasonal_recharge_index": seasonal_recharge_index,
        "monsoon_recharge_m": monsoon_rec,
        "dry_drawdown_m": dry_draw,
        "slope_30d_m_day": slope_30d,
        "slope_full_m_year": slope_full * 365.25,
        "rain_corr": rain_corr,
        "rain_source": rain_source,
        "stage_pct": stage_pct,
        "risk": risk,
    }


def district_risk_summary(clean: pd.DataFrame) -> pd.DataFrame:
    """Compute CGWB stage of extraction and risk category across all stations."""
    rows = []
    for stn, g in clean.groupby("station"):
        res = compute_station_analytics(g)
        if not res["ok"]:
            continue
        rows.append({
            "station": stn,
            "daily_recharge_idx (m/d)": round(res["daily_recharge_index"], 4),
            "seasonal_recharge_idx": res["seasonal_recharge_index"],
            "slope_30d (m/d)": round(res["slope_30d_m_day"], 4),
            "slope_yr (m/yr)": round(res["slope_full_m_year"], 2),
            "rain_corr (r)": round(res["rain_corr"], 2),
            "extraction_stage (%)": round(res["stage_pct"], 1),
            "aquifer_risk": res["risk"],
        })
    return pd.DataFrame(rows).sort_values("extraction_stage (%)", ascending=False).reset_index(drop=True)
