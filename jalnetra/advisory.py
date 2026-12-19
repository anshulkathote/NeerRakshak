"""Concise groundwater advisory and situation-guarded Q&A helper for NeerRakshak."""
import re
import numpy as np
import pandas as pd


def assess_situation(df: pd.DataFrame, alerts: list, thr: dict, station: str) -> dict:
    """Summarize recent DWLR readings into concise preventive, conservation, and farmer guidance."""
    valid = df.dropna(subset=["depth"]) if len(df) else pd.DataFrame()
    latest = float(valid["depth"].iloc[-1]) if len(valid) else None
    expected = float(valid["expected"].dropna().iloc[-1]) if len(valid) and valid["expected"].notna().any() else None

    recent = valid.tail(28)
    trend = float(recent["depth"].iloc[-1] - recent["depth"].iloc[0]) if len(recent) >= 4 else 0.0

    recent_kinds = {a["kind"] for a in alerts[-12:]}
    crit_thr = thr.get("critical")
    high_thr = thr.get("high")

    if "critical_low" in recent_kinds or (latest is not None and crit_thr is not None and latest >= crit_thr):
        level = "critical_scarce"
        headline = f"Critical scarcity risk at {station} ({latest:.2f} m bgl, {trend:+.2f} m recent change)"
        preventive = [
            "Restrict non-essential borewell pumping and enforce rotational abstraction.",
            "Verify deep-level readings with a manual dip-meter check if drift is flagged.",
        ]
        conservation = [
            "Prioritize drinking water supply; pause high-volume industrial/commercial draw.",
            "Channel any runoff to recharge pits, check dams, and defunct dug-wells.",
        ]
        crops_avoid = "Avoid water-intensive crops: sugarcane, flooded paddy (rice), banana, and summer maize."
        farmer_care = [
            "Shift to drip/sprinkler irrigation and irrigate only at dawn or dusk.",
            "Apply organic/plastic mulching and choose drought-tolerant pulses or millets.",
        ]
    elif "depletion_warning" in recent_kinds or trend >= 0.6:
        level = "depleting"
        headline = f"Water table declining at {station} ({latest:.2f} m bgl, {trend:+.2f} m deeper recently)"
        preventive = [
            "Reduce daily pumping hours and avoid simultaneous operation of nearby borewells.",
            "Monitor 6-hourly trend closely for escalation toward critical threshold.",
        ]
        conservation = [
            "Use micro-irrigation (drip/sprinkler) and fix leaking distribution pipes.",
            "Prepare farm ponds and contour trenches to capture upcoming rainfall.",
        ]
        crops_avoid = "Avoid high-water crops: sugarcane, paddy (rice), and banana."
        farmer_care = [
            "Prefer low-water crops (gram, tur, soybean, jowar, bajra) and mulch soil.",
            "Schedule irrigation by soil moisture rather than fixed calendar days.",
        ]
    elif "high_groundwater" in recent_kinds or (latest is not None and high_thr is not None and latest <= high_thr) or trend <= -0.6:
        level = "high_water"
        headline = f"Shallow / rising water table at {station} ({latest:.2f} m bgl, {trend:+.2f} m change)"
        preventive = [
            "Inspect low-lying plots and basements for waterlogging or seepage.",
            "Keep surface drainage channels clear to prevent root-zone saturation.",
        ]
        conservation = [
            "Store excess surface water in community tanks/ponds for dry-season use.",
            "Pause artificial recharge into already-full shallow aquifers.",
        ]
        crops_avoid = "Avoid waterlogging-sensitive crops in low plots: tur (pigeon pea), chickpea, and un-bedded vegetables."
        farmer_care = [
            "Use raised-bed planting and open field drains to protect crop roots.",
            "Cut back irrigation frequency until depth stabilizes below high-water level.",
        ]
    else:
        level = "stable"
        depth_txt = f"{latest:.2f} m bgl" if latest is not None else "waiting for readings"
        headline = f"Groundwater stable at {station} ({depth_txt}, {trend:+.2f} m recent change)"
        preventive = [
            "Continue routine 6-hourly monitoring and periodic sensor calibration.",
            "Track peer stations for early signs of seasonal drawdown.",
        ]
        conservation = [
            "Maintain drip/sprinkler efficiency and rainwater harvesting structures.",
            "Avoid over-pumping during peak afternoon evaporation hours.",
        ]
        crops_avoid = "No acute crop ban needed; avoid unnecessary flood irrigation."
        farmer_care = [
            "Follow balanced crop rotation and irrigate based on crop growth stage.",
            "Keep bunds and recharge pits clean ahead of monsoon/post-monsoon shifts.",
        ]

    sensor_faults = [a["type"] for a in alerts[-6:] if a["category"] != "groundwater"]
    last_label = str(df["label"].iloc[-1]) if len(df) and "label" in df.columns else "normal"
    is_fault = last_label.startswith("sensor") or last_label in ("missing", "suspect")
    return {
        "station": station,
        "level": level,
        "is_fault": is_fault,
        "last_label": last_label,
        "latest": latest,
        "expected": expected,
        "trend": trend,
        "crit_thr": crit_thr,
        "high_thr": high_thr,
        "headline": headline,
        "preventive": preventive,
        "conservation": conservation,
        "crops_avoid": crops_avoid,
        "farmer_care": farmer_care,
        "recent_faults": sensor_faults,
        "n_alerts": len(alerts),
    }


_DOMAIN_TERMS = {
    "water", "groundwater", "dwlr", "level", "depth", "bgl", "reading", "readings",
    "station", "trend", "scarce", "scarcity", "depletion", "depleting", "critical",
    "high", "flood", "waterlog", "waterlogging", "recharge", "aquifer", "borewell",
    "well", "pump", "pumping", "prevent", "preventive", "conserve", "conservation",
    "save", "saving", "farmer", "farmers", "farm", "crop", "crops", "plant", "planting",
    "sow", "sowing", "avoid", "irrigation", "drip", "sprinkler", "mulch", "soil",
    "alert", "alerts", "fault", "faults", "spike", "drop", "flatline", "drift", "gap",
    "sensor", "status", "threshold", "thresholds", "xgboost", "isolation", "anomaly",
    "situation", "now", "current", "latest", "recommend", "advice", "care", "should",
    "what", "why", "how", "is", "are", "sugarcane", "paddy", "rice", "soybean", "millet",
}

_OFF_TOPIC_PATTERNS = [
    r"\b\d+\s*[\+\-\*\/\%\^]\s*\d+\b",
    r"\b(capital of|president|prime minister|movie|song|cricket|football|weather|recipe|joke|poem|code|python|java|html)\b",
]


def _is_situation_question(q: str) -> bool:
    ql = q.lower().strip()
    if not ql:
        return False
    for pat in _OFF_TOPIC_PATTERNS:
        if re.search(pat, ql):
            return False
    tokens = set(re.findall(r"[a-z]+", ql))
    # Must contain at least one groundwater/monitoring/farmer/situation keyword
    situation_anchors = _DOMAIN_TERMS - {"what", "why", "how", "is", "are", "should", "now", "current", "latest"}
    return bool(tokens & situation_anchors)


def answer_situation_question(question: str, ctx: dict) -> str:
    """Answer only questions about the current DWLR groundwater situation, alerts, and farmer guidance."""
    if not _is_situation_question(question):
        return (
            "I can only answer questions related to the current DWLR groundwater situation, "
            "sensor alerts, conservation/preventive measures, and farmer crop care."
        )

    ql = question.lower()
    latest = f"{ctx['latest']:.2f} m bgl" if ctx["latest"] is not None else "unavailable"
    exp = f"{ctx['expected']:.2f} m bgl" if ctx["expected"] is not None else "unavailable"

    if any(w in ql for w in ("crop", "crops", "plant", "planting", "sow", "sowing", "farmer", "farm", "care", "irrigat")):
        return (
            f"**Farmer Guidance ({ctx['station']}):** {ctx['crops_avoid']} "
            f"Care: {' '.join(ctx['farmer_care'])}"
        )
    if any(w in ql for w in ("prevent", "preventive", "conserve", "conservation", "save", "reduce", "measure", "action")):
        if ctx.get("is_fault"):
            return (
                f"**Measures ({ctx['station']}):** Preventive measures are suppressed during an active sensor fault "
                f"({ctx.get('last_label')}). Conservation: {' '.join(ctx['conservation'])}"
            )
        return (
            f"**Measures ({ctx['station']}):** Preventive: {' '.join(ctx['preventive'])} "
            f"Conservation: {' '.join(ctx['conservation'])}"
        )
    if any(w in ql for w in ("fault", "spike", "drop", "flatline", "drift", "gap", "sensor", "anomaly")):
        faults = ", ".join(dict.fromkeys(ctx["recent_faults"])) if ctx["recent_faults"] else "none in recent readings"
        return (
            f"**Sensor Status ({ctx['station']}):** Recent sensor faults: {faults}. "
            f"Total alerts in this run: {ctx['n_alerts']}. Faulty readings are excluded from groundwater crisis calculations."
        )
    if any(w in ql for w in ("threshold", "limit", "critical", "high")):
        return (
            f"**Thresholds ({ctx['station']}):** Critical low >= {ctx['crit_thr']:.1f} m bgl, "
            f"High water <= {ctx['high_thr']:.1f} m bgl. Latest depth is {latest}."
        )
    adv = ctx["headline"] if ctx.get("is_fault") else f"{ctx['preventive'][0]} {ctx['crops_avoid']}"
    return (
        f"**Current Situation ({ctx['station']}):** {ctx['headline']}. "
        f"Latest depth: {latest} (XGBoost expected: {exp}). "
        f"Key advice: {adv}"
    )
