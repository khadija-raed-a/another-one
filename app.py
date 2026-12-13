import base64
import html
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    st._config.set_option("theme.primaryColor", "#F97316")
except Exception:
    pass

try:
    from src.algorithms import (
        calculate_ahp_weights_and_cr,
        run_full_dss_pipeline,
        run_topsis,
        InconsistentJudgmentsError,
    )
    HAS_SRC_ALGORITHMS = True
except ImportError:  # noqa: BLE001
    HAS_SRC_ALGORITHMS = False


# =====================================================================
# CONFIGURATION & DEFAULTS
# =====================================================================
CRITERIA = [
    "Shipping cost",
    "Delivery time",
    "Returns & damage",
    "Geographic coverage",
    "COD settlement",
]
CRITERIA_SHORT = [
    "Cost",
    "Delivery",
    "Returns",
    "Coverage",
    "COD",
]
CRITERIA_UNITS = [
    "EGP · lower is better",
    "days · lower is better",
    "% · lower is better",
    "% · higher is better",
    "days · lower is better",
]
CRITERIA_TYPES = ["Cost", "Cost", "Cost", "Benefit", "Cost"]
CRITERIA_ICONS = ["tag", "zap", "shield", "globe", "wallet"]
CRITERIA_ACCENTS = ["#F97316", "#6366F1", "#EC4899", "#0EA5E9", "#10B981"]

DEFAULT_PCT_WEIGHTS = [34, 26, 19, 12, 9]

DEFAULT_CRITERIA_MATRIX = [
    [1.0, 2.0, 2.0, 3.0, 3.0],
    [0.5, 1.0, 2.0, 2.0, 3.0],
    [0.5, 0.5, 1.0, 2.0, 2.0],
    [1.0 / 3.0, 0.5, 0.5, 1.0, 2.0],
    [1.0 / 3.0, 1.0 / 3.0, 0.5, 0.5, 1.0],
]
SAATY_LABELS = [
    "1/9", "1/8", "1/7", "1/6", "1/5", "1/4", "1/3", "1/2", "1",
    "2", "3", "4", "5", "6", "7", "8", "9",
]
PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]

PAGE_SUBTITLES = {
    "dashboard": "Compare alternatives and make a reliable decision using the Analytic Hierarchy Process <b>AHP</b> and the ideal-solution method <b>TOPSIS</b>.",
    "data": "Review and edit the shipping companies and their performance on each criterion.",
    "weights": "Set how important each criterion is, with sliders or pairwise comparisons.",
    "results": "Final ranking, how stable it is, and what would change it.",
    "methodology": "How AHP and TOPSIS produce the recommendation.",
}

NAV_ITEMS = [
    ("dashboard", "Decision dashboard", "grid"),
    ("data", "Company data", "layers"),
    ("weights", "Weights & comparisons", "sliders"),
    ("results", "Results & ranking", "award"),
    ("methodology", "Methodology", "book"),
]

DEFAULT_COMPANIES_DF = pd.DataFrame({
    "Company": ["Nile Shipping", "Wasel Express", "Delta Logistics", "Saree Egypt"],
    "Shipping cost": [65.0, 75.0, 68.0, 58.0],
    "Delivery time": [2.5, 1.5, 2.0, 3.0],
    "Returns & damage": [2.5, 1.0, 1.5, 3.5],
    "Geographic coverage": [90.0, 85.0, 95.0, 78.0],
    "COD settlement": [3.0, 2.0, 2.5, 4.0],
})

# Design system palette (warm orange + violet + emerald)
ORANGE = "#F97316"
ORANGE_DARK = "#EA580C"
ORANGE_SOFT = "#FFF7ED"
ORANGE_BORDER = "#FDBA74"
GOLD = "#F59E0B"
GOLD_DARK = "#D97706"
VIOLET = "#5B46F6"
VIOLET_DARK = "#4732E3"
NAVY_SIDEBAR = "#0B1021"
GREEN = "#10B981"


# =====================================================================
# SVG ICONS (INCLUDING WINNER TROPHY + LAUREL EMBLEM)
# =====================================================================
SVGS = {
    "brand_logo": (
        '<svg viewBox="0 0 40 40" width="{size}" height="{size}" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="nexusBrand" x1="4" y1="3" x2="37" y2="38" gradientUnits="userSpaceOnUse">'
        '<stop stop-color="#796BFF"/><stop offset="1" stop-color="#4B24D3"/></linearGradient>'
        '<linearGradient id="nexusOrange" x1="10" y1="10" x2="30" y2="30" gradientUnits="userSpaceOnUse">'
        '<stop stop-color="#FFD166"/><stop offset="0.48" stop-color="#FF9B35"/><stop offset="1" stop-color="#FF6B1A"/></linearGradient>'
        '</defs>'
        '<circle cx="20" cy="20" r="19" fill="url(#nexusBrand)"/>'
        '<path d="M10 29V11M29 29V11" stroke="white" stroke-width="3.6" stroke-linecap="round"/>'
        '<path d="M10 11L29 29" stroke="url(#nexusOrange)" stroke-width="4.2" stroke-linecap="round"/>'
        '<circle cx="10" cy="11" r="3.1" fill="#FFF7ED" stroke="#FF922E" stroke-width="1.8"/>'
        '<circle cx="29" cy="29" r="3.5" fill="url(#nexusOrange)" stroke="#FFF7ED" stroke-width="1.4"/>'
        '<circle cx="29" cy="11" r="2.5" fill="#C4B5FD" stroke="white" stroke-width="1.1"/>'
        '<path d="M28.9 29L30.1 26.9" stroke="#FFF7ED" stroke-width="1.2" stroke-linecap="round"/>'
        '</svg>'
    ),
    "winner_trophy_laurel": (
        '<svg viewBox="0 0 120 72" width="{size}" height="auto" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="cupGold" x1="42" y1="8" x2="78" y2="50" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#FDE68A"/>'
        '<stop offset="45%" stop-color="#F59E0B"/>'
        '<stop offset="100%" stop-color="#B45309"/>'
        '</linearGradient>'
        '<linearGradient id="laurelGold" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#FCD34D"/>'
        '<stop offset="100%" stop-color="#D97706"/>'
        '</linearGradient>'
        '</defs>'
        '<path d="M36 58C22 50 17 34 22 18" stroke="url(#laurelGold)" stroke-width="2.4" stroke-linecap="round"/>'
        '<ellipse cx="24" cy="48" rx="6" ry="3" transform="rotate(32 24 48)" fill="url(#laurelGold)"/>'
        '<ellipse cx="19" cy="40" rx="6.5" ry="3" transform="rotate(20 19 40)" fill="url(#laurelGold)"/>'
        '<ellipse cx="18" cy="31" rx="6.5" ry="3" transform="rotate(6 18 31)" fill="url(#laurelGold)"/>'
        '<ellipse cx="20" cy="22" rx="6" ry="3" transform="rotate(-10 20 22)" fill="url(#laurelGold)"/>'
        '<ellipse cx="30" cy="54" rx="5.5" ry="2.8" transform="rotate(42 30 54)" fill="#FBBF24"/>'
        '<path d="M84 58C98 50 103 34 98 18" stroke="url(#laurelGold)" stroke-width="2.4" stroke-linecap="round"/>'
        '<ellipse cx="96" cy="48" rx="6" ry="3" transform="rotate(-32 96 48)" fill="url(#laurelGold)"/>'
        '<ellipse cx="101" cy="40" rx="6.5" ry="3" transform="rotate(-20 101 40)" fill="url(#laurelGold)"/>'
        '<ellipse cx="102" cy="31" rx="6.5" ry="3" transform="rotate(-6 102 31)" fill="url(#laurelGold)"/>'
        '<ellipse cx="100" cy="22" rx="6" ry="3" transform="rotate(10 100 22)" fill="url(#laurelGold)"/>'
        '<ellipse cx="90" cy="54" rx="5.5" ry="2.8" transform="rotate(-42 90 54)" fill="#FBBF24"/>'
        '<path d="M45 14C37 14 35 24 46 28" stroke="#F59E0B" stroke-width="3.2" stroke-linecap="round" fill="none"/>'
        '<path d="M75 14C83 14 85 24 74 28" stroke="#F59E0B" stroke-width="3.2" stroke-linecap="round" fill="none"/>'
        '<path d="M45 10H75V24C75 33.5 68.5 39.5 60 39.5C51.5 39.5 45 33.5 45 24V10Z" fill="url(#cupGold)"/>'
        '<path d="M49 13H54V25C54 30 56.5 33.5 59 35.5C52.5 34.5 49 29.5 49 24V13Z" fill="#FEF3C7" fill-opacity="0.65"/>'
        '<path d="M60 17.5L61.9 21.4L66.2 22L63.1 25L63.8 29.3L60 27.3L56.2 29.3L56.9 25L53.8 22L58.1 21.4L60 17.5Z" fill="#FFFBEB"/>'
        '<rect x="57" y="39.5" width="6" height="8" rx="1.5" fill="#D97706"/>'
        '<path d="M48 52C48 48.5 51 47 55 47H65C69 47 72 48.5 72 52H48Z" fill="#F59E0B"/>'
        '<rect x="45" y="52" width="30" height="5.5" rx="2.5" fill="#B45309"/>'
        '</svg>'
    ),
    "star_badge": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none">'
        '<path d="M12 2.5L14.9 8.4L21.4 9.3L16.7 13.9L17.8 20.4L12 17.3L6.2 20.4L7.3 13.9L2.6 9.3L9.1 8.4L12 2.5Z" fill="#FBBF24" stroke="#D97706" stroke-width="1.5" stroke-linejoin="round"/>'
        '</svg>'
    ),
    "winner_cup": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M6 4h12v5a6 6 0 0 1-12 0V4Z" fill="{color}" fill-opacity="0.18"/>'
        '<path d="M6 6H4a2 2 0 0 0-2 2v1a3 3 0 0 0 3 3h1"/>'
        '<path d="M18 6h2a2 2 0 0 1 2 2v1a3 3 0 0 1-3 3h-1"/>'
        '<path d="M12 15v4M8 21h8M9 19h6"/>'
        '</svg>'
    ),
    "sparkles": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m12 3 1.8 4.6L18.5 9l-4.7 1.4L12 15l-1.8-4.6L5.5 9l4.7-1.4L12 3Z" fill="{color}" fill-opacity="0.22"/>'
        '<path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15Z"/>'
        '</svg>'
    ),
    "checklist": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M10 6h11M10 12h11M10 18h11"/>'
        '<rect x="3" y="4.5" width="4" height="4" rx="0.8"/>'
        '<rect x="3" y="10.5" width="4" height="4" rx="0.8"/>'
        '<rect x="3" y="16.5" width="4" height="4" rx="0.8"/>'
        '</svg>'
    ),
    "shield_check": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" fill="{color}" fill-opacity="0.14"/>'
        '<path d="M8.5 12l2.5 2.5 4.5-4.5"/>'
        '</svg>'
    ),
    "scale": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3v18M6 21h12M5 7h14M5 7l-3 7a3 3 0 0 0 6 0L5 7zM19 7l-3 7a3 3 0 0 0 6 0l-3-7z"/>'
        '</svg>'
    ),
    "truck": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M2 6h11v10H2z"/><path d="M13 10h4l3 3v3h-7"/>'
        '<circle cx="6.5" cy="17.5" r="1.8"/><circle cx="17.5" cy="17.5" r="1.8"/>'
        '</svg>'
    ),
    "db": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6"/>'
        '<path d="M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3"/>'
        '</svg>'
    ),
    "swap": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M8 7h11m0 0-3-3m3 3-3 3M16 17H5m0 0 3-3m-3 3 3 3"/>'
        '</svg>'
    ),
    "check": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m6 12 4 4 8-8"/>'
        '</svg>'
    ),
    "clock_chart": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M6 19v-6M12 19V5M18 19v-9"/>'
        '</svg>'
    ),
    "info": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>'
        '</svg>'
    ),
    "tag": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/><circle cx="7" cy="7" r="1.5" fill="{color}"/>'
        '</svg>'
    ),
    "zap": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" fill="{color}" fill-opacity="0.16"/>'
        '</svg>'
    ),
    "shield": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" fill="{color}" fill-opacity="0.14"/>'
        '</svg>'
    ),
    "globe": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/>'
        '<path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>'
        '</svg>'
    ),
    "wallet": (
        '<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 12V7H5a2 2 0 0 1 0-4h14v4"/><path d="M3 5v14a2 2 0 0 0 2 2h16v-5"/><path d="M18 12a2 2 0 0 0 0 4h4v-4Z"/>'
        '</svg>'
    ),
}


def icon(name: str, color: str = ORANGE, size: int = 18) -> str:
    return SVGS.get(name, SVGS["sparkles"]).format(color=color, size=size)


def now_label() -> str:
    return datetime.now().strftime("%H:%M:%S")


def esc(val) -> str:
    return html.escape(str(val))


def load_hero_bg_data_uri(stem: str = "hero_bg") -> str:
    """Automatically detects hero_bg with any supported image extension (.jpeg, .jpg, .png, .webp)
    in the script folder, current working directory, or assets/images subfolders."""
    try:
        base_dir = Path(__file__).resolve().parent
    except NameError:
        base_dir = Path.cwd()

    exts = (".jpeg", ".jpg", ".png", ".webp", ".JPEG", ".JPG", ".PNG", ".WEBP")
    search_dirs = [base_dir, Path.cwd(), base_dir / "assets", Path.cwd() / "assets", base_dir / "images"]

    for folder in search_dirs:
        if not folder.is_dir():
            continue
        # First check exact stem match (e.g. hero_bg.jpeg, hero_bg.png, etc.)
        for ext in exts:
            candidate = folder / f"{stem}{ext}"
            if candidate.is_file():
                raw = candidate.read_bytes()
                if raw[:8] == b"\x89PNG\r\n\x1a\n":
                    mime = "image/png"
                elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
                    mime = "image/webp"
                else:
                    mime = "image/jpeg"
                return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    return ""


# =====================================================================
# FALLBACK AHP & TOPSIS ENGINE (USED IF src.algorithms IS NOT PRESENT)
# =====================================================================
RI_TABLE = {
    1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
}


def _fallback_ahp(mat: np.ndarray, label: str = "Matrix"):
    mat = np.asarray(mat, dtype=float)
    n = mat.shape[0]
    col_sums = mat.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums == 0, 1.0, col_sums)
    norm_mat = mat / col_sums
    weights = norm_mat.mean(axis=1)
    weights = weights / max(weights.sum(), 1e-12)
    weighted_sum = mat @ weights
    lambda_max = float(np.mean(weighted_sum / np.where(weights == 0, 1e-12, weights)))
    ci = max(0.0, (lambda_max - n) / max(n - 1, 1))
    ri = RI_TABLE.get(n, 1.49)
    cr = 0.0 if ri == 0 else ci / ri
    is_ok = bool(cr < 0.10)
    steps = {
        "Label": label,
        "Normalized_Matrix": norm_mat,
        "Weights": weights,
        "Lambda_Max": round(lambda_max, 4),
        "CI": round(ci, 4),
        "RI": ri,
        "CR": round(cr, 4),
    }
    return weights, ci, cr, is_ok, steps


def _fallback_topsis(dec_mat: np.ndarray, weights: np.ndarray, crit_types: list[str], companies: list[str]):
    x = np.asarray(dec_mat, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / max(w.sum(), 1e-12)
    denom = np.sqrt((x ** 2).sum(axis=0))
    denom = np.where(denom == 0, 1.0, denom)
    norm_x = x / denom
    weighted_x = norm_x * w
    ideal_best = np.empty(x.shape[1], dtype=float)
    ideal_worst = np.empty(x.shape[1], dtype=float)
    for j, ctype in enumerate(crit_types):
        if str(ctype).lower().startswith("ben"):
            ideal_best[j] = weighted_x[:, j].max()
            ideal_worst[j] = weighted_x[:, j].min()
        else:
            ideal_best[j] = weighted_x[:, j].min()
            ideal_worst[j] = weighted_x[:, j].max()
    s_plus = np.sqrt(((weighted_x - ideal_best) ** 2).sum(axis=1))
    s_minus = np.sqrt(((weighted_x - ideal_worst) ** 2).sum(axis=1))
    closeness = s_minus / np.where((s_plus + s_minus) == 0, 1.0, s_plus + s_minus)
    ranks = pd.Series(closeness).rank(ascending=False, method="min").astype(int).tolist()
    df_res = pd.DataFrame({
        "Company": companies,
        "Score": closeness,
        "Rank": ranks,
    }).sort_values("Rank").reset_index(drop=True)
    details = {
        "Normalized_Matrix": norm_x,
        "Weighted_Matrix": weighted_x,
        "Ideal_Best": ideal_best,
        "Ideal_Worst": ideal_worst,
        "S_Plus": s_plus,
        "S_Minus": s_minus,
    }
    return df_res, details


def _build_alt_matrix_from_column(values: np.ndarray, is_benefit: bool) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    pref = vals if is_benefit else (vals.max() + vals.min() - vals + 1e-6)
    pref = np.maximum(pref, 1e-6)
    n = len(pref)
    mat = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                ratio = pref[i] / pref[j]
                mat[i, j] = float(np.clip(ratio, 1.0 / 9.0, 9.0))
    return mat


def _fallback_pipeline(df: pd.DataFrame, crit_matrix: np.ndarray, crit_types: list[str], company_col: str = "Company"):
    companies = df[company_col].astype(str).tolist()
    dec_mat = df[CRITERIA].to_numpy(dtype=float)
    crit_w, crit_ci, crit_cr, crit_ok, crit_steps = _fallback_ahp(crit_matrix, "Criteria")

    alt_matrices = []
    local_weights_dict = {}
    alt_cr_map = {}
    for idx_c, c_name in enumerate(CRITERIA):
        is_ben = str(crit_types[idx_c]).lower().startswith("ben")
        m_alt = _build_alt_matrix_from_column(dec_mat[:, idx_c], is_ben)
        alt_matrices.append(m_alt)
        w_alt, _, cr_alt, _, _ = _fallback_ahp(m_alt, c_name)
        local_weights_dict[c_name] = w_alt
        alt_cr_map[c_name] = {"CR": cr_alt, "Consistent": cr_alt < 0.10}

    local_w_df = pd.DataFrame(local_weights_dict, index=companies)
    ahp_scores = local_w_df.to_numpy(dtype=float) @ crit_w
    ahp_ranks = pd.Series(ahp_scores).rank(ascending=False, method="min").astype(int).tolist()
    ahp_res = pd.DataFrame({
        "Company": companies,
        "Score": ahp_scores,
        "Rank": ahp_ranks,
    }).sort_values("Rank").reset_index(drop=True)

    topsis_res, topsis_details = _fallback_topsis(dec_mat, crit_w, crit_types, companies)

    ahp_winner = str(ahp_res.iloc[0]["Company"])
    topsis_winner = str(topsis_res.iloc[0]["Company"])
    is_match = ahp_winner == topsis_winner
    top_crit = CRITERIA[int(np.argmax(crit_w))]
    text = (
        f"**{ahp_winner}** ranks #1 in AHP ({ahp_res.iloc[0]['Score']:.3f}) and "
        f"**{topsis_winner}** ranks #1 in TOPSIS ({topsis_res.iloc[0]['Score']:.3f}). "
        f"Primary criterion weight is **{top_crit}** ({np.max(crit_w)*100:.1f}%)."
    )
    return {
        "weights_table": pd.DataFrame({"Criterion": CRITERIA, "Type": crit_types, "Weight": crit_w}),
        "ahp_results": ahp_res,
        "topsis_results": topsis_res,
        "ahp_details": {"Alternative_Weights_Table": local_w_df, "Criteria_Steps": crit_steps},
        "topsis_details": topsis_details,
        "generated_alt_matrices": alt_matrices,
        "consistency_report": {
            "Criteria_CR": crit_cr,
            "All_Consistent": bool(crit_ok and all(v["CR"] < 0.10 for v in alt_cr_map.values())),
            "Alternatives_CR": alt_cr_map,
        },
        "explanation": {
            "ahp_winner": ahp_winner,
            "topsis_winner": topsis_winner,
            "is_match": is_match,
            "explanation_text": text,
        },
    }


def score_with_weights(df: pd.DataFrame, weights, crit_types: list[str]):
    """Engine-independent AHP + TOPSIS scores for an arbitrary weight vector."""
    companies = df["Company"].astype(str).tolist()
    dec_mat = df[CRITERIA].to_numpy(dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / max(w.sum(), 1e-12)
    local = np.zeros((len(companies), len(CRITERIA)))
    for j in range(len(CRITERIA)):
        is_ben = str(crit_types[j]).lower().startswith("ben")
        m_alt = _build_alt_matrix_from_column(dec_mat[:, j], is_ben)
        local[:, j] = _fallback_ahp(m_alt, CRITERIA[j])[0]
    ahp_scores = local @ w
    top_df, _ = _fallback_topsis(dec_mat, w, crit_types, companies)
    top_scores = top_df.set_index("Company")["Score"].reindex(companies).to_numpy()
    return companies, ahp_scores, top_scores


def redistribute_weights(base_pcts, idx: int, new_val: float) -> np.ndarray:
    """Set criterion idx to new_val (%) and rescale the others proportionally."""
    base = np.asarray(base_pcts, dtype=float)
    others = base.copy()
    others[idx] = 0.0
    rest = max(others.sum(), 1e-12)
    out = others / rest * (100.0 - new_val)
    out[idx] = new_val
    return out


def sensitivity_sweep(df: pd.DataFrame, base_pcts, crit_types: list[str], step: int = 2):
    """For each criterion, sweep its weight 0..100% and record the TOPSIS winner."""
    companies, _, base_top = score_with_weights(df, base_pcts, crit_types)
    base_winner = companies[int(np.argmax(base_top))]
    grid = list(range(0, 101, step))
    rows, curves = [], {}
    for j, crit in enumerate(CRITERIA):
        base_w = float(base_pcts[j])
        recs = []
        for g in grid:
            _, _, top_s = score_with_weights(df, redistribute_weights(base_pcts, j, g), crit_types)
            recs.append(top_s)
        curve = pd.DataFrame(recs, columns=companies, index=grid)
        curve.index.name = f"{crit} weight (%)"
        curves[crit] = curve
        winners = curve.idxmax(axis=1)
        flip_down = next((g for g in sorted([g for g in grid if g <= base_w], reverse=True)
                          if winners[g] != base_winner), None)
        flip_up = next((g for g in sorted([g for g in grid if g >= base_w])
                        if winners[g] != base_winner), None)
        cand = []
        if flip_down is not None:
            cand.append((base_w - flip_down, flip_down, winners[flip_down]))
        if flip_up is not None:
            cand.append((flip_up - base_w, flip_up, winners[flip_up]))
        if cand:
            dist, at, new_w = min(cand, key=lambda c: c[0])
            verdict = f"{new_w} wins at {at}% ({'-' if at < base_w else '+'}{dist:.0f} pts)"
            robust = f"{dist:.0f} pts"
        else:
            verdict = "Winner never changes"
            robust = "Robust"
        rows.append({"Criterion": crit, "Base weight": f"{base_w:.0f}%",
                     "Smallest change that flips #1": robust, "What happens": verdict,
                     "_base": base_w,
                     "_dist": float(dist) if cand else None,
                     "_at": float(at) if cand else None,
                     "_new": str(new_w) if cand else None})
    return pd.DataFrame(rows), curves, base_winner


@st.cache_data(show_spinner=False)
def cached_sensitivity_sweep(df: pd.DataFrame, base_pcts: tuple, crit_types: tuple):
    """Cached sweep: the Results page reruns on every radio click, the sweep only needs to rerun when inputs change."""
    return sensitivity_sweep(df, list(base_pcts), list(crit_types))


def run_ahp(mat: np.ndarray, label: str = "Matrix"):
    if HAS_SRC_ALGORITHMS:
        return calculate_ahp_weights_and_cr(mat, label)
    return _fallback_ahp(mat, label)


def run_pipeline(df: pd.DataFrame, crit_matrix: np.ndarray, crit_types: list[str], alt_matrices=None):
    if HAS_SRC_ALGORITHMS:
        return run_full_dss_pipeline(
            df, crit_matrix, crit_types, company_col="Company", alternative_matrices=alt_matrices
        )
    return _fallback_pipeline(df, crit_matrix, crit_types, company_col="Company")


def pct_weights_to_matrix(pcts: list[float]) -> np.ndarray:
    arr = np.asarray(pcts, dtype=float)
    arr = np.maximum(arr, 0.5)
    w = arr / arr.sum()
    n = len(w)
    m = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                m[i, j] = float(np.clip(w[i] / w[j], 1.0 / 9.0, 9.0))
    return m


def _normalize_col_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _match_criterion_by_key(key: str) -> str | None:
    exact_map = {
        "company": "Company",
        "company_name": "Company",
        "partner": "Company",
        "shipping_partner": "Company",
        "alternative": "Company",
        "provider": "Company",
        "carrier": "Company",
        "shipping_cost": "Shipping cost",
        "cost": "Shipping cost",
        "shipping": "Shipping cost",
        "delivery_time": "Delivery time",
        "delivery_days": "Delivery time",
        "delivery": "Delivery time",
        "returns_damage": "Returns & damage",
        "returns_and_damage": "Returns & damage",
        "returns": "Returns & damage",
        "damage": "Returns & damage",
        "return_damage": "Returns & damage",
        "returns_damages": "Returns & damage",
        "geographic_coverage": "Geographic coverage",
        "coverage": "Geographic coverage",
        "geo_coverage": "Geographic coverage",
        "geographic": "Geographic coverage",
        "geo": "Geographic coverage",
        "cod_settlement": "COD settlement",
        "cod_days": "COD settlement",
        "cod": "COD settlement",
        "settlement": "COD settlement",
        "cod_settlement_days": "COD settlement",
    }
    for crit in CRITERIA:
        exact_map[_normalize_col_key(crit)] = crit

    if key in exact_map:
        return exact_map[key]

    tokens = set(key.split("_"))
    if tokens & {"company", "partner", "alternative", "provider", "carrier"}:
        return "Company"
    if "return" in key or "damage" in key:
        return "Returns & damage"
    if "geo" in key or "coverage" in key:
        return "Geographic coverage"
    if "cod" in key or "settlement" in key:
        return "COD settlement"
    if "cost" in key or "shipping" in key:
        return "Shipping cost"
    if "delivery" in key or "time" in key:
        return "Delivery time"
    return None


def _map_imported_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    used_targets = set()
    for col in df.columns:
        key = _normalize_col_key(col)
        target = _match_criterion_by_key(key)
        if target and target not in used_targets:
            rename_map[col] = target
            used_targets.add(target)

    mapped = df.rename(columns=rename_map)

    expected_order = ["Company"] + CRITERIA
    if len(mapped.columns) == 6 and not all(c in mapped.columns for c in expected_order):
        pos_map = {old_c: new_c for old_c, new_c in zip(df.columns, expected_order)}
        mapped = df.rename(columns=pos_map)

    return mapped


def load_tabular_upload(uploaded_file) -> pd.DataFrame:
    uploaded_file.seek(0)
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        try:
            df = pd.read_csv(uploaded_file, sep=None, engine="python", encoding="utf-8-sig")
        except Exception:  # noqa: BLE001
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    else:
        df = pd.read_excel(uploaded_file)
    return _map_imported_columns(df)


def close_import_popover_if_valid():
    """Close the import popover only when the selected file is valid to import."""
    uploaded_file = st.session_state.get("file_uploader_data_popover")
    if uploaded_file is None:
        return

    try:
        loaded_tbl = load_tabular_upload(uploaded_file)
        required_cols = ["Company"] + CRITERIA
        if any(col not in loaded_tbl.columns for col in required_cols):
            return

        cleaned_up = loaded_tbl[required_cols].dropna(subset=["Company"]).copy()
        cleaned_up["Company"] = cleaned_up["Company"].astype(str).str.strip()
        cleaned_up = cleaned_up[cleaned_up["Company"] != ""]
        if cleaned_up["Company"].nunique() >= 2:
            st.session_state["import_data_popover"] = False
    except Exception:  # noqa: BLE001
        return


# =====================================================================
# PAGE CONFIG & DESIGN SYSTEM CSS
# =====================================================================
st.set_page_config(
    page_title="NEXUS — Shipping Partner Selection",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Sidebar toggle: small arrow inside the sidebar; when the sidebar is closed,
# the same small arrow appears at the top-left of the page to reopen it ----
if "sb_open" not in st.session_state:
    st.session_state["sb_open"] = True


def _toggle_sidebar():
    st.session_state["sb_open"] = not st.session_state["sb_open"]


st.markdown(
    """
    <style>
    .st-key-btn_sb_toggle_side button, .st-key-btn_sb_toggle_main button {
      width: 34px !important; min-width: 34px !important; min-height: 34px !important;
      height: 34px !important; padding: 0 !important; border-radius: 9px !important;
      background: #C2679E !important; background-color: #C2679E !important;
      border: 1px solid #B05A8F !important; box-shadow: none !important;
      color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
      font-size: 18px !important; font-weight: 700 !important; line-height: 1 !important;
    }
    .st-key-btn_sb_toggle_side button *, .st-key-btn_sb_toggle_main button * {
      color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
    }
    /* Hide Streamlit's built-in sidebar arrows; only our arrow is used. */
    [data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"],
    [data-testid="collapsedControl"] { display: none !important; }
    /* Reopen arrow (sidebar closed): pinned top-left, takes no space in the page. */
    .st-key-btn_sb_toggle_main {
      position: fixed !important; top: 8px !important; left: 8px !important; z-index: 999 !important;
      width: auto !important; margin: 0 !important;
    }
    /* Sidebar arrow sits at the top-right edge of the sidebar. */
    section[data-testid="stSidebar"] .st-key-btn_sb_toggle_side,
    section[data-testid="stSidebar"] .st-key-btn_sb_toggle_side > div {
      display: flex !important; justify-content: flex-end !important; width: 100% !important;
    }
    section[data-testid="stSidebar"] .st-key-btn_sb_toggle_side [data-testid="stButton"] {
      width: auto !important; margin-left: auto !important;
    }
    .st-key-btn_sb_toggle_side button:hover, .st-key-btn_sb_toggle_main button:hover {
      background: #B0588F !important; background-color: #B0588F !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
if st.session_state["sb_open"]:
    with st.sidebar:
        st.button("\u00AB", key="btn_sb_toggle_side", on_click=_toggle_sidebar, help="Hide menu")
else:
    st.markdown(
        """
        <style>
        html body .stApp section[data-testid="stSidebar"] {
          display: none !important; width: 0 !important; min-width: 0 !important;
          max-width: 0 !important; flex: 0 0 0 !important; overflow: hidden !important;
        }
        html body .stApp .block-container { max-width: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.button("\u00BB", key="btn_sb_toggle_main", on_click=_toggle_sidebar, help="Show menu")

st.markdown(
    r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
  --bg: #F4F5FB;
  --card: #FFFFFF;
  --ink: #0F172A;
  --muted: #64748B;
  --line: #E2E8F0;
  --violet: #5B46F6;
  --violet-d: #4732E3;
  --orange: #F97316;
  --orange-d: #EA580C;
  --orange-soft: #FFF7ED;
  --orange-line: #FDBA74;
  --gold: #F59E0B;
  --green: #10B981;
  --sidebar: #0B1021;
  --primary-color: #F97316;
}

.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  --primary-color: #F97316 !important;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink);
}

.stApp {
  background: radial-gradient(circle at 85% 0%, rgba(167, 139, 250, 0.14), transparent 42%),
              radial-gradient(circle at 12% 100%, rgba(251, 146, 60, 0.10), transparent 45%),
              var(--bg);
}

.block-container {
  max-width: 1520px;
  padding: 0.72rem 1.45rem 0.9rem 1.45rem !important;
}

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] {
  display: none !important;
}

header[data-testid="stHeader"] {
  background: transparent !important;
  height: 2.75rem !important;
  pointer-events: none !important;
}
header[data-testid="stHeader"] * {
  pointer-events: auto !important;
}

h1, h2, h3, h4 {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  color: var(--ink) !important;
  font-weight: 800 !important;
  letter-spacing: -0.025em;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
  background: var(--sidebar) !important;
  border-right: 1px solid #1E293B !important;
  width: 329px !important;
  min-width: 329px !important;
  max-width: 329px !important;
}
[data-testid="stSidebar"] > div:first-child { background: var(--sidebar) !important; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding: 1.15rem 0.95rem 1rem 0.95rem !important;
  display: flex;
  flex-direction: column;
  height: 100%;
}

.sb-top {
  display: flex; align-items: center; gap: 12px;
  padding: 2px 6px 18px 6px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.14);
  margin-bottom: 14px;
}
.sb-top svg {
  flex: 0 0 auto;
  filter: drop-shadow(0 4px 9px rgba(91, 70, 246, 0.30)) drop-shadow(0 2px 5px rgba(249, 115, 22, 0.16));
}
.sb-brand-name {
  color: #FFFFFF;
  font: 700 18px 'Plus Jakarta Sans', sans-serif;
  line-height: 1.15;
  display: block;
}
.sb-brand-dot {
  display: inline-block;
  position: relative;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  margin-left: 5px;
  vertical-align: 2px;
  background: radial-gradient(circle at 30% 28%, #D9F99D 0%, #A3E635 28%, #65A30D 100%);
  border: 1px solid rgba(217, 249, 157, 0.72);
  box-shadow:
    0 0 0 2px rgba(163, 230, 53, 0.10),
    0 0 7px rgba(163, 230, 53, 0.58),
    0 0 13px rgba(132, 204, 22, 0.24);
}
.sb-brand-sub {
  color: #CBD5E1;
  font-size: 11.5px;
  margin-top: 2px;
}
.sb-sec-label {
  color: #94A3B8;
  font-size: 11px;
  font-weight: 600;
  padding: 0 10px 8px 10px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

/* Unselected sidebar tabs */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-idle) + [data-testid="stElementContainer"] button,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-idle) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"] {
  width: 100%;
  justify-content: flex-start !important;
  background: transparent !important;
  background-color: transparent !important;
  color: #CBD5E1 !important;
  -webkit-text-fill-color: #CBD5E1 !important;
  border: 1px solid transparent !important;
  border-left: 3px solid transparent !important;
  border-radius: 10px !important;
  padding: 0.52rem 0.78rem !important;
  font-size: 0.85rem !important;
  font-weight: 500 !important;
  margin-bottom: 4px !important;
  box-shadow: none !important;
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-idle) + [data-testid="stElementContainer"] button:hover,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-idle) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"]:hover {
  background: rgba(255, 255, 255, 0.06) !important;
  background-color: rgba(255, 255, 255, 0.06) !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  border-color: rgba(148, 163, 184, 0.16) !important;
}

/* Persistent selected sidebar tab style */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] button,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] button:focus,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] button:active,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"]:focus,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"]:active {
  width: 100%;
  justify-content: flex-start !important;
  background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%) !important;
  background-color: #4F46E5 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  border: 1px solid #C4B5FD !important;
  border-left: 4px solid #FBBF24 !important;
  border-radius: 11px !important;
  padding: 0.52rem 0.78rem !important;
  font-size: 0.85rem !important;
  font-weight: 700 !important;
  margin-bottom: 4px !important;
  box-shadow: 0 6px 18px rgba(99, 102, 241, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.24) !important;
}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] button *,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"] * {
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] button:hover,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"]:hover {
  background: linear-gradient(135deg, #4338CA 0%, #6D28D9 100%) !important;
  background-color: #4338CA !important;
  border-color: #DDD6FE !important;
  border-left: 4px solid #FDE68A !important;
}

.sb-footer-card {
  margin-top: 1.25rem;
  background: linear-gradient(135deg, rgba(245, 158, 11, 0.14) 0%, rgba(124, 58, 237, 0.14) 100%);
  border: 1px solid rgba(251, 191, 36, 0.28);
  border-radius: 12px;
  padding: 11px 12px;
  display: flex;
  align-items: center;
  gap: 10px;
}
.sb-f-icon {
  width: 30px; height: 30px; border-radius: 8px;
  background: rgba(245, 158, 11, 0.2);
  border: 1px solid rgba(251, 191, 36, 0.4);
  display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.sb-f-title { color: #F8FAFC; font-size: 12px; font-weight: 700; line-height: 1.25; }
.sb-f-sub { color: #FDE68A; font-size: 10.5px; margin-top: 2px; }

/* Page header row */
.page-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 18px;
  margin-bottom: 2px !important;
  flex-wrap: wrap;
}
.page-head > div { min-width: 0; }
.page-kicker svg { flex: 0 0 auto; }
.page-sub { max-width: 900px; line-height: 1.55; }
@media (min-width: 900px) {
  .page-head { min-height: 76px; }
}
.page-kicker {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--violet-d);
  background: rgba(91, 70, 246, 0.09);
  border: 1px solid rgba(91, 70, 246, 0.18);
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  margin-bottom: 4px;
}
.page-title {
  font-size: 26px !important;
  line-height: 1.15 !important;
  margin: 0 0 3px 0 !important;
}
.page-sub {
  color: #64748B;
  font-size: 12.5px;
  margin: 0;
}


/* ---- Redesigned hero header ---- */
.st-key-hero {
  position: relative; overflow: hidden;
  background:
    radial-gradient(circle at 93% 0%, rgba(249, 115, 22, 0.42), transparent 40%),
    radial-gradient(circle at 0% 110%, rgba(167, 139, 250, 0.38), transparent 46%),
    linear-gradient(120deg, #17124A 0%, #2A1D8F 55%, #5B46F6 100%);
  border: 1px solid #3B2FB5;
  border-radius: 20px 20px 0 0;
  padding: 20px 28px 18px 28px;
  margin-bottom: 0;
  box-shadow: 0 14px 34px rgba(60, 40, 180, 0.28);
}
.st-key-hero .page-title { color: #FFFFFF !important; font-size: 30px !important; letter-spacing: -0.02em; }
.st-key-hero .page-sub { color: #D3CCF8 !important; font-size: 13.5px; }
.st-key-hero .page-kicker {
  color: #EDE9FF; background: rgba(255, 255, 255, 0.12); border: 1px solid rgba(255, 255, 255, 0.26);
}
.hero-title-row { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin: 2px 0 4px 0; }
.hero-title-row .page-title { margin: 0 !important; }
.leader-chip {
  display: inline-flex; align-items: center; gap: 7px;
  background: linear-gradient(135deg, #FDE68A, #F59E0B); color: #4A2A00;
  border-radius: 999px; padding: 5px 13px; font-size: 12.5px; font-weight: 800;
  box-shadow: 0 0 0 4px rgba(245, 158, 11, 0.24), 0 6px 16px rgba(245, 158, 11, 0.35);
}
.last-run { font-size: 11.5px; color: #D3CCF8; text-align: center; margin-top: 6px; }
.st-key-calc .stButton > button,
.st-key-calc .stButton > button:hover {
  background: linear-gradient(135deg, #FDBA74 0%, #F97316 100%) !important;
  color: #2B1200 !important; border: 0 !important;
  min-height: 48px; font-size: 14.5px !important; font-weight: 800 !important;
  box-shadow: 0 10px 24px rgba(249, 115, 22, 0.5) !important;
}
.st-key-calc .stButton > button * { color: #2B1200 !important; -webkit-text-fill-color: #2B1200 !important; }
.st-key-calc .stButton > button:hover { filter: brightness(1.07); transform: translateY(-1px); }

/* ---- Single status strip (replaces 4 separate cards) ---- */
.status-strip {
  display: grid; grid-template-columns: repeat(4, 1fr);
  background: var(--card); border: 1px solid #DDD6F7; border-top: 0;
  border-radius: 0 0 20px 20px; margin-bottom: 14px; overflow: hidden;
  box-shadow: 0 10px 26px rgba(15, 23, 42, 0.06);
}
.status-cell { padding: 14px 20px; border-left: 1px solid var(--line); display: flex; align-items: center; gap: 13px; }
.status-cell:first-child { border-left: 0; }
.status-cell .stat-icon { width: 40px; height: 40px; border-radius: 12px; }
.status-cell .stat-val { font-size: 22px; }
.status-cell.quiet { background: repeating-linear-gradient(135deg, transparent 0 10px, rgba(124, 92, 240, 0.05) 10px 20px); }
.status-cell.quiet .stat-val { color: #94A3B8; font-weight: 600; }
.status-cell .stat-val.good { color: #059669; }
.status-cell:nth-child(1) { background: linear-gradient(160deg, #E0E7FF 0%, #F5F7FF 75%); box-shadow: inset 0 -4px 0 #6366F1; }
.status-cell:nth-child(2) { background: linear-gradient(160deg, #D6ECFE 0%, #F3FAFF 75%); box-shadow: inset 0 -4px 0 #0EA5E9; }
.status-cell:nth-child(3) { background: linear-gradient(160deg, #CFF5E4 0%, #F1FDF8 75%); box-shadow: inset 0 -4px 0 #10B981; }
.status-cell:nth-child(4) { background: linear-gradient(160deg, #FDEBB5 0%, #FFFBEB 75%); box-shadow: inset 0 -4px 0 #F59E0B; }
.status-cell:nth-child(1) .stat-val { color: #3730A3; }
.status-cell:nth-child(2) .stat-val { color: #075985; }
.status-cell:nth-child(3) .stat-val { color: #047857; }
.status-cell:nth-child(4) .stat-val { color: #92400E; }
.status-cell.lead { background: linear-gradient(160deg, #FDEBB5 0%, #FFFBEB 75%) !important; box-shadow: inset 0 -4px 0 #F59E0B !important; }
.status-cell.lead .stat-val { color: #92400E !important; }
.status-cell.warn { background: linear-gradient(160deg, #FFE0C2 0%, #FFF7ED 75%) !important; box-shadow: inset 0 -4px 0 #F97316 !important; }
.status-cell.warn .stat-val { color: #C2410C !important; }
.status-cell.quiet { background: repeating-linear-gradient(135deg, #F8FAFC 0 10px, #EFF2F7 10px 20px) !important; box-shadow: inset 0 -4px 0 #CBD5E1 !important; }
.status-cell.quiet .stat-val { color: #94A3B8 !important; }
@media (max-width: 760px) {
  .status-strip { grid-template-columns: 1fr 1fr; }
  .status-cell:nth-child(3) { border-left: 0; }
  .status-cell:nth-child(n+3) { border-top: 1px solid var(--line); }
}

/* Primary Violet CTA button */
.cta-btn .stButton > button {
  background: linear-gradient(135deg, #5B46F6 0%, #7C3AED 100%) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 11px !important;
  padding: 0.54rem 1.05rem !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  box-shadow: 0 6px 16px rgba(91, 70, 246, 0.28) !important;
}
.cta-btn .stButton > button:hover {
  background: linear-gradient(135deg, #4A35E0 0%, #6D28D9 100%) !important;
}

/* Soft purple secondary actions */
.orange-btn .stButton > button {
  background: #F3EFFF !important;
  color: #6543B8 !important;
  border: 1px solid #D9CCFA !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
}
.orange-btn .stButton > button:hover {
  background: #EAE1FF !important;
  border-color: #BDA8F2 !important;
}

/* Table toolbar above data editor */
.edit-mode-btn .stButton > button,
.edit-mode-btn [data-testid="stBaseButton-secondary"] {
  background: #FFFFFF !important;
  color: #4732E3 !important;
  -webkit-text-fill-color: #4732E3 !important;
  border: 1px solid #D9CCFA !important;
  border-radius: 10px !important;
  padding: 0.38rem 0.85rem !important;
  font-size: 12.5px !important;
  font-weight: 600 !important;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
}
.edit-mode-btn .stButton > button:hover,
.edit-mode-btn [data-testid="stBaseButton-secondary"]:hover {
  background: #F3EFFF !important;
  border-color: #BDA8F2 !important;
}

/* Table-level icon buttons: bright orange edit, green done */
.st-key-btn_toggle_edit_mode_edit,
.st-key-btn_toggle_edit_mode_done {
  display: flex;
  justify-content: flex-end;
  width: 100% !important;
}
.st-key-btn_toggle_edit_mode_edit button,
.st-key-btn_toggle_edit_mode_done button {
  width: 34px !important;
  min-width: 34px !important;
  height: 34px !important;
  min-height: 34px !important;
  padding: 0 !important;
  border-radius: 10px !important;
  border: none !important;
  box-shadow: 0 2px 6px rgba(249, 115, 22, 0.35) !important;
  display: inline-flex !important;
  align-items: center;
  justify-content: center;
}
.st-key-btn_toggle_edit_mode_edit button {
  background: #F97316 !important;
}
.st-key-btn_toggle_edit_mode_edit button:hover {
  background: #EA580C !important;
}
.st-key-btn_toggle_edit_mode_done button {
  background: #10B981 !important;
  box-shadow: 0 2px 6px rgba(16, 185, 129, 0.35) !important;
}
.st-key-btn_toggle_edit_mode_done button:hover {
  background: #059669 !important;
}
.st-key-btn_toggle_edit_mode_edit button *,
.st-key-btn_toggle_edit_mode_done button * {
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  fill: #FFFFFF !important;
  margin: 0 !important;
}

/* Import Data popover button */
[data-testid="stPopover"] > div > button,
[data-testid="stPopover"] button,
[data-testid="stPopover"] [data-testid="stBaseButton-secondary"],
[data-testid="stPopover"] [data-baseweb="button"] {
  background: linear-gradient(135deg, #5B46F6 0%, #7C3AED 100%) !important;
  background-color: #5B46F6 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  border: 1px solid #A78BFA !important;
  border-radius: 11px !important;
  min-height: 40px !important;
  padding: 0.5rem 1.05rem !important;
  font-size: 13px !important;
  font-weight: 700 !important;
  letter-spacing: 0.01em !important;
  box-shadow: 0 6px 18px rgba(91, 70, 246, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.28) !important;
}
[data-testid="stPopover"] button *,
[data-testid="stPopover"] [data-baseweb="button"] * {
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
}
/* Import panel: open centered on the screen so its preview and the
   Import this data button are fully visible. */
[data-testid="stPopoverBody"] {
  position: fixed !important;
  top: 50% !important;
  left: 50% !important;
  transform: translate(-50%, -50%) !important;
  z-index: 1000 !important;
  margin: 0 !important;
}
[data-testid="stPopoverBody"] {
  width: min(520px, 90vw) !important;
  max-width: 520px !important;
  max-height: 82vh !important;
  overflow-y: auto !important;
}

/* Inputs and compact table finish */
[data-testid="stTextInput"] input {
  border-radius: 10px !important;
  border-color: #E3DDF2 !important;
  background: #FFFFFF !important;
}
[data-testid="stDataEditor"] {
  border: 1px solid #E5DFF1 !important;
  border-radius: 13px !important;
  overflow: hidden !important;
  background: #FFFFFF !important;
}

/* Cards */
.q-card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 13px 18px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}

/* 4-column top stat strip */
.stat-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 10px;
  margin-bottom: 10px;
}
.stat-box {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 10px 13px;
  display: flex;
  align-items: center;
  gap: 12px;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.025);
}
.stat-icon {
  width: 33px; height: 33px; border-radius: 10px;
  display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.stat-lbl { font-size: 11px; color: #64748B; font-weight: 500; }
.stat-val { font-size: 19px; font-weight: 800; color: #0F172A; line-height: 1.2; margin-top: 1px; font-variant-numeric: tabular-nums; }
.stat-sub { font-size: 10.5px; color: #64748B; margin-top: 1px; }
.stat-sub.good { color: #059669; font-weight: 600; }
.stat-sub.orange { color: var(--orange-d); font-weight: 600; }

/* Final recommendation Winner Cup card */
.winner-showcase {
  position: relative;
  overflow: hidden;
  border-radius: 16px;
  border: 1px solid rgba(167, 139, 250, 0.45);
  background:
    radial-gradient(circle at 12% 18%, rgba(251, 191, 36, 0.22), transparent 36%),
    radial-gradient(circle at 90% 14%, rgba(167, 139, 250, 0.24), transparent 40%),
    radial-gradient(circle at 86% 92%, rgba(16, 185, 129, 0.14), transparent 34%),
    linear-gradient(165deg, #F8F6FF 0%, #FFFFFF 55%, #FFFBEB 100%);
  padding: 9px 14px 9px 14px;
  box-shadow: 0 4px 14px rgba(91, 70, 246, 0.08);
}
.ws-top-strip {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 1px;
}
.ws-kicker {
  font-size: 10px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: #6D28D9;
}
.ws-rank-pill {
  background: linear-gradient(90deg, #FEF3C7 0%, #FDE68A 100%);
  color: #92400E;
  border: 1px solid #F59E0B;
  font-size: 9.5px;
  font-weight: 800;
  padding: 1.5px 7px;
  border-radius: 999px;
}
.ws-emblem-wrap {
  display: flex;
  justify-content: center;
  margin: -4px auto -2px auto;
}
.ws-ribbon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(180deg, #FCD34D 0%, #F59E0B 100%);
  color: #1E1B4B;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 10px;
  font-weight: 800;
  padding: 2.5px 13px;
  border-radius: 6px;
  box-shadow: 0 2px 6px rgba(217, 119, 6, 0.25);
}
.ws-ribbon-row {
  display: flex;
  justify-content: center;
  margin-top: -3px;
}
.ws-winner-pill {
  display: flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, #5B21B6 0%, #7C3AED 55%, #6D28D9 100%);
  color: #FFFFFF;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 15.5px;
  font-weight: 800;
  letter-spacing: -0.015em;
  padding: 4px 14px;
  border-radius: 11px;
  margin: 3px auto 4px auto;
  box-shadow: 0 4px 12px rgba(91, 33, 182, 0.25);
  border: 1px solid rgba(221, 214, 254, 0.45);
}
.ws-score-row {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  font-size: 11.5px;
  font-weight: 700;
  color: #1E293B;
  margin-bottom: 5px;
}
.ws-score-num {
  color: #EA580C;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}
.ws-meta {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 6px;
  padding: 6px 4px 0 4px;
  border-top: 1px solid rgba(148, 163, 184, 0.22);
  text-align: center;
}
.rm-lbl { font-size: 9px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 700; }
.rm-val { font-size: 12px; font-weight: 800; color: #0F172A; margin-top: 1px; font-variant-numeric: tabular-nums; }
.rm-val.agree { color: #059669; }
.rm-val.split { color: var(--orange-d); }

/* Comparative ranking bars */
.cmp-header {
  display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 7px;
}
.cmp-title { font-size: 15px; font-weight: 700; color: #0F172A; }
.cmp-sub { font-size: 11.5px; color: #64748B; margin-top: 1px; }
.cmp-scale { font-size: 10.5px; color: #94A3B8; }

.rank-row {
  display: grid;
  grid-template-columns: 22px 120px 1fr;
  align-items: center;
  gap: 9px;
  padding: 4px 0;
}
.rk-num {
  width: 20px; height: 20px; border-radius: 6px;
  background: #F1F5F9; color: #475569;
  font-size: 11px; font-weight: 700;
  display: flex; align-items: center; justify-content: center;
}
.rk-num.top1 {
  background: linear-gradient(135deg, #F59E0B 0%, #EA580C 100%);
  color: #FFFFFF;
}
.rk-company {
  font-size: 12px;
  font-weight: 600;
  color: #1E293B;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.rk-bars { display: flex; flex-direction: column; gap: 3px; }
.bar-line { display: flex; align-items: center; gap: 7px; }
.bar-track { flex: 1; height: 4px; background: #F1F5F9; border-radius: 999px; overflow: hidden; }
.bar-ahp { height: 100%; background: var(--violet); border-radius: 999px; }
.bar-ahp.lead { background: linear-gradient(90deg, var(--violet) 0%, var(--orange) 100%); }
.bar-topsis { height: 100%; background: var(--green); border-radius: 999px; }
.bar-val { font-size: 10px; color: #64748B; width: 28px; text-align: right; font-variant-numeric: tabular-nums; }

.cmp-legend {
  display: flex; justify-content: flex-end; gap: 14px;
  margin-top: 5px; font-size: 10.5px; color: #64748B;
}
.leg-dot { width: 7px; height: 7px; border-radius: 999px; display: inline-block; margin-right: 4px; }

/* Bottom Decision Criteria Weights strip */
.w-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 9px;
  margin-top: 8px;
}
.w-card-cell {
  background: #FAFBFD;
  border: 1px solid #EEF2F6;
  border-radius: 11px;
  padding: 8px 9px;
}
.w-item-top { display: flex; align-items: center; gap: 5px; margin-bottom: 5px; }
.w-badge-icon {
  width: 22px; height: 22px; border-radius: 7px;
  display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.w-name { font-size: 10.8px; font-weight: 600; color: #1E293B; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.w-pct { margin-left: auto; font-size: 11px; font-weight: 800; color: #0F172A; font-variant-numeric: tabular-nums; }
.w-track { height: 4.5px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }
.w-fill { height: 100%; border-radius: 999px; }
.w-type { font-size: 10px; color: #64748B; margin-top: 5px; font-weight: 500; }
.w-card-cell { box-shadow: 0 5px 12px rgba(15, 23, 42, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.9); transition: transform 0.18s ease, box-shadow 0.18s ease; }
.w-card-cell:hover { transform: translateY(-2px); box-shadow: 0 10px 18px rgba(15, 23, 42, 0.13), inset 0 1px 0 rgba(255, 255, 255, 0.9); }
.w-card-cell .w-track { box-shadow: inset 0 1px 2px rgba(15, 23, 42, 0.16); }
.w-card-cell .w-fill { box-shadow: 0 1px 3px rgba(15, 23, 42, 0.28); }

/* Results & Ranking Banner */
.rec-banner {
  background: linear-gradient(105deg, #4C1D95 0%, #5B46F6 52%, #EA580C 135%);
  border-radius: 14px;
  padding: 12px 18px;
  color: #FFFFFF;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 10px;
  box-shadow: 0 6px 16px rgba(91, 70, 246, 0.20);
}
.rb-left { display: flex; align-items: center; gap: 11px; }
.rb-icon {
  width: 38px; height: 38px; border-radius: 10px;
  background: rgba(255, 255, 255, 0.16);
  border: 1px solid rgba(253, 186, 116, 0.65);
  display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.rb-kicker { font-size: 10px; color: #FDE68A; font-weight: 700; letter-spacing: 0.03em; }
.rb-title { font-size: 17px; font-weight: 800; color: #FFFFFF; margin: 1px 0; }
.rb-sub { font-size: 11.5px; color: #EDE9FE; line-height: 1.4; }
.rb-note { font-size: 11px; color: #FDE68A; font-weight: 600; margin-top: 3px; }
.tie-tag { display: inline-flex; align-items: center; white-space: nowrap; font-size: 9.5px; font-weight: 700; color: #92400E; background: #FEF3C7; border: 1px solid #FDE68A; border-radius: 999px; padding: 0 6px; margin-left: 4px; }
section[data-testid='stSidebar'] [data-testid='stCaptionContainer'] { color: #94A3B8 !important; }
.rb-score { font-size: 26px; font-weight: 800; color: #FFFFFF; line-height: 1; font-variant-numeric: tabular-nums; }
.rb-score span { font-size: 13px; font-weight: 600; color: #FDE68A; }
.res-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 11.5px;
  margin-top: 4px;
}
.res-table th {
  background: #F8FAFC;
  color: #475569;
  font-weight: 600;
  text-align: left;
  padding: 5px 10px;
  border-top: 1px solid #E2E8F0;
  border-bottom: 1px solid #E2E8F0;
}
.res-table td {
  padding: 5px 10px;
  border-bottom: 1px solid #F1F5F9;
  color: #1E293B;
  font-variant-numeric: tabular-nums;
}

/* Larger ranking tables on Results page */
.res-table.res-big{font-size:14.5px;margin:6px 0 8px 0;}
.res-table.res-big th{font-size:12.5px;padding:9px 14px;}
.res-table.res-big td{padding:11px 14px;}
.res-table.res-big .tie-tag{font-size:11px;}

/* Formula boxes on Methodology tab */
.formula-box {
  background: #F8F7FF;
  border: 1px solid #ECEAFE;
  border-radius: 10px;
  padding: 14px 16px;
  text-align: center;
  font-family: 'Inter', monospace;
  font-size: 13px;
  font-weight: 600;
  color: #4F46E5;
  margin: 8px 0 14px 0;
}

/* Custom table styling */
.q-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
  margin-top: 8px;
}
.q-table th {
  background: #F8FAFC;
  color: #334155;
  font-weight: 700;
  font-size: 12px;
  text-align: left;
  padding: 10px 12px;
  border-top: 1px solid #E2E8F0;
  border-bottom: 1px solid #E2E8F0;
}
.q-table th.num, .q-table td.num { text-align: right; }
.co-table th {
  font-size: 14px;
  font-weight: 700;
  color: #1E293B;
  padding: 14px 16px;
  background: #F1F5F9;
  letter-spacing: 0.01em;
}
.co-table th .th-unit {
  font-size: 11.5px;
  font-weight: 500;
  color: #64748B;
  margin-top: 3px;
}
.co-table td {
  font-size: 13.5px;
  padding: 13px 16px;
}
.co-table th { vertical-align: top; }
.co-wrap {
  border: 1px solid #E2E8F0;
  border-radius: 12px;
  overflow: hidden;
  overflow-x: auto;
  margin-bottom: 4px;
  background: #FFFFFF;
}
.co-table tbody tr:last-child td { border-bottom: none; }
.co-table tbody tr.lead-row td { background: #F0FDF4; }
.co-table .hint-cost { color: #EA580C; font-weight: 600; }
.co-table .hint-benefit { color: #059669; font-weight: 600; }

.q-table th .th-unit {
  display: block;
  font-size: 10px;
  font-weight: 500;
  color: #64748B;
  margin-top: 2px;
}
.q-table td {
  padding: 11px 12px;
  border-bottom: 1px solid #F1F5F9;
  color: #1E293B;
  font-variant-numeric: tabular-nums;
}

/* =====================================================================
   WARM ORANGE (#F97316) SLIDERS, RADIOS & WEIGHT CARD UI
   ===================================================================== */
[data-testid="stDataFrame"] {
  border: 1px solid #E2E8F0;
  border-radius: 12px;
  overflow: hidden;
}

/* Native accent-color fallback for all inputs */
.stApp input[type="range"],
.stApp input[type="radio"] {
  accent-color: #F97316 !important;
}

/* --- SLIDER TRACK & FILL (OVERRIDING STREAMLIT INLINE RGB(255, 75, 75)) --- */
div[data-testid="stSlider"] [data-baseweb="slider"] {
  padding-top: 6px !important;
  padding-bottom: 6px !important;
}

/* Unfilled background track */
div[data-testid="stSlider"] [data-baseweb="slider"] > div,
div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
  background: #E2E8F0 !important;
  background-color: #E2E8F0 !important;
  height: 6px !important;
  border-radius: 999px !important;
}

/* Active filled progress bar */
div[data-testid="stSlider"] [data-baseweb="slider"] [style*="255, 75, 75"],
div[data-testid="stSlider"] [data-baseweb="slider"] [style*="255, 43, 43"],
div[data-testid="stSlider"] [data-baseweb="slider"] [style*="#ff4b4b" i],
div[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:first-child,
div[data-testid="stSlider"] [data-testid="stSliderTrackFill"] {
  background: linear-gradient(90deg, #F97316 0%, #FB923C 100%) !important;
  background-color: #F97316 !important;
  height: 6px !important;
  border-radius: 999px !important;
}

/* Slider Thumb (Handle) */
div[data-testid="stSlider"] [role="slider"],
div[data-testid="stSlider"] [role="slider"][style*="255, 75, 75"] {
  background: #FFFFFF !important;
  background-color: #FFFFFF !important;
  border: 3px solid #F97316 !important;
  box-shadow: 0 2px 6px rgba(249, 115, 22, 0.35) !important;
  width: 18px !important;
  height: 18px !important;
  transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

div[data-testid="stSlider"] [role="slider"]:hover,
div[data-testid="stSlider"] [role="slider"]:focus {
  transform: scale(1.14) !important;
  border-color: #EA580C !important;
  box-shadow: 0 0 0 5px rgba(249, 115, 22, 0.18) !important;
}

/* --- SEGMENTED PILL RADIO BUTTONS --- */
div[data-testid="stRadio"] > div[role="radiogroup"] {
  display: inline-flex !important;
  background: #F1F5F9 !important;
  padding: 4px !important;
  border-radius: 11px !important;
  border: 1px solid #E2E8F0 !important;
  gap: 4px !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"] {
  background: transparent !important;
  padding: 6px 14px !important;
  border-radius: 8px !important;
  margin-right: 0 !important;
  transition: all 0.15s ease !important;
  cursor: pointer !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
  background: #FFFFFF !important;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08) !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
  border: 2px solid #CBD5E1 !important;
  background-color: #FFFFFF !important;
  width: 16px !important;
  height: 16px !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child,
div[data-testid="stRadio"] [style*="255, 75, 75"],
div[data-testid="stRadio"] [style*="255, 43, 43"],
div[data-testid="stRadio"] [style*="#ff4b4b" i] {
  border-color: #F97316 !important;
  background-color: #F97316 !important;
  background: #F97316 !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child > div {
  background-color: #FFFFFF !important;
  background: #FFFFFF !important;
  width: 6px !important;
  height: 6px !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"] p {
  font-size: 12.5px !important;
  font-weight: 600 !important;
  color: #64748B !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
  color: #EA580C !important;
  font-weight: 700 !important;
}

/* --- INDIVIDUAL CRITERION SLIDER CARD --- */
.slider-card-header {
  background: #FAFBFD;
  border: 1px solid #E8ECF4;
  border-bottom: none;
  border-radius: 12px 12px 0 0;
  padding: 10px 12px 4px 12px;
  display: flex;
  align-items: center;
  gap: 8px;
}

.slider-card-header.is-top {
  background: linear-gradient(135deg, #FFF7ED 0%, #FFFFFF 100%);
  border-color: #FDBA74;
}

div[data-testid="stVerticalBlock"]:has(> div > .slider-card-header) div[data-testid="stSlider"] {
  background: #FAFBFD;
  border: 1px solid #E8ECF4;
  border-top: none;
  border-radius: 0 0 12px 12px;
  padding: 2px 14px 10px 14px !important;
  margin-bottom: 8px !important;
}

div[data-testid="stVerticalBlock"]:has(> div > .slider-card-header.is-top) div[data-testid="stSlider"] {
  background: #FFFFFF;
  border-color: #FDBA74;
}

/* =====================================================================
   WEIGHTS & COMPARISONS PAGE — SINGLE-SCREEN & RICH VISUALS
   ===================================================================== */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF !important;
  border: 1px solid #E3E6F0 !important;
  border-radius: 16px !important;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
  padding: 0.75rem 0.95rem !important;
}

.w-hero-strip {
  background: linear-gradient(135deg, #EEF2FF 0%, #F5F3FF 55%, #FFF7ED 100%);
  border: 1px solid #E0E7FF;
  border-radius: 12px;
  padding: 9px 12px;
  margin-bottom: 8px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}
.w-hero-title {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 14.5px;
  font-weight: 800;
  color: #1E1B4B;
}
.w-hero-sub {
  font-size: 11px;
  color: #475569;
  margin-top: 1px;
}

.saaty-guide-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  background: #FAF9FF;
  border: 1px solid #ECEAFE;
  border-radius: 10px;
  padding: 6px 9px;
  margin: 2px 0 8px 0;
  font-size: 10.5px;
  color: #475569;
  align-items: center;
}
.sg-chip {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 6px;
  padding: 1.5px 6px;
  font-weight: 600;
  color: #1E293B;
}
.sg-chip.accent {
  background: #FFF7ED;
  border-color: #FDBA74;
  color: #C2410C;
}

.weight-row-head {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 5px 0 0 0;
  min-height: 22px;
}
.weight-row-name { font-size: 12px; font-weight: 650; color: #1E293B; }
.weight-row-value {
  margin-left: auto;
  font-size: 12.5px;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  padding: 2px 10px;
  border-radius: 999px;
}
.stSlider { padding-top: 0 !important; padding-bottom: 0 !important; }
[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] { display: none !important; }

/* ===== Motion & small visual touches ===== */
@keyframes fadeUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes growX { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes glowPulse { 0%, 100% { box-shadow: 0 0 0 0 rgba(251, 191, 36, 0.45); } 50% { box-shadow: 0 0 0 10px rgba(251, 191, 36, 0); } }
@keyframes floatY { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-3px); } }

[data-testid="stVerticalBlockBorderWrapper"],
.q-card,
.rec-banner { animation: fadeUp 0.45s ease both; }

.bar-grow { transform-origin: left center; animation: growX 0.9s cubic-bezier(0.2, 0.8, 0.2, 1) both; }
.rb-icon { animation: glowPulse 2.4s ease-in-out infinite; }
.rb-icon svg { animation: floatY 2.6s ease-in-out infinite; }
.co-table tbody tr.lead-row svg { display: inline-block; vertical-align: -2px; animation: floatY 2.6s ease-in-out infinite; }

.co-table tbody tr { transition: background 0.15s ease; }
.co-table tbody tr:hover td { background: #FFF7ED; }
.co-table tbody tr.lead-row:hover td { background: #DCFCE7; }
.pm-table td { transition: filter 0.15s ease; }
.pm-table td:hover { filter: brightness(0.94); }

.stButton > button { transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease; }
.stButton > button:hover { transform: translateY(-1px); }
.stButton > button:active { transform: translateY(0); }

.t-ic {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border-radius: 7px;
  margin-right: 8px;
  vertical-align: middle;
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}

/* Pairwise labels: fix size + clipping */
[data-testid="stSelectbox"] [data-testid="stWidgetLabel"] p {
  font-size: 11.5px !important;
  font-weight: 700 !important;
  color: #334155 !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
}
.pair-cap {
  display: block;
  font-size: 10.5px;
  color: #64748B;
  margin-top: -4px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.pair-cap b { color: #4732E3; font-weight: 700; }

/* Live pairwise matrix preview */
.pm-head { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; margin-bottom:6px; }
.pm-chips { display:flex; gap:8px; flex-wrap:wrap; }
.pm-chip { font-size:11px; font-weight:700; padding:4px 10px; border-radius:999px; background:#F3EFFF; color:#6543B8; border:1px solid #E3D9FA; }
.pm-chip.ok { background:#ECFDF5; color:#047857; border-color:#A7F3D0; }
.pm-chip.warn { background:#FFF7ED; color:#C2410C; border-color:#FDBA74; }
.pm-table { table-layout: fixed; width: 100%; }
.pm-table th, .pm-table td { text-align:center; padding:12px 8px; font-size:13.5px; }
.cc-row { display:flex; justify-content:space-between; align-items:center; padding:9px 0; border-bottom:1px dashed #E2E8F0; font-size:12.5px; color:#475569; }
.cc-row b { color:#0F172A; font-variant-numeric:tabular-nums; }
.cc-row b.ok { color:#059669; }
.cc-row b.warn { color:#C2410C; }
.pm-table th.row-h { text-align:left; background:#F8FAFC; color:#334155; font-weight:700; }
.pm-table td.diag { background:#F8FAFC; color:#94A3B8; }
.pm-table td.fav { color:#3B2BC4; font-weight:700; }
.pm-table td.pm-w { text-align:left; min-width:150px; }
.pm-table td.pm-w b { display:inline-block; min-width:36px; text-align:right; margin-left:8px; font-variant-numeric:tabular-nums; }
.pm-bar { display:inline-block; vertical-align:middle; width:90px; height:6px; background:#EEF2F6; border-radius:999px; overflow:hidden; }
.pm-bar > div { height:100%; border-radius:999px; }
.pm-note { font-size:11px; color:#64748B; margin-top:8px; }

/* Compact selectboxes in 5-col pairwise grid */
[data-testid="stSelectbox"] label {
  font-size: 10.8px !important;
  font-weight: 700 !important;
  color: #334155 !important;
  margin-bottom: 2px !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  min-height: 32px !important;
  height: 32px !important;
  border-radius: 9px !important;
  font-size: 12px !important;
  font-weight: 700 !important;
  background: #FAFBFD !important;
  border-color: #CBD5E1 !important;
  transition: border-color 0.15s ease, background 0.15s ease;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover {
  border-color: #7C3AED !important;
  background: #F8F7FF !important;
}

/* Right column: Consistency + Live Priority Breakdown */
.cons-banner {
  border-radius: 12px;
  padding: 10px 12px;
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
}
.cons-banner.ok {
  background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
  border: 1px solid #A7F3D0;
}
.cons-banner.warn {
  background: linear-gradient(135deg, #FFF7ED 0%, #FEF2F2 100%);
  border: 1px solid #FDBA74;
}
.cons-badge-ic {
  width: 34px; height: 34px; border-radius: 10px;
  display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.cons-h { font-size: 13.5px; font-weight: 800; color: #0F172A; line-height: 1.2; }
.cons-p { font-size: 10.8px; color: #475569; margin-top: 2px; line-height: 1.35; }

.cons-kpis {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 6px;
  margin-bottom: 9px;
}
.ck-cell {
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-radius: 9px;
  padding: 6px 8px;
  text-align: center;
}
.ck-lbl { font-size: 9.5px; color: #64748B; font-weight: 600; text-transform: uppercase; }
.ck-val { font-size: 12.5px; font-weight: 800; color: #0F172A; margin-top: 1px; font-variant-numeric: tabular-nums; }

.live-weights-box {
  background: #FAFBFD;
  border: 1px solid #E8ECF4;
  border-radius: 11px;
  padding: 8px 10px;
}
.live-weights-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 6px;
  font-size: 11px;
  font-weight: 800;
  color: #1E1B4B;
}
.live-w-row {
  display: grid;
  grid-template-columns: 20px 115px 1fr 34px;
  align-items: center;
  gap: 6px;
  margin-bottom: 5px;
  font-size: 10.8px;
}
.live-w-row:last-child { margin-bottom: 0; }
.live-w-track {
  height: 5px;
  background: #E2E8F0;
  border-radius: 999px;
  overflow: hidden;
}
.live-w-fill {
  height: 100%;
  border-radius: 999px;
}

.cons-note {
  margin-top: 8px;
  padding: 7px 9px;
  border-radius: 9px;
  background: #F8F7FF;
  border: 1px solid #ECEAFE;
  color: #475569;
  font-size: 10.3px;
  line-height: 1.4;
  margin-bottom: 10px;
}
.cons-note b { color: #312E81; }

@media (max-width: 1100px) {
  .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
  .w-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 900px) {
  .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .w-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .rank-row { grid-template-columns: 22px 100px 1fr; }
}
.gap-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  background: rgba(255, 255, 255, 0.16);
  border: 1px solid rgba(255, 255, 255, 0.28);
  color: #FFFFFF;
  font-size: 11px;
  font-weight: 700;
  padding: 4px 10px;
  border-radius: 999px;
  margin-top: 6px;
}
.rank-badge-pill {
  font-size: 10px;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 999px;
  background: #F1F5F9;
  color: #475569;
  white-space: nowrap;
}
.rank-badge-pill.leader {
  background: #FFF7ED;
  color: #C2410C;
  border: 1px solid #FDBA74;
}

@media (max-width: 600px) {
  .stat-grid, .w-grid { grid-template-columns: 1fr; }
  .page-title { font-size: 23px !important; }
}

/* Force the sidebar layout to remain expanded and visible. */
[data-testid="stSidebar"],
section[data-testid="stSidebar"] {
  display: block !important;
  visibility: visible !important;
  opacity: 1 !important;
  transform: none !important;
  width: 329px !important;
  min-width: 329px !important;
  max-width: 329px !important;
  flex: 0 0 329px !important;
  margin-left: 0 !important;
}
[data-testid="stSidebar"] > div,
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  visibility: visible !important;
  opacity: 1 !important;
}

/* ---- Company data page ---- */
.ttl-wrap { display: flex; align-items: center; gap: 12px; }
.ttl-wrap::before { content: ""; width: 5px; height: 34px; border-radius: 3px; background: linear-gradient(#5B46F6, #F97316); }
.sec-title { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 21px; font-weight: 800; letter-spacing: -0.01em; color: #0F172A; line-height: 1.15; }
.sec-saved { font-size: 12px; color: #64748B; margin-top: 2px; }
.sec-saved i { color: #059669; font-style: normal; }
.org-row { font-size: 13px; color: #64748B; background: #F6F4FF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 9px 14px; }
.org-row b { color: #0F172A; font-weight: 600; }
[class*="st-key-btn_toggle_edit_mode"] button {
  background: #F97316 !important; border: 0 !important; border-radius: 10px !important; font-weight: 700 !important;
}
[class*="st-key-btn_toggle_edit_mode"] button, [class*="st-key-btn_toggle_edit_mode"] button * { color: #2B1200 !important; }
.st-key-btn_reset_data button, .st-key-org_rename_popover button { border-radius: 10px !important; font-weight: 600 !important; }
.status-strip.cols3 { grid-template-columns: repeat(3, 1fr); }
.status-cell.lead .stat-val { color: #059669; }
@media (max-width: 760px) {
  .status-strip.cols3 { grid-template-columns: 1fr; }
  .status-strip.cols3 .status-cell { border-left: 0; border-top: 1px solid var(--line); }
  .status-strip.cols3 .status-cell:first-child { border-top: 0; }
}
.co-table th .pill { display: inline-block; margin-top: 5px; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; }
.co-table th .pill.cost { background: #FFEDD5; color: #C2410C; }
.co-table th .pill.ben { background: #D1FAE5; color: #047857; }
.co-table td.best { color: #059669; font-weight: 800; }
.co-table td.best::after { content: " ✓"; font-size: 11px; font-weight: 800; }
.co-table tbody tr.lead-row td { background: #FFF8E6; }
.co-table tbody tr.lead-row td:first-child { box-shadow: inset 4px 0 0 #F59E0B; }
.co-table tbody tr.lead-row:hover td { background: #FFF1CC; }
.lead-badge { display: inline-flex; align-items: center; gap: 4px; vertical-align: 1px; margin-left: 8px; font-size: 11px; font-weight: 800; color: #4A2A00; background: linear-gradient(135deg, #FDE68A, #F59E0B); border-radius: 999px; padding: 2px 9px; }
.co-legend { padding: 11px 18px; font-size: 12px; color: #64748B; border-top: 1px solid #E2E8F0; display: flex; gap: 18px; flex-wrap: wrap; }
.co-legend .g { color: #059669; }

/* ---- Company table: clearer, higher-contrast layout ---- */
.co-wrap { border: 1px solid #DCE3EC !important; border-radius: 14px !important; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05); }
.co-table { font-size: 15px !important; }
.co-table th {
  background: #F1F4F9 !important; padding: 12px 16px !important; vertical-align: middle !important;
  border-top: 0 !important; border-bottom: 2px solid #DCE3EC !important; border-left: 0 !important; border-right: 0 !important;
}
.co-table th.num, .co-table td.num { text-align: center !important; }
.co-table th .th-name { font-size: 14px; font-weight: 800; color: #0F172A; white-space: nowrap; }
.co-table th .th-unit-inline { font-size: 12px; font-weight: 600; color: #64748B; }
.co-table th .th-meta { margin-top: 6px; }
.co-table th .pill { margin-top: 0 !important; font-size: 11.5px !important; padding: 2px 9px !important; }
.co-table th:first-child { font-size: 14px; font-weight: 800; color: #0F172A; }
.co-table td {
  padding: 12px 16px !important; font-size: 15.5px !important; color: #0F172A !important;
  font-weight: 600; font-variant-numeric: tabular-nums;
  border-left: 0 !important; border-right: 0 !important; border-bottom: 1px solid #EDF1F6 !important;
}
.co-table td:first-child { font-size: 15px !important; }
.co-table td:first-child b { font-weight: 700; }
.co-table tbody tr:nth-child(even):not(.lead-row) td { background: #FAFBFD; }
.co-table tbody tr:hover:not(.lead-row) td { background: #F3F0FF !important; }
.co-table td.best { color: #0F172A !important; }
.co-table td.best::after { content: none !important; }
.best-chip {
  display: inline-block; min-width: 54px; padding: 3px 10px; border-radius: 999px;
  background: #DCFCE7; border: 1px solid #86EFAC; color: #047857; font-weight: 800;
}
.best-chip.sm { min-width: 0; padding: 0 6px; font-size: 11px; vertical-align: 1px; }
.co-legend { font-size: 12.5px !important; align-items: center; }

/* ---- Company table: distinguished (but light) header row ---- */
.co-table thead th {
  background: #F4F2FF !important;
  border-bottom: 2px solid #DDD6FE !important; padding: 13px 16px 11px 16px !important;
}
.co-table thead th:first-child { color: #1E1B4B !important; font-size: 14.5px !important; box-shadow: inset 0 3px 0 #A78BFA; }
.co-table thead th + th { border-left: 1px solid #E9E5FB !important; }
.co-table th .th-name {
  display: inline-flex; align-items: center; gap: 7px;
  color: #1E1B4B !important; font-size: 14.5px !important; font-weight: 800 !important;
}
.co-table th .th-ic {
  width: 22px; height: 22px; border-radius: 7px; flex-shrink: 0;
  display: inline-flex; align-items: center; justify-content: center;
}
.co-table th .th-unit-inline { color: #64748B !important; font-weight: 600 !important; font-size: 12.5px !important; }
.co-table th .th-meta { margin-top: 7px !important; }
.co-table th .pill { font-size: 11.5px !important; font-weight: 700 !important; padding: 2px 9px !important; }

/* ---- Company table: compact sizing ---- */
.co-table { font-size: 13.5px !important; }
.co-table thead th { padding: 9px 12px 8px 12px !important; }
.co-table thead th:first-child { font-size: 13px !important; }
.co-table th .th-name { font-size: 13px !important; gap: 6px !important; }
.co-table th .th-ic { width: 19px !important; height: 19px !important; border-radius: 6px !important; }
.co-table th .th-ic svg { width: 11px !important; height: 11px !important; }
.co-table th .th-unit-inline { font-size: 11.5px !important; }
.co-table th .th-meta { margin-top: 5px !important; }
.co-table th .pill { font-size: 10.5px !important; padding: 1px 8px !important; }
.co-table td { padding: 8px 12px !important; font-size: 14px !important; }
.co-table td:first-child { font-size: 13.5px !important; }
.best-chip { min-width: 44px !important; padding: 1px 8px !important; }
.best-chip.sm { min-width: 0 !important; padding: 0 6px !important; }
.lead-badge { font-size: 10.5px !important; padding: 1px 8px !important; }
.co-legend { padding: 8px 14px !important; font-size: 12px !important; }

/* ---- Footer export: small, quiet secondary button ---- */
.st-key-btn_download_ranking_csv button {
  min-height: 32px !important; height: 32px !important; padding: 0 12px !important;
  background: transparent !important; border: 1px solid #D9CCFA !important; border-radius: 999px !important;
  box-shadow: none !important; color: #5B21B6 !important;
}
.st-key-btn_download_ranking_csv button p { font-size: 12px !important; font-weight: 700 !important; color: #5B21B6 !important; }
.st-key-btn_download_ranking_csv button:hover { background: #F5F3FF !important; border-color: #A78BFA !important; }

/* ---- Company data page: unified header buttons ---- */
.st-key-import_data_popover[class] button,
.st-key-btn_reset_data[class] button,
.st-key-org_rename_popover[class] button {
  background: #FFFFFF !important; background-color: #FFFFFF !important;
  color: #4C1D95 !important; -webkit-text-fill-color: #4C1D95 !important;
  border: 1px solid #D9CCFA !important; border-radius: 10px !important;
  min-height: 38px !important; height: 38px !important; padding: 0 14px !important;
  font-size: 13px !important; font-weight: 700 !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05) !important;
}
.st-key-import_data_popover[class] button *,
.st-key-btn_reset_data[class] button *,
.st-key-org_rename_popover[class] button * {
  color: #4C1D95 !important; -webkit-text-fill-color: #4C1D95 !important; fill: #4C1D95 !important;
}
.st-key-import_data_popover[class] button:hover,
.st-key-btn_reset_data[class] button:hover,
.st-key-org_rename_popover[class] button:hover {
  background: #F5F3FF !important; background-color: #F5F3FF !important; border-color: #A78BFA !important;
}
.st-key-org_rename_popover[class] button { padding: 0 !important; }
.st-key-org_rename_popover[class] button [data-testid="stIconMaterial"] { font-size: 17px !important; }
.st-key-org_rename_popover[class] button [data-testid="stPopoverChevron"],
.st-key-org_rename_popover[class] button svg:last-child:not(:first-child) { display: none !important; }
/* "Import this data" confirm button inside the import popover: keep it the
   visible primary action (the header-button rules above would make it white). */
.st-key-btn_confirm_import_popover[class] button {
  background: #6D28D9 !important; background-image: none !important;
  background-color: #6D28D9 !important;
  color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
  border: 1px solid #5B21B6 !important; border-radius: 10px !important;
  min-height: 42px !important; height: auto !important; padding: 0 16px !important;
  font-size: 14px !important; font-weight: 800 !important; letter-spacing: 0.01em !important;
  text-shadow: 0 1px 2px rgba(46,16,101,.35) !important;
  box-shadow: 0 4px 12px rgba(76,29,149,.28) !important;
}
.st-key-btn_confirm_import_popover[class] button * {
  color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; fill: #FFFFFF !important;
  text-shadow: 0 1px 2px rgba(46,16,101,.35) !important;
}
.st-key-btn_confirm_import_popover[class] button:hover { filter: brightness(1.06) !important; }
/* Center the confirm button inside the import popover instead of full width. */
.st-key-btn_confirm_import_popover { display: flex !important; justify-content: center !important; width: 100% !important; }
.st-key-btn_confirm_import_popover > div,
.st-key-btn_confirm_import_popover [data-testid="stButton"] { width: auto !important; display: flex !important; justify-content: center !important; }
.st-key-btn_confirm_import_popover[class] button { width: auto !important; min-width: 200px !important; }
/* Edit / Done: the one filled (primary) action, full label */
.st-key-btn_toggle_edit_mode_edit button,
.st-key-btn_toggle_edit_mode_done button {
  width: 100% !important; min-width: 0 !important;
  height: 38px !important; min-height: 38px !important; padding: 0 14px !important;
  border-radius: 10px !important; gap: 6px !important;
  font-size: 13px !important; font-weight: 700 !important;
}
.st-key-btn_toggle_edit_mode_edit button {
  background: linear-gradient(135deg, #5B46F6 0%, #7C3AED 100%) !important;
  box-shadow: 0 4px 12px rgba(91, 70, 246, 0.32) !important;
}
.st-key-btn_toggle_edit_mode_edit button:hover { filter: brightness(1.07); }
.st-key-btn_toggle_edit_mode_edit button *,
.st-key-btn_toggle_edit_mode_done button * {
  color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; fill: #FFFFFF !important;
}
.org-row { height: 38px; box-sizing: border-box; display: flex; align-items: center; gap: 4px; padding: 0 14px !important; }

/* ---- Criteria & weighting page ---- */
.scale-wrap { margin: 2px 0 12px 0; }
.scale-bar { height: 10px; border-radius: 6px; background: linear-gradient(90deg, #C7D2FE, #5B46F6 60%, #F97316); }
.scale-ticks { display: flex; justify-content: space-between; font-size: 11.5px; color: #64748B; margin-top: 6px; gap: 8px; flex-wrap: wrap; }
.scale-ticks b { color: #0F172A; font-weight: 700; }
.scale-note { font-size: 11.5px; color: #64748B; margin-top: 6px; }
.pt-names { display: flex; justify-content: space-between; align-items: center; font-size: 14px; font-weight: 700; }
.pt-names .w { color: #5B46F6; }
.pt-names .l { color: #64748B; font-weight: 600; }
.pt-names .x { font-size: 11px; font-weight: 800; color: #FFFFFF; background: #5B46F6; border-radius: 999px; padding: 2px 9px; }
.pt-names .x.eq { background: #94A3B8; }
.pt-track { height: 8px; border-radius: 5px; overflow: hidden; background: #E2E8F0; margin: 9px 0 8px 0; }
.pt-track i { display: block; height: 100%; background: linear-gradient(90deg, #7C6CFF, #5B46F6); }
.pw-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 8px; }
.pw-total { font-size: 12px; font-weight: 700; color: #059669; background: #E3F6EE; border-radius: 999px; padding: 4px 11px; white-space: nowrap; }
.pw-row { display: grid; grid-template-columns: 34px 1fr auto; align-items: center; gap: 12px; padding: 8px 0; }
.pw-ic { width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center; }
.pw-name { font-size: 13.5px; font-weight: 600; color: #0F172A; margin-bottom: 6px; }
.pw-tag { font-size: 10.5px; font-weight: 700; color: #8A5200; background: #FFF4DC; border: 1px solid #F59E0B; border-radius: 999px; padding: 1px 8px; margin-left: 8px; }
.pw-bar { height: 12px; border-radius: 7px; background: #E2E8F0; overflow: hidden; }
.pw-bar i { display: block; height: 100%; border-radius: 7px; }
.pw-pct { font-size: 18px; font-weight: 800; color: #0F172A; font-variant-numeric: tabular-nums; }
.pw-row.top .pw-pct { font-size: 26px; color: #EA580C; }
.cg { position: relative; height: 14px; border-radius: 8px; background: linear-gradient(90deg, #34D399 0 50%, #FBBF24 50% 100%); margin: 38px 0 8px 0; }
.cg .lim { position: absolute; left: 50%; top: -6px; bottom: -6px; width: 2px; background: #0F172A; }
.cg .mk { position: absolute; top: -28px; transform: translateX(-50%); font-size: 12px; font-weight: 800; }
.cg .mk em { position: absolute; left: 50%; top: 20px; width: 3px; height: 30px; border-radius: 2px; transform: translateX(-50%); }
.cg-scale { display: grid; grid-template-columns: 1fr auto 1fr; font-size: 11.5px; color: #64748B; }
.cg-scale span:last-child { text-align: right; }
.cg-ok { display: flex; gap: 12px; align-items: center; background: #E3F6EE; border-radius: 14px; padding: 12px 14px; margin-top: 14px; }
.cg-ok.warn { background: #FFEDD5; }
.cg-ok b { display: block; font-size: 14.5px; color: #0F172A; }
.cg-ok span { font-size: 12.5px; color: #64748B; }
.cg-ok .tick { width: 32px; height: 32px; border-radius: 50%; background: #059669; color: #FFFFFF; display: flex; align-items: center; justify-content: center; font-weight: 800; flex: none; }
.cg-ok.warn .tick { background: #EA580C; }

/* ---- weights page structure fixes ---- */
.sec-title { word-spacing: 0.14em; letter-spacing: -0.005em; }
.hd-rule { height: 1px; background: #E2E8F0; margin: 6px 0 14px 0; }
.card-head-line { padding-bottom: 12px; border-bottom: 1px solid #E2E8F0; margin-bottom: 4px; }
.pw-head { padding-bottom: 12px; border-bottom: 1px solid #E2E8F0; margin-bottom: 6px; }
.pw-row { grid-template-columns: 34px 1fr 66px; }
.pw-pct { text-align: right; }
.scale-wrap { background: #F6F4FF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 12px 16px 10px 16px; margin: 0 0 14px 0; }
.st-key-wmode { background: #F6F4FF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 3px; }
.st-key-wmode [data-testid="stHorizontalBlock"] { gap: 3px !important; }
.st-key-wmode button { border: 0 !important; border-radius: 9px !important; min-height: 36px !important; box-shadow: none !important; background: transparent !important; }
.st-key-wmode button p { font-size: 13px !important; font-weight: 600 !important; color: #64748B !important; }
.st-key-wmode button[kind="primary"], .st-key-wmode [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #5B46F6, #7C3AED) !important; box-shadow: 0 4px 12px rgba(91, 70, 246, 0.35) !important;
}
.st-key-wmode button[kind="primary"] p, .st-key-wmode [data-testid="stBaseButton-primary"] p { color: #FFFFFF !important; }
.st-key-ptiles [data-testid="stVerticalBlock"] { gap: 0.55rem !important; }
.st-key-ptiles [data-baseweb="select"] > div { min-height: 38px; }
.pt-names .x { white-space: nowrap; }
.pt-badge { display: flex; justify-content: center; }
.pt-names .vs { color: #94A3B8; font-weight: 600; }

/* === NEXUS Smart Reference Style: restrained plum + orange === */
:root {
  --bg: #F7F5FA !important;
  --card: #FFFFFF !important;
  --ink: #24213A !important;
  --muted: #756D82 !important;
  --line: #E8E3EE !important;
  --violet: #67358A !important;
  --violet-d: #51266F !important;
  --orange: #F28A35 !important;
  --orange-d: #D96C20 !important;
  --orange-soft: #FFF3E8 !important;
  --orange-line: #F4C18E !important;
  --sidebar: #632B78 !important;
  --primary-color: #F28A35 !important;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background:
    radial-gradient(ellipse at 88% 0%, rgba(255, 220, 184, .28), transparent 33%),
    linear-gradient(135deg, #F7F4FA 0%, #FFFAF6 58%, #F7F3FA 100%) !important;
  color: #24213A !important;
}
html, body, [class*="css"] { color: #24213A; }
.block-container { max-width: 1660px !important; }

/* Sidebar: single controlled plum gradient, with orange only for selection */
[data-testid="stSidebar"],
section[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: linear-gradient(160deg, #A64B83 0%, #78347F 46%, #51266F 100%) !important;
  border-right: 1px solid rgba(255,255,255,.16) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span { color: #FFF9FF; }
.sb-top { border-bottom: 1px solid rgba(255,255,255,.22) !important; }
.sb-brand-name { color: #FFFFFF !important; }
.sb-brand-sub { color: rgba(255,255,255,.78) !important; }
.sb-sec-label { color: rgba(255,255,255,.72) !important; }
.sb-top svg { filter: drop-shadow(0 3px 8px rgba(43,15,64,.22)) !important; }
.sb-brand-dot {
  background: #F5A04C !important;
  border: 1px solid rgba(255,235,205,.8) !important;
  box-shadow: 0 0 0 2px rgba(245,160,76,.13), 0 0 8px rgba(245,160,76,.32) !important;
}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-idle) + [data-testid="stElementContainer"] button,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-idle) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"] {
  color: rgba(255,255,255,.84) !important;
  -webkit-text-fill-color: rgba(255,255,255,.84) !important;
  border-radius: 11px !important;
}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-idle) + [data-testid="stElementContainer"] button:hover,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-idle) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"]:hover {
  background: rgba(255,255,255,.10) !important;
  border-color: rgba(255,255,255,.12) !important;
}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] button,
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active) + [data-testid="stElementContainer"] [data-testid="stBaseButton-secondary"] {
  background: linear-gradient(110deg, #F39A45 0%, #D9794D 38%, #8E3C91 100%) !important;
  background-color: #D9794D !important;
  border: 1px solid rgba(255,255,255,.28) !important;
  border-left: 3px solid #FFC36F !important;
  border-radius: 12px !important;
  box-shadow: 0 6px 16px rgba(47,17,65,.18) !important;
}
.sb-footer-card {
  background: rgba(255,255,255,.10) !important;
  border: 1px solid rgba(255,255,255,.20) !important;
  border-radius: 13px !important;
}
.sb-f-icon { background: rgba(242,138,53,.20) !important; border-color: rgba(255,195,111,.38) !important; }
.sb-f-title { color: #FFFFFF !important; }
.sb-f-sub { color: #FFD49A !important; }

/* Hero/header: light peach cream with a quiet plum tint */
.st-key-hero {
  background:
    radial-gradient(ellipse at 92% 0%, rgba(255,213,166,.72), transparent 35%),
    radial-gradient(ellipse at 0% 100%, rgba(226,208,239,.52), transparent 42%),
    linear-gradient(112deg, #F7EFF9 0%, #FFF5ED 62%, #FCE8DE 100%) !important;
  border: 1px solid #EADCEB !important;
  border-radius: 22px !important;
  box-shadow: 0 10px 26px rgba(81,38,111,.08) !important;
  margin-bottom: 12px !important;
}
.st-key-hero .page-title { color: #29213D !important; }
.st-key-hero .page-sub, .st-key-hero .last-run { color: #74677F !important; }
.st-key-hero .page-kicker {
  color: #67358A !important;
  background: rgba(255,255,255,.60) !important;
  border: 1px solid #E8D8EC !important;
}
.st-key-calc .stButton > button,
.st-key-calc .stButton > button:hover {
  background: linear-gradient(100deg, #FFC16E 0%, #F28A35 100%) !important;
  color: #38200C !important;
  border: 1px solid rgba(255,255,255,.56) !important;
  border-radius: 12px !important;
  box-shadow: 0 7px 18px rgba(217,108,32,.18) !important;
}
.st-key-calc .stButton > button * { color: #38200C !important; -webkit-text-fill-color: #38200C !important; }

/* White, soft-edged panels and tidy spacing */
.q-card, .stat-box, .w-card-cell, .scale-wrap, .cons-banner,
.live-weights-box, .formula-box, .pair-cap, .status-strip,
[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: #E9E2ED !important;
}
.q-card, .stat-box, .w-card-cell, .live-weights-box, .formula-box {
  background: rgba(255,255,255,.92) !important;
  box-shadow: 0 5px 18px rgba(55,35,74,.055) !important;
  border-radius: 15px !important;
}
.sec-title, .stat-val, .pw-name, .weight-row-name, .cons-h { color: #29213D !important; }
.sec-saved, .stat-lbl, .stat-sub, .page-sub, .scale-note { color: #786D83 !important; }
.ttl-wrap::before { background: linear-gradient(#70408D, #F28A35) !important; }

/* AHP mode buttons, scale, and pairwise tiles */
.st-key-wmode { background: #F7F2FA !important; border-color: #E8DDEE !important; }
.st-key-wmode button[kind="primary"],
.st-key-wmode [data-testid="stBaseButton-primary"] {
  background: linear-gradient(100deg, #713B91 0%, #8B4CB0 72%, #E98A45 100%) !important;
  box-shadow: 0 4px 12px rgba(103,53,138,.16) !important;
  border-radius: 10px !important;
}
.scale-wrap { background: #FFFFFF !important; border-color: #EAE2EE !important; }
.scale-bar { background: linear-gradient(90deg, #D8C7E8 0%, #8650AD 58%, #F28A35 100%) !important; }
.pair-cap b, .weight-row-name { color: #67358A !important; }
.pt-names .x { color: #756D82 !important; }
.pt-badge .x { font-size: 11px; font-weight: 800; color: #FFFFFF !important; background: #67358A; border-radius: 999px; padding: 2px 9px; white-space: nowrap; }
.pt-badge .x.eq { background: #A79FB2; }
.pt-names .w { color: #67358A; }
.st-key-ptiles [data-baseweb="select"] > div,
[data-baseweb="select"] > div {
  border-color: #E4DCE9 !important;
  border-radius: 10px !important;
  background: #FFFFFF !important;
}

/* Weight display: purple family for bars, orange emphasis only for priority */
.pw-total { color: #167A57 !important; background: #EAF6EF !important; }
.pw-tag { color: #9A531D !important; background: #FFF2E3 !important; border-color: #F4C18E !important; }
.pw-row.top .pw-pct { color: #D96C20 !important; }
.w-card-cell .w-track, .pw-bar { background: #EEEAF2 !important; }
.cons-banner.ok { background: #EFF8F2 !important; border-color: #D7EDE0 !important; }
.cons-banner.warn { background: #FFF4E9 !important; border-color: #F3D8BD !important; }

/* Normalize primary buttons across the app to the restrained accent */
.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
  background: linear-gradient(100deg, #754093 0%, #8B4CB0 72%, #E98A45 100%) !important;
  color: #FFFFFF !important;
  border: 1px solid rgba(255,255,255,.24) !important;
  border-radius: 10px !important;
  box-shadow: 0 4px 12px rgba(103,53,138,.14) !important;
}
.stButton > button[kind="secondary"],
[data-testid="stBaseButton-secondary"] {
  border-color: #E5DDEB !important;
  border-radius: 10px !important;
  color: #4D3C62 !important;
}
        /* Page headers on every page: white title and text on a dark fade (data, weights, results, methodology) */
        .st-key-hero { position: relative !important; }
        .st-key-hero::before {
          content: ""; position: absolute; inset: 0; z-index: 0; pointer-events: none;
          background: linear-gradient(90deg, rgba(64,36,120,.92) 0%, rgba(64,36,120,.78) 42%, rgba(64,36,120,0) 72%);
        }
        .st-key-hero .page-head { position: relative !important; z-index: 1 !important; }
        .st-key-hero .page-title, .st-key-hero .page-sub { color: #FFFFFF !important; }
        .st-key-hero .page-kicker { color: #FFFFFF !important; border-color: rgba(255,255,255,.7) !important; background: rgba(255,255,255,.14) !important; }
        @media (min-width: 1100px) and (max-width: 1599px) {
          .stApp { zoom: 0.85; }
        }
</style>

""",
    unsafe_allow_html=True,
)


# =====================================================================
# SESSION STATE INITIALIZATION
# =====================================================================
st.session_state.setdefault("active_page", "dashboard")
st.session_state.setdefault("sidebar_open", True)
st.session_state.setdefault("org_name", "Horizon E-commerce")
st.session_state.setdefault("companies_df", DEFAULT_COMPANIES_DF.copy())
st.session_state.setdefault("pct_weights", list(DEFAULT_PCT_WEIGHTS))
st.session_state.setdefault("weight_mode", "Pairwise (AHP)")
st.session_state.setdefault("last_calc_label", now_label())
st.session_state.setdefault("saved_status", "Changes saved")
st.session_state.setdefault("edit_table_mode", False)

for idx_c, default_w in enumerate(DEFAULT_PCT_WEIGHTS):
    st.session_state.setdefault(f"w_slider_{idx_c}", int(default_w))

for i, j in PAIRS:
    v_def = float(DEFAULT_CRITERIA_MATRIX[i][j])
    lbl_def = str(int(v_def)) if v_def.is_integer() else f"{v_def:g}"
    st.session_state.setdefault(f"pair_{i}_{j}", lbl_def)


def reset_weights_only():
    st.session_state["pct_weights"] = list(DEFAULT_PCT_WEIGHTS)
    for idx_c, val in enumerate(DEFAULT_PCT_WEIGHTS):
        st.session_state[f"w_slider_{idx_c}"] = int(val)
    for i, j in PAIRS:
        v_def = float(DEFAULT_CRITERIA_MATRIX[i][j])
        lbl_def = str(int(v_def)) if v_def.is_integer() else f"{v_def:g}"
        st.session_state[f"pair_{i}_{j}"] = lbl_def
    st.session_state["last_calc_label"] = now_label()
    st.session_state["saved_status"] = "Weights reset to defaults"


def render_company_table(df, leader=None):
    best_vals = {}
    for c, ctype in zip(CRITERIA, CRITERIA_TYPES):
        col = pd.to_numeric(df[c], errors="coerce")
        best_vals[c] = col.max() if ctype == "Benefit" else col.min()

    heads = ""
    for i_h, (c, u, ctype) in enumerate(zip(CRITERIA, CRITERIA_UNITS, CRITERIA_TYPES)):
        unit_txt, _, _hint = u.partition(" · ")
        acc_h = CRITERIA_ACCENTS[i_h]
        ic_h = icon(CRITERIA_ICONS[i_h], color=acc_h, size=13)
        pill = (
            "<span class='pill ben'>↑ Higher is better</span>"
            if ctype == "Benefit"
            else "<span class='pill cost'>↓ Lower is better</span>"
        )
        heads += (
            f"<th class='num' style='box-shadow:inset 0 3px 0 {acc_h};'>"
            f"<div class='th-name'><span class='th-ic' style='background:{acc_h}1F;border:1px solid {acc_h}55;'>{ic_h}</span>"
            f"{esc(c)} <span class='th-unit-inline'>({esc(unit_txt)})</span></div>"
            f"<div class='th-meta'>{pill}</div></th>"
        )
    def _decimals(col):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        for d in (0, 1, 2):
            if all(abs(v - round(v, d)) < 1e-9 for v in vals):
                return d
        return 2
    col_dec = {c: _decimals(c) for c in CRITERIA}

    rows = ""
    for _, r in df.iterrows():
        name = str(r["Company"])
        is_leader = leader is not None and name == leader
        badge = (f" <span class='lead-badge'>{icon('winner_cup', color='#4A2A00', size=12)} #1</span>" if is_leader else "")
        row_cls = " class='lead-row'" if is_leader else ""
        cells = ""
        for c in CRITERIA:
            v = float(r[c])
            txt = f"{v:,.{col_dec[c]}f}"
            if abs(v - float(best_vals[c])) < 1e-9:
                cells += f"<td class='num best'><span class='best-chip'>{txt} ✓</span></td>"
            else:
                cells += f"<td class='num'>{txt}</td>"
        rows += f"<tr{row_cls}><td><b>{esc(name)}</b>{badge}</td>{cells}</tr>"
    return (
        "<div class='co-wrap'>"
        "<table class='q-table co-table' style='margin-top:0;'><thead><tr>"
        f"<th>Company / alternative</th>{heads}</tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        "<div class='co-legend'><span><span class='best-chip sm'>✓</span> Best value in the column (lowest for cost, highest for benefit)</span>"
        "<span>Gold edge = current leader</span></div></div>"
    )


def reset_all_data():
    st.session_state["companies_df"] = DEFAULT_COMPANIES_DF.copy()
    st.session_state["edit_table_mode"] = False
    reset_weights_only()
    st.session_state["saved_status"] = "Reset to defaults"


def pair_label_to_num(lbl: str) -> float:
    if "/" in lbl:
        _, den = lbl.split("/", 1)
        return 1.0 / float(den)
    return float(lbl)


def title_icon(name: str, color: str) -> str:
    return (
        f"<span class='t-ic' style='background:{color}1A;border:1px solid {color}40;'>"
        f"{icon(name, color=color, size=13)}</span>"
    )


def fmt_pair_value(v: float) -> str:
    if v >= 1.0:
        return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.2f}"
    inv = 1.0 / v
    return f"1/{int(round(inv))}" if abs(inv - round(inv)) < 1e-6 else f"{v:.2f}"


def pair_caption(i_a: int, j_b: int, v: float) -> str:
    if abs(v - 1.0) < 1e-9:
        return "<span class='pair-cap'>Equal importance</span>"
    lead_idx, ratio = (i_a, v) if v > 1.0 else (j_b, 1.0 / v)
    if ratio < 2.5:
        strength = "slight"
    elif ratio < 3.5:
        strength = "moderate"
    elif ratio < 5.5:
        strength = "strong"
    elif ratio < 7.5:
        strength = "v. strong"
    else:
        strength = "extreme"
    other_idx = j_b if lead_idx == i_a else i_a
    full = f"{CRITERIA[lead_idx]} is {strength}ly more important than {CRITERIA[other_idx]}".replace("v. strongly", "very strongly")
    return (
        f"<span class='pair-cap' title='{esc(full)}'>"
        f"<b>{esc(CRITERIA_SHORT[lead_idx])}</b> leads · {strength}</span>"
    )


def build_active_criteria_matrix() -> tuple[np.ndarray, list[int]]:
    if st.session_state["weight_mode"] == "Sliders (100%)":
        raw = [float(st.session_state.get(f"w_slider_{k}", DEFAULT_PCT_WEIGHTS[k])) for k in range(5)]
        total = max(sum(raw), 1e-9)
        norm_pcts = [int(round(x / total * 100)) for x in raw]
        diff = 100 - sum(norm_pcts)
        if diff != 0:
            top_i = int(np.argmax(raw))
            norm_pcts[top_i] = max(1, norm_pcts[top_i] + diff)
        return pct_weights_to_matrix(norm_pcts), norm_pcts
    else:
        mat = np.ones((5, 5), dtype=float)
        for i, j in PAIRS:
            v = pair_label_to_num(st.session_state.get(f"pair_{i}_{j}", "1"))
            mat[i, j] = v
            mat[j, i] = 1.0 / v
        w_vec, _, _, _, _ = run_ahp(mat, "Criteria")
        pcts = [int(round(x * 100)) for x in w_vec]
        diff = 100 - sum(pcts)
        if diff != 0:
            top_i = int(np.argmax(w_vec))
            pcts[top_i] = max(1, pcts[top_i] + diff)
        return mat, pcts


# =====================================================================
# COMPUTE DSS RESULTS
# =====================================================================
active_df = st.session_state["companies_df"].copy()
for col_c in CRITERIA:
    active_df[col_c] = pd.to_numeric(active_df[col_c], errors="coerce")

_valid_mask = active_df[CRITERIA].notna().all(axis=1) & (active_df[CRITERIA] >= 0).all(axis=1)
excluded_companies = active_df.loc[~_valid_mask, "Company"].astype(str).tolist()
active_df = active_df[_valid_mask].reset_index(drop=True)
if len(active_df) < 2:
    st.error("At least 2 companies with complete, non-negative values are needed. Fix the data in 'Company data'.")
    active_df = DEFAULT_COMPANIES_DF.copy()
    excluded_companies = []
    st.session_state["data_fallback_used"] = True
else:
    st.session_state["data_fallback_used"] = False

for col_c in CRITERIA:
    active_df[col_c] = active_df[col_c].clip(lower=0.0001)

crit_matrix, display_pcts = build_active_criteria_matrix()
crit_w, crit_ci, crit_cr, crit_ok, crit_steps = run_ahp(crit_matrix, "Criteria Matrix")
try:
    with st.spinner("Calculating the ranking…"):
        res = run_pipeline(active_df, crit_matrix, CRITERIA_TYPES)
except InconsistentJudgmentsError as _cr_err:
    st.error("The comparisons are inconsistent, so the weights and ranking are not shown yet.")
    st.warning(str(_cr_err))
    st.button("Reset data and weights to defaults", on_click=reset_all_data)
    st.stop()

ahp_df = res["ahp_results"].rename(columns={"Score": "AHP_Score", "Rank": "AHP_Rank"})
top_df = res["topsis_results"].rename(columns={"Score": "TOPSIS_Score", "Rank": "TOPSIS_Rank"})

ranked_df = (
    active_df[["Company"]]
    .merge(ahp_df[["Company", "AHP_Score", "AHP_Rank"]], on="Company", how="left")
    .merge(top_df[["Company", "TOPSIS_Score", "TOPSIS_Rank"]], on="Company", how="left")
)
ranked_df = ranked_df.sort_values(["TOPSIS_Rank", "AHP_Rank", "Company"]).reset_index(drop=True)
ranked_df["Display_Rank"] = np.arange(1, len(ranked_df) + 1)

winner_company = str(ranked_df.iloc[0]["Company"])
winner_topsis = float(ranked_df.iloc[0]["TOPSIS_Score"])
winner_ahp = float(ranked_df.iloc[0]["AHP_Score"])
winner_badge_pts = int(round(min(100.0, max(0.0, winner_topsis * 100))))

ahp_top1 = str(ahp_df.sort_values("AHP_Rank").iloc[0]["Company"])
topsis_top1 = str(top_df.sort_values("TOPSIS_Rank").iloc[0]["Company"])
methods_agreed = ahp_top1 == topsis_top1

ahp_rank_of_winner = int(ranked_df.iloc[0]["AHP_Rank"])
topsis_rank_of_winner = int(ranked_df.iloc[0]["TOPSIS_Rank"])


# =====================================================================
# NEXUS VISUAL REFRESH
# =====================================================================
st.markdown(r"""
<style>
:root{
  --bg:#F5F5FA; --ink:#211B35; --muted:#777187;
  --line:#E9E5EF; --orange:#F47721; --violet:#6432A0;
}
.stApp{
  background:
    radial-gradient(circle at 92% 0%,rgba(255,190,139,.18),transparent 30%),
    linear-gradient(135deg,#F7F6FA 0%,#F1F1F7 100%) !important;
}
.block-container{max-width:1580px !important;padding:1.0rem 1.45rem 1.2rem !important;}
[data-testid="stSidebar"]{
  background:linear-gradient(155deg,#D65F72 0%,#B73578 36%,#54248E 72%,#342079 100%) !important;
  border:0 !important;border-radius:25px !important;
  margin:10px 0 10px 10px !important;
  width:329px !important;min-width:329px !important;max-width:329px !important;
  box-shadow:0 14px 34px rgba(80,35,110,.20) !important;
}
[data-testid="stSidebar"]>div:first-child{background:transparent !important;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{
  padding:1.25rem 1rem 1rem !important;
}
.sb-top{border-bottom:1px solid rgba(255,255,255,.19) !important;padding-bottom:17px !important;}
.sb-brand-name{font-size:19px !important;letter-spacing:-.03em;}
.sb-brand-sub{color:rgba(255,255,255,.76) !important;font-size:10px !important;letter-spacing:.10em;text-transform:uppercase;}
.sb-brand-dot{
  background:radial-gradient(circle at 30% 28%,#FFE4A3,#FF8A24 70%) !important;
  border:1px solid rgba(255,255,255,.9) !important;
  box-shadow:0 0 9px rgba(255,159,65,.75) !important;
}
.sb-sec-label{color:rgba(255,255,255,.67) !important;letter-spacing:.12em;}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-idle)+[data-testid="stElementContainer"] button{
  color:rgba(255,255,255,.88) !important;
}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active)+[data-testid="stElementContainer"] button{
  background:rgba(255,255,255,.17) !important;
  border:1px solid rgba(255,255,255,.30) !important;
  border-left:4px solid #FFB44A !important;
  box-shadow:0 7px 18px rgba(34,12,73,.17) !important;
}
.sb-footer-card{
  background:rgba(255,255,255,.12) !important;
  border:1px solid rgba(255,255,255,.23) !important;
  margin-top:auto !important;
}
.sb-f-title{color:#fff !important}.sb-f-sub{color:#FFE2B9 !important;}
.st-key-hero{
  background:
    radial-gradient(circle at 94% 4%,rgba(255,190,113,.40),transparent 24%),
    radial-gradient(circle at 4% 100%,rgba(202,173,238,.36),transparent 38%),
    linear-gradient(110deg,#F4EDFA 0%,#FFF4EC 100%) !important;
  border:1px solid #F0E5EC !important;border-radius:23px !important;
  box-shadow:0 10px 28px rgba(70,45,90,.07) !important;
  padding:20px 27px !important;margin-bottom:13px !important;
}
.st-key-hero .page-kicker{
  color:#76517E !important;background:rgba(255,255,255,.58) !important;
  border:1px solid rgba(139,94,151,.15) !important;
  letter-spacing:.09em !important;text-transform:uppercase !important;
}
.st-key-hero .page-title{color:#211B35 !important;font-size:30px !important;}
.st-key-hero .page-sub{color:#766D7D !important;}
.st-key-calc .stButton>button{
  background:linear-gradient(110deg,#F8B34A,#F47721) !important;
  color:#38200F !important;border:0 !important;border-radius:999px !important;
  box-shadow:0 7px 18px rgba(244,119,33,.22) !important;
}
.status-strip{
  background:transparent !important;border:0 !important;box-shadow:none !important;
  border-radius:0 !important;gap:10px !important;margin:4px 0 14px !important;
  overflow:visible !important;
}
.status-cell,.status-cell:nth-child(n),.status-cell.lead,.status-cell.warn,.status-cell.quiet{
  background:#fff !important;border:1px solid #ECE8F0 !important;
  border-radius:15px !important;box-shadow:0 5px 15px rgba(40,30,60,.045) !important;
  padding:11px 13px !important;
}
.status-cell:nth-child(n){border-bottom:3px solid #E8DDF3 !important;}
.status-cell:nth-child(1){border-bottom-color:#F5A33D !important;}
.status-cell:nth-child(2){border-bottom-color:#7D55A7 !important;}
.status-cell:nth-child(3){border-bottom-color:#2BAE83 !important;}
.status-cell:nth-child(4){border-bottom-color:#4D9BC9 !important;}
.status-cell .stat-val{font-size:21px !important;color:#29223A !important;}
.status-cell .stat-lbl{color:#81798C !important;text-transform:uppercase;letter-spacing:.07em;font-size:9.5px !important;font-weight:800 !important;}
.status-cell .stat-sub{font-size:10px !important;color:#898294 !important;}
.winner-showcase{
  background:
    radial-gradient(circle at 95% 10%,rgba(255,255,255,.20),transparent 30%),
    linear-gradient(112deg,#F8B13D 0%,#F47B28 57%,#E95D43 100%) !important;
  border:0 !important;border-radius:19px !important;
  box-shadow:0 10px 25px rgba(234,112,42,.22) !important;
  color:white !important;padding:15px 18px 14px !important;
}
.winner-showcase .ws-kicker,.winner-showcase .ws-winner-pill,
.winner-showcase .ws-score-row,.winner-showcase .rm-lbl,
.winner-showcase .rm-val{color:#fff !important;}
.winner-showcase .ws-kicker{opacity:.9;}
.winner-showcase .ws-rank-pill{
  background:rgba(255,255,255,.22) !important;color:#fff !important;
  border:1px solid rgba(255,255,255,.34) !important;
}
.winner-showcase .ws-emblem-wrap{filter:drop-shadow(0 4px 7px rgba(111,49,19,.18));}
.winner-showcase .ws-meta{border-top:1px solid rgba(255,255,255,.28) !important;padding-top:8px !important;}
.winner-showcase .ws-score-row{background:rgba(255,255,255,.18) !important;border:1px solid rgba(255,255,255,.22) !important;border-radius:999px !important;padding:5px 10px !important;}
.q-card,.rank-card,[data-testid="stVerticalBlockBorderWrapper"]{
  border-color:#EAE6EF !important;border-radius:16px !important;
  box-shadow:0 5px 18px rgba(40,30,60,.045) !important;
}
.cmp-title{color:#29223A !important;}
.cmp-sub{color:#82798D !important;}
.st-key-wcard .q-card{box-shadow:0 5px 18px rgba(40,30,60,.045) !important;}
.stButton>button,.stDownloadButton>button{
  border-radius:10px !important;transition:all .16s ease !important;
}
[data-testid="stDataFrame"],[data-testid="stDataEditor"]{
  border:1px solid #EAE6EF !important;border-radius:13px !important;overflow:hidden !important;
}
h1,h2,h3{color:#29223A !important;}
@media(max-width:900px){
  .block-container{padding:.7rem .8rem !important;}
  .st-key-hero{padding:16px !important;}
  .st-key-hero .page-title{font-size:24px !important;}
}
</style>
""", unsafe_allow_html=True)

st.markdown(r"""
<style>
/* ===== Mockup match: dark-purple sidebar with orange wave ===== */
[data-testid="stSidebar"]{
  background:
    radial-gradient(ellipse 120% 35% at 0% 0%,rgba(236,72,153,.20) 0%,rgba(236,72,153,0) 70%),
    linear-gradient(180deg,#7A3A9C 0%,#5E2A87 45%,#441E6E 100%) !important;
  border:0 !important;border-radius:0 !important;margin:0 !important;box-shadow:none !important;
  width:329px !important;min-width:329px !important;max-width:329px !important;
}
[data-testid="stSidebar"]>div:first-child{background:transparent !important;}
.sb-top{border-bottom:1px solid rgba(255,255,255,.14) !important;padding-bottom:22px !important;margin-bottom:20px !important;}
.sb-brand-name{font-size:22px !important;color:#fff !important;font-weight:800 !important;}
.sb-brand-sub{text-transform:none !important;letter-spacing:0 !important;font-size:12px !important;color:#fff !important;opacity:.92;}
.sb-sec-label{color:rgba(255,255,255,.6) !important;letter-spacing:.14em !important;font-size:11px !important;font-weight:700 !important;text-transform:uppercase;margin-bottom:10px !important;}
[data-testid="stSidebar"] .st-key-sbnav button{
  color:rgba(255,255,255,.92) !important;background:transparent !important;border:1px solid transparent !important;
  border-radius:12px !important;min-height:46px !important;box-shadow:none !important;
}
[data-testid="stSidebar"] .st-key-sbnav button p{font-size:14.5px !important;font-weight:500 !important;color:inherit !important;}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active)+[data-testid="stElementContainer"] button{
  background:linear-gradient(90deg,#F97316 0%,#FB8B3A 100%) !important;
  border:1px solid #FDBA74 !important;border-left:1px solid #FDBA74 !important;
  box-shadow:0 8px 20px rgba(249,115,22,.35) !important;color:#fff !important;
}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sb-nav-active)+[data-testid="stElementContainer"] button p{font-weight:700 !important;}
.sb-footer-card{background:rgba(255,255,255,.09) !important;border:1px solid rgba(255,255,255,.16) !important;border-radius:14px !important;}
</style>
""", unsafe_allow_html=True)

# =====================================================================
# SIDEBAR (NEXUS DARK NAVY)
# =====================================================================
with st.sidebar:
    st.markdown(
        f"<span class='sb-is-open' style='display:none;'></span>"
        f"<div class='sb-top'>{icon('brand_logo', size=36)}"
        "<div><div class='sb-brand-name'>NEXUS<span class='sb-brand-dot' aria-hidden='true'></span></div>"
        "<div class='sb-brand-sub'>Shipping Decision Support</div></div></div>"
        "<div class='sb-sec-label'>Workspace</div>",
        unsafe_allow_html=True,
    )

    NAV_MATERIAL = {
        "dashboard": ":material/space_dashboard:",
        "data": ":material/database:",
        "weights": ":material/tune:",
        "results": ":material/emoji_events:",
        "methodology": ":material/menu_book:",
    }
    st.markdown(
        "<style>"
        ".st-key-sbnav{flex:0 0 auto !important;}"
        ".st-key-sbnav[data-testid='stVerticalBlock'], .st-key-sbnav [data-testid='stVerticalBlock']{gap:4px !important;}"
        ".st-key-sbnav [data-testid='stElementContainer']:has(.sb-nav-idle),"
        ".st-key-sbnav [data-testid='stElementContainer']:has(.sb-nav-active){display:none !important;}"
        ".st-key-sbnav button{justify-content:flex-start !important;text-align:left !important;min-height:42px !important;margin-bottom:0 !important;}"
        ".st-key-sbnav button > div, .st-key-sbnav button [data-testid='stMarkdownContainer']{justify-content:flex-start !important;text-align:left !important;width:100%;}"
        ".st-key-sbnav button [data-testid='stIconMaterial']{font-size:18px !important;margin-right:4px;}"
        "</style>",
        unsafe_allow_html=True,
    )
    with st.container(key="sbnav"):
        for key_p, label_p, icon_p in NAV_ITEMS:
            is_cur = st.session_state["active_page"] == key_p
            marker_cls = "sb-nav-active" if is_cur else "sb-nav-idle"
            st.markdown(f"<span class='{marker_cls}' style='display:none;'></span>", unsafe_allow_html=True)
            if st.button(label_p, icon=NAV_MATERIAL.get(key_p), key=f"nav_btn_{key_p}", use_container_width=True):
                st.session_state["active_page"] = key_p
                st.rerun()

    st.markdown(
        f"<div class='sb-footer-card'>"
        f"<div class='sb-f-icon'>{icon('winner_cup', color='#FBBF24', size=17)}</div>"
        f"<div><div class='sb-f-title'>DSS Project 2026</div>"
        f"<div class='sb-f-sub'>Leader: {esc(winner_company)} ({winner_topsis:.2f})</div></div></div>",
        unsafe_allow_html=True,
    )
    if not HAS_SRC_ALGORITHMS:
        st.caption("Engine: built-in fallback (src.algorithms not found)")


# =====================================================================
# MAIN PAGE HEADER (SUPPORTS ANY HERO_BG IMAGE EXTENSION)
# =====================================================================
current_page = st.session_state["active_page"]
PAGE_HEADINGS = {
    "dashboard": ("Decision overview", "MULTI-CRITERIA DECISION SYSTEM • AHP + TOPSIS"),
    "data": ("Shipping company data", "Workspace · Alternatives & performance data"),
    "weights": ("Criteria & weighting", "Analysis · AHP pairwise comparisons"),
    "results": ("Results & final ranking", "Decision output · AHP + TOPSIS"),
    "methodology": ("How the decision is made", "Guide · Decision methodology"),
}
page_title, page_kicker = PAGE_HEADINGS.get(current_page, PAGE_HEADINGS["dashboard"])

# Embedded hero artwork cropped from the supplied NEXUS reference image.
# This keeps the design self-contained: no separate hero_bg.png is required.
hero_bg_uri = load_hero_bg_data_uri("hero_bg") or "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/2wBDAQMDAwQDBAgEBAgQCwkLEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBD/wAARCAGDBDIDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD9Hz0pjU89KY1e2mAxutNanN1prVSQEdRv96pKjf71aICOmtTqa1Wtx2GN1qGpm61DWqKCiiitIgFI1G72o2lj3pNmoijPSnIpWpIo+9Q3ri2OxWyWpL3jNvmIb1wdoDcrVNutOLbjk01utbIQtI1G72ozu/GtEwHJ92nUi9KWgAprdadTW60AJRRRQAjdaSlbrSUANamtUhG6om61aYCEHP3aa3y9acz4pp+etLjTI26U3PvT5FZF3lDt9BTPJnc8Qv8AlTuDI3+bpTdjVL5cu8RYwzdjV5NIk8sPPPFHu7ZzQ5xhuIz0BxT8e1S3P2KF9kGWb1pqOBICwyKObm1QDdrZC/3ulIOWKL1WtiWTSJrPaq4m/wB6qujiGZ5IZsAv0JOKyVbRtoozXPzhF6tWhbeF5rkiW8fyw341Be2DWtwEV45NzfKQelb8WqWVraxpcXOWVecVFerNRTpkmNJ4eksLhJvMd4F+8RWnB9kjUNvc/wC/Vj7XPd23mW8OA3ct0qaO23KGfYf+A1xuo5fGAkd0mODxViGZ27cURQpnayRge9UNV1OGxjISVN+3gA1Cj7R2QGoXQDc7Yqnc6rp8BxNcgfrXOR3Os6vFujbauami8J6lOu+a4VP1rR0IQ+NgX31ma4fy9Ps/N3evAqkdI1bUmb7bMIUHRUrRsdD+wusr3bSFf4fWtFflqeeNPSmBmWXhzT7Zf3kPmSf3iasXGl2s8ZheFdrVc/ipKn2kuYDIPhvTV6x0n/CN6czRyeUv7r7ta700Lx1o9tNAZ8ek6fbxGCKzwG5zmr8XlogjRMbaZt96egGann5gEI2nbRUjJk7t1J5Y9aLAMZXIwJtlRm0d/vXkn4VP5Y9aPLHrTAzjpp/5/p/zqre6bqV1iLzwI19B81bLptH3qztR1iKyidFcb9ta03OUvdGjGl8HLI5llvJE3e9ULzRNMswcanIZV6L1zVe713ULrIebCfwgVSZ2J3MSa9mlQr6SlI0iIV2sVH3abTqRutegA09KbTj0ptRIsKYU9KfSM/tWiQDFbaDmopJEyfmFSFRwD0Y1sp4UtrmATW90JRjk9KmdeFL4gOXlGVJNVMr9R612f/CFSuU2zAx96XU9Lh0CP5dPRrNfvEjLUlj6bfLEDinkRB8x/LmmPw23j8K6ifVPClvB59pbb5W/5ZlcVh391DeOJI7NLf2WuqjiHU+wKxVA9qkQcbqai1JXQ2PlIT0ph7c4p56Uxq0Q+pYttHur75rdkO71OKZ/ZNwjMu9C8XUbqhV5YzmKUoaYzOSW3nLdfesuSfNuMkW186YIeq1pT6ZBHZuZ3uBKoyFj5BrI3vEdyNz605L+8jkLi5f5hjH8NVUhOXwgRQWT3C5bYY+5JqOeCGEgQuX9fSkRAg2oSBRt4962jzR+IBm00bTSt8tN384qxWF2mjaaUHdRQFhNppG+XrTnZVcqisR2O3rUblv7hoHym/4Phs7y5eK8jMkfpXR6h4D027BewuZYO+Ca4G0vr+zy1qdhrQTxTr8Yy8o+X/arzcRQxDrc9KQmUtV0fUtNuCn2SSRFP3wOtZjvLGVE0JQt2NdvY+PLlP8Aj9tY7gbcbTxVCw/snWddkm1fYkXVB/tVtTxdakmq0Aucyk23sKtR3B4+Suk8TaJ4YtIt+n3S+d12pzXK282eGQgr2rpo4mOJjdaDLyzH+5Q0zf3aiV+ae1WAxp3xhVxUTMWPzVI6N61Gw5+9QA2nLQy5oWgsWkXpS0L8tUgCiiinzCSCiiigYUUm72o3e1AC01utLu9qbQAq9adTV606gCeOSFoxHcR+Yg6CmSWqu4khGdtR7sUvnOnMRwfWlYBu8binIK+q0HpUnnxXShLk+W6/dcUrQSInm/fj/hYf19KXMBVYNn7tKFNKxKnpxSqVNUKxE6Nu+7SbT/dqRm5pudv4VfMFxu00DpS0VBI+mtRu9qM7vxq+YBR0pV++KKB97dRIBcNmnJ92kpw6VHKWOXrTqavWnUGbCiiigR9OHpTGpT0qNq/KkjkButNalpD0qkwI6jf71TUjda2iBWprVK/SoGprcuIjdahqRutJW6Q7DKKHFCJ83NP4Q+EEQMKlCU5U4qRUIFZSYNjCREhfstZEkjTPver9/LgeUKzK3oqwgpG60tFagNop1FACp92nUyiqAfTW60lFABRRRQAjdaSnUmVzQAlMfHNK/wAw+Wm9B0q4gRvmmRuEmUSdG+8a07bS5bwjgp71d/4RVnx+/ArN4inF6sBlsNHhbKfvZG7k1dL38jAHyLdPZcmsK+06XS5P749RTV125Rdsib9v3awlSU/eg7gXtS0eZmjkiJmJ3Z7YqXS/Dk8gke4bYF+6DzWaPEmoOcQxHPoFqR9e1eJN8ylFbuam9a3KmBFJpbQiQSXOx1+6NvWooNMurptsbYVf4/WoZr2a6k3s4ctS3F5qFlB5iMYxXRBVnuwGatZPp+B9py/9zbU1u1k0COborL0MYHzGq9hNeXE5ubq1Mx/hpXtJba7bUnsCinkA9qt3tytgT39oIIBcx+YZG+7mp9GOjW0ayXsEjyd/SpIdVa6QN9gJC+1Ry63ZISptMn0C1nKM5x5GBtpqWlyYEUcgRfuqKfcavYRpz5iemRWHa6/YxuHWzxz6VX1TU4tSn3pDtC1lHCNzs0WOv9UkuJH8mY7Kx3iaXLSOX+tWfu1G23tXpU6cYaIgvaPI4XyRP5YWurtpEWEKZw/vurhcsPutimmWT++//fVY1cL7WW4HoHnQN0cf99UijP3a883y/wB9/wDvqug8O6lK9z9lnJxj5TmuWpgpU4uSYHS+W1NqVWRxuDZFFcHMBFSgDFSVE680fEAzavrTgPajaaNpqwFooAOKXaaoBKKMNTC+3+E0ANuZEhjLsua4zXns7pHCMUnU/KK7GdlMBfb931ri9YuoLlmxAFkXgn1ruwUXKWhpBGGvTpj2qSkHApa96I+UKRutLSN1oY0NPSm049KbSiUFIw3ClqMsWrUCOXldrdKfa3k9lG9vbzOsbtyM0VDJ3ocIyXvEHfaZfWdtpAnS483au5iTXCar4kudWvzOXKW6NgRnvVcl0BWJygbqA3WqzrWGHwcKUnKWpZqzX2h3kS/adMaKZV/1i9KxWwpK/wC1T9rYp2013UYez+EfwkK1IOlDfL1pv3q1SD4iM9KY1THpTWU1oMix7UbV9aUg5o2mrAjdVqNgN1T4ao36FquIEPyjrThFNKP3MRb6LXV+GvCcWqW4ur0FBnvWlqXiXw14OU2dlYBrvb25FeZWx0nP2dGPMxnDw6Nq10f3FjLJ7YqzqHhqbTbH7Xc3USvnBjQ5qW78eane5W2VLfd1KjGaxp7q5uvmubh5D710xWKnJc+iAQNFHn599H2mNf8AlhmojtFN+9xzXdYRY/tOQR+WMADpxUYupm+8QR9KhKcZWlRVAOSB9alrlRZPuLg4quqPK21HJLdq0dJgtrycWbv5SP1lPSvStH8H6HZxIVUXL/8APT71cOJzCGE33MpHlVvpGpXUnl20Luf4vlrUbwX4hV4E+yf69sbvSvXlgijACQoAvAwKk2mvJq5xVqO6RNznfC/gyPRLN/t/l3E7/Pllzhak1fwnpeqrzCkT/wB6NcVuNuqP5v4a836zW9p7S+pXMcXH8NoDGI11Eq6+1UdR8BX1kjyw3n2jZ2xXoibmb5cZrD8R+LbDQ43VIzczsORGN+K66eYYly3Hc8wuInhbZIjIfQ1XLDGa0r2HU9WiOvGxdInLbcD+lZqQ3Eq70tJSPXFfSUa0asLthcRs570etOMMyfLJC8f+/TWKAgbxlv8AarfmiDYtFStZXqKHazlw3fFV3fY2xlwfQ0/aR+yNMmhtbq6fZaxvI/oK0m8I+IzbpcmwOH/gHL1l2l/eafN59nJsetrS/H2s6OxeZvtgdvlX0rlxDxCV6NirlGTQdbgiM02nzIi/eJFU9jsPlU11X9peJvEokudOu4/KfrA55rnbi5vNKu3gmSASdTGRSw9arP3ZtcwXKb8feU0VZuNaivI/Ka0ijPqBVTeuOtdceb7Qx1FIHFL96qAVetO3Ypq9abJVpAP+Wo3c5pivtO008OMVNgI2XNS211Pan92/yf3T0o4ajYtKUQLRNvdq3ljy5f0qB4Joj+8/Omp8jBl+8tSpckjyZ8lW7+lLYCs3J+WkqxNZSQp56fvIm7j7wqvTICiipE+7QBHRUtFBVhg6U5etLRTuFgpw6U2ikFiQdaN3tUdO3e1AWHbvaim7vaigfKfTx6VG1SHpUbV+Vo88SkPSlpD0q0gG0m33paK0Ahk+Vc1VZqtTfcqo1VH4jRCM3NN3c+1NZvmpRy9b9Bit8zKKnCbe1LHDuIapiuWNYObEyMJxUh+RNxp0ScfLVfUnaK1fBwaUfekIy7ybzZi68D0qvTdzY+Y06u2MeUApyrmlSJpD8tSrDsqgItje9JsarG33o2+9TcCqUbP8VFTsu3pSbG/2apMCNVzRt96k2N/s0Y/vU0BHt96a3y1MkLzOIoxkt2qW60q9STZFD8uKl1Ix0YFBnpm7nNXho9+3OwirH9gNnDzYqlWp9wMpX3Vp6RBau2+eRfpUD6TdKxCR5A71DLa3NsNzgofapnyVPdTA37jVbK2/dQ49KsQbriMSuSD6CuWtLNbyTbI5HPet5NNuYAkiXOQq9K4akIw2YF5raCVdk4ytVH0TT2yyxYqxHKWFSIayTlH4QMq1s0thJOsIBXpkVyWs67dX8rwyYEYbHFeg3CK8bq7bE24JridV0a1SV/sj7tx3Zrtwkoyl75Ra0S1sWtfNiO8jrmk1mSG+SOGFiwDc4qjZ6fdpIkab0RvlIFdauipa237tB9zOTWtaUYT3JMBfEMNnCkNtD9z5Sa0tGs7nXJftd7Mxg/hTPFc1NDiaReD81dNourW8NssG7YV+WliIJU+aG5Zo35e1KW2nwogbjO3oKr/2Tp8P75Il3N8xz3qabULbqZ13H1qNdQtyPvg1yQjNLQDMOnNf3O6G22RxNz8vWk12yCxpNbQBQo5wK6O1uFmh2oi4X0pl1FvBRlBHoaKdecJ+8QcAZTjkVGvWuhu/DkUkjypNs3dq565hltpmifqv3TXs0K8a2w0h1N28+1ICcU4dK3LsJs9quaNDJJqkCR/Vj6VSMvBrS0Oa5hkM1ta+bIy8e1YV58sGkTynZF8D7tLWZpVxdTGVLz/WK3THStXb714UlykjaRkyd26loqUA3yx60eWPWnUjHaKq4CbdvFG3d3pN3GaTzAozTd7aAEocJuTk1lS6k4d7dpkSTsCaluNYeG2edHRE3Yw1NtrzT9XtTlIi23qOtXCM7XkgOX1nX9SdPsqOBtPJFYvmSOcuxJq9qMSfa5UXovFVGTFfQ4SEYR0NoDKKU9aSuooKTb70tFNEsQqMUzb71IelNoYIbt96Z5Y9alplWiiNlxUbrzUrfw03HtT5gK5Tio3T/Zqzt4pjqvFaXHYqlefSmN8tWCq57VE1vc/65bf92vUVopxiMgbn+Gk+7VlNP1CT51h4+lMlheA4uE2GrVWIENNakdtv3qYz4rUBzDjdTaTcaTf7VaQDqn0qz+2apbwHlGfJqtlq1PD96mnXwneIPtrHESlCm+QDrfE+rR+GtHdEyGYYj+WvH5rm4u5jc3Ll5HPJr13VbjQfFFr9iv7hYXb7m7s1eZ6z4efSbwwRXKzIv3SprhyqpGk2pr3gKMT805bjPyt+dR7Hjzmq0jtsZh0r3b+0YHU+HNM/ta78jojLgttzj3qzr/hm60QrIdr27HYsm3q1a/w1e2fTWkAxKzfMa6XxDp39taNLa7vnQ70/3q8CvjalHE2WxPMeVNp94CiyQmPf0zxmtSx0E2U4vNZ0+eaH+ERrXW+DzZapE+lalDmawP3mrqhY28MpnhfPG3B5FZ4nNJRfsmhc5z+i2fhryf8ARrWN93Oxl+YV0Fvi3Ty7aJI4vQCs6+0eDH2q2/dvnPyd6vWkgktkbuOCP9qvIrP2vvXBlhpNtCvu7VCWLU9CcVizImZaYy01XJ606i4PQgvIXuI/JQ+Xu+XevDVWsdLsbBS1vGDI/wDrXZcs9aG1fWogBmqTFci8pIvlSJAn93bxTkihA+W1h/74p7KKKfNI0gyreaLpupDZd2sePZaoP4E8OSps+yKNrZzjmtwdaC+0fLTjWqrRSBv3iFLG2itlg8oOE4GVrm/F/haPUrFJdMs4luEb5yq4rqQdw3Uo9P71XTrTpT50y0zwu4he2ujZTRuJV4xtpr2d2H2G2ly3olexX/h3Tb28S/mhRXj77etaDWtmuALWP7vXFeu84ejSHc8JeLUNNmjzDfxh2XPlBhla723+H+j6zbx37XV6S4yfN3A13LWdq+N8Cnae61KVU87QPYVz4jMpVdYKzJlPlPMNV+GlzD/yCHMuPvB2qs/w61xLYSRKjydWSvWDt6bajfKg7WPzVnHNa8ESpnhdxZ3dhIYLu3cOvXikQ8bcP/3zXtM9hZzD99bRsW7larDw5pBfP2NPyr0qecqKvNFpnkYVz8wR/wDvmlZCw+YV7Avh/TWUhbRfyrmfEng0Swm60kBzn7ta085p1Zcpo2cA6Lj5VqPbz7V0P/CH+IX+5p5IqW98Ba5AC0MaSjGeK7fr1HrMjnOa37cUpk4+7W9p/hK4uV2ahN9juM8Rletaf/Csbtx/x9x49c1EsfQtrMaZm2vhO9vtMXULN4zhdxTdzWI7KhK7slflNdS/gzxRpYdNM1AOG7AmuQ1CDVtMlMeq6fJEc8uBlT/tVGFrqU9Z3RVyaC6a2bfGvP8A47Vg2sN0DNbOA/8AHF6VmwzRv/Fn+7VlMwuJkOHXvXdKzfuk8wNFj5TSgbRtqyTHdrvAxL3FVmV1cow+ZaZYUUUUAFFFFABRRRQAUUUUAFFFFAH1EelMannpTGr8rR54xutNPSnbfegqMUwI6Kdt96GHH3qpDRUnf+Gq7VJKrBzuqNq2iUROPmqW1RjIG2/KtCRmV8L09avpGqLtFU5AMVeakCGk2c7s1ItYSAVBg/NWRrDjeiqf71azfKpaudu2Z5nZq1w6964cxCBuPy1L5D+lRDpUmJP79dwDlRkzTh0poz3aplTcN26obAZRT/LHrR5Y9aVwGUU7Z/tUm33pgIeaFjZ22oMk0uFzt3c1p6dZ7T50o/3aznV5EBLp2nJZqGZcyN1PpV896i37TTt+6uCUnN3YcwMpqM8Cnzy+Wm9BlvSsx5tYlQxrCE3d80RA0OPek2rj7tVLaO8iObmbf7belW6q5NynqVqZrdWjgD3C/dI4rKM/iVPk+zIVXpmuhoqoVOTdFcxyMlzr95qAtHJt4x98r0FXfses2R87T73eW+/HKvNdCIo92/YM+tLtB7LV+3UugHNXH/CRXSbbjAC9BH3o0q2uI7jN5anC+9dIyqv8NQOBmmqt9Eg5itdSSzuILKBIx/eZea14kBthDMcnbgmqMeFPNWPPjC7i4AWsZagc/rem21nIEgXc8v3aZpuhkBJrmL7p6VsvqOmMxml/eeV39KoT+LbBVxEOa6ISqzjyWKMXxc8CfubdCj+1Y9tJOQkSF2PtV+/vVv7kzGKq8dzJZlpIIhvr1KcPZ0/Mk17PWp9JEYnzhjtwa6b7R9oiWXoDzXE2Om3+tzLc3LHYjbua62KKRQihuFGMV52KjDdbgT4+81cTqZnm1CR5oinpXXXOq2Vk6QzS7Xb7w9KsXVpY3MX72Ef71Rh6rw9nYo4PYR96kq7qsNtBNst5Nw9apV7kJqpHmQSIjHvBVqv6Vq02mwmGOAmR/utVNTg12umWFq1jG7Rgs4U5xXPi6kIR99DTGaJb6k8cl1fPl5PuLWtt96F+VQtOrxJPmZDYz7tFDio2kVKSAk/Co5N3al81MdRn61R1DWrCzhOZAZewDdKuEJN2SAs4J4YgVXnlSMnfIg/GuPuPEN/NISj8fw81Smu7i4/1kzt+NehDL57srlOj1HUtMhh2zbJR6Cuen1xHzHpdsLUdz61SkiH3slqjZVUd69KhhIxV5FJE/mM/zM2T3NFV1lVOTUqTRt0BP/Aa67RiDdhdrGja3pUi/N0U07b71DkSQ7W9KToan2+9RuvzU0ykRnpTakKjFN2+9WUhtJtNP2+9N3c7asoaymm7TUhG6k2+9TYm5WZSoztqaHSru8KvjZH3PrVjTrdppw23ha3OiBP7tZVa7WkSjLXw7YAfP+8PrVtkXHQfLVmk2D+6K4vbyAegQqFqGbQ9P1Anzy+fUNVhE+7hakVefSp9pL7IHNX3ghsl7e4yB0zWJN4d1W3JVoS4XoRXd3mp21gMT5y1W7K8t7wBoLiIn0zzW8cZWpxA8subO7tuJoSn1qhLI6fMqsfavXtag0v7Kzai0OcbRivL76zuba/LJbSeRu+VtvBWvRweO9orzH8JALbUDCszQlE255/u1Vh1eaOTbCnmP0xXZ634c1PxFY2UmnSvFCiKHC8Zq7ofgbS9Mw+wyPj5i3PzVf1+lyXluK8ZHElNRlHn3FnIPoKtw6Vqt/s8uxlc+pFeoxW0e3Y8KY9NtWIyYhiNVQe3FcE815Y2jAhuJwGmeHNTB+y6loUFzbv94gYcVc1D4VaXdLv0+5lgdv4TXbrLIv8AGaep3HbXF/aFbm5ouwcx5ba+DPFPhS4+26eFvLdfvw7sMRXoGiONTthcfZpYG/jWTtWooU53D86Ze3cmnW4mNu8qMekQzWNbFzrL3txXR59qpn8BeJZr+fE9pf8A6NXQR+J4fLhmFnII7joa53x7LqPiq4t7aw0q4RA25pXXCiui07TprbTbe2uVQtEi101IQnSjOfxDtc1lmhclMgPt+YGms2GqttWWTzpBmT1FSk7hXN0LJM+9SJ021An3qlTrUGbJV60tIvWlqbkhRRSN0qgE3ZqN/vU5VxTX+9QUg3c5FIWyaSigZIn3adTU+7TqBX5QooooHzBRRRQQMZ2U4plSMmTu3Unlj1oLGL8vSnbval8setNZcHFAJjs+9JuFNooHcduH96pKhqajmE2NZEPVA3/AacAqjatFFTcXONw2KjezgmQiaESBuoK5qdaWrUpR2DmZzmo+BNC1LLJAbR/4XXu1cbeeBdTtLswRyB0b7jGvVHztO3738NcxeeKF0yd7XWbGRBu+Q7a7sHja8PhdxxPP7rw34g0lzNPZ5jPQx9TUSS/aV8sxGCT+83evT9M8S6LqDfZo50AbtLVXxRp+gpYveXsKIP4DH3avShmdRzUKkdTaJ5c8Zhkw/Wlq2streB0DcKfkNVvKeIbJVwa9yMub4ihtFFFABRRRQAUUUUAFFFFAH1EelMannpTGr8oueeJSHpS0h6VdwG0h6UpBxTWXimmNFab5qhaJ2I21N1FSRIK25ihIYtg5qxj2pB0pahsA2r60UUVHMSyC8k8m2eQfw1z7uzvuNbmpsv2Uqf4qxQnNddHYECoCal2cZoRO1T7ePet2yiFFHNSfdpGQ/wB2mMrVIElFRUUASN1oXpmhPu1JHAZ5BEKG+WIBbWZupRIOkfWtxVVVwtV4ofKUIgwFqYdK4qr5gF2r600/L7U6is0yBlKtOqreXiWyFVOZP4Rt61dwLTjdim7ePeqcFzdTdYyP61aXf/GMGosAbufalpV606hgIOlLRRRcBr1Gy8/dp80q26b3IArA1HXQ4KWrYb1ralTlP4QSNO4mtYlPnTbawLzVY7wmyimMaMf9bWbNNNNkyuzmq5H92vQpYVR1ZZ0e+y0+0CBhJEy/OfWufvbO2aP7dbT8P/CamgAezkSRznsKggs2uWSAMRuranD2T5mAmmNBJMPtknlxL1at77X4eUjyoiAvSmyeEJkiDI4bjoaoXOg3kK58n8KU5Ua8r8xZ1dq9vdQ74E2IvpVhFVV3MwxXH6Prj2Tm2uOBuwQa3tQu7W6sgYLwL/F15rz50ZRlYgp+J9HMmNQQbWHU+tZn9uX5h+yglNo2k1Pf69NPbC1c7tvy59aylY/jXoUKTcLVehUR23n/AHqNg/u03dmiuyNo7CaDYjDltg9a63w/fvPZBTFgRfID61yLruQrXReFLiaa1e2dQrQN0rix8OancEjog+4Zp9QrupzsQpIrySLD2G1DMf8AVoOa4zVfEdw0rpZ9FO2rniHxFuhNlbPj++RXJr0r0cHhW/emi0ixNreqspDuV+lZj+a8nmvI5PvVzqKjaPONv8NexCnGGyGQJuU/eqdOvNLtSm49q0LTJUhSV9rvsHeuh02LSLtRZwW8ku5fnfb0rm1+WrVjq0mmsWiX/erkrUqlT4AbOjHhjTIWKmJnPvUw0XT4/wDlii/WsJvGU7H/AFHPrVN9av5mJaY/NXPHD4mXxMjqWtdtrS2uQbZxluqDtWdSs7zNvfk+tG01204yhFRYCVG/3ql2mmlDn7taopER6U2pXVgPmqPd7VdxiUypN3tSLuqrgMp8UTyuEQc1IkMr/cTdV+zg8tNxHzms51bLQaLFtZx2sW1Ry33jUm0UufenMUVC7nAXrXnyctyiFzsG5mrmp/EF4+oeTbXXlxZ2425qXXtZ80mCxf5P4npdB8PAILq4+cPXRSpxjTc5gdPDs8lG8zeWFDuc0xE2LtUfLQT71yoBr4kUrJEj/L3WuL8RpNZ34ubB3iR16Lxiu1qvLb20kgSaEOG9a3pVfYu4n7pyOkeHtV8So102p8Rfwsa9C0nTIbHTI4L/AGTv7rUFhZW1gjrANiuc1cZxnbvBrDE1515W6E8xYjWGFQkK4C/MoqN0DMXXgtQOm6nqyEZ82MD3fFcvwisMCUbcUhv7BELG8j/76qs+t6REfmvB+C5pNTl0Jepap7HH8VZD+KdHRyA7OPXY1RjxPpbnC7wf9xqpUZy6FJG2rtSs5xw/y/71Yc3ifToYjK7ynb2VGqlbeOtGuPvB4v4V3LV/Vn2BQOgkO4GoGxUbajZcf6TEPq2KfDLFOdsMkb/RqtJxRrYNvNP28VKIJFbGz8uafsIGCpFZt3FIgVcU9OtSMo45opSMZCr1paRetLUfEUgPSondualprq22rSGQq7UvU0bW9KOhoASiiigCRPu06mp92nUEBRRRQAUUUUAFFFFABUb/AHqkooAhoqakPSgsiqRWzUZRs9KenH3qAaJNvGaAuRmsXUfGWi6TcizvZwHbjGOtX7jV7RdIl1G1kR9i5UBqPYVI2bW4lEsMxHSk34GWqpol2+rWKXzDHtViQPnayGqS5XysaQrvI64iOx/4TXPeIPDepaghupbqOXyl+Vc1r3FwlpC08zBVT7xNcB4h8fXMj/ZtJfCL96Qd668LQqznzUkaJHPX8MkNwU5jdW6Ut1qupXtqltdXTyRp0B7VXe9lu5DJM2Xb+Oo3bk19PSpbSmhxI4h5LZX1zWmjLqETIrbZ1FUNrGpoS8LB04NdM+5YxW3D7uP4aWtCWH+0Lbfbgeav319azdjA7e9RGYDqKApoqwCiiigAooooA+oj0pjU89KYy5r8nPPEpVXNJSp121YC7Pl3bahb+KrPbFRXCKiZpoaKCna1X/JVDjr8ufu1UtLZz80zZq67NxTmwZHt96NvvT9rGjb70rgiM7h/Dmk+fH3Km2bqkROPmqUUY2qQvuR88VUitt3zZArQ1J2Vggbis2VeeprspbATeWqHtTWbFQfNn7xxT8+9bxAVptvvTWfdSMq0lHKAUUUUASL0FaljbGNdx6msuHmtq0cvHk1jXfKgJtvvSUq0N1rk+IzuJRRRSfxDCmMkbn5kBNPox7U0A1mVelJ96lakpgKvWnU1etOpNAFH3aKa2VHyrk+lFgOP1u/mmuTDkgIf71ZbfjW5qumT+c8y233+lY+xxlZVwfevdoThypIaIzK33aTO4ijbz04pdq9hXUUPU4FaeiWdxd3SSon7tW3ZrM2fLtXrXbeHkj+wKEC716muLG1FCnoBffoP93FQN1O/kVZbGPmqMrnpXiQbuB574iEH2xvLTYwPWq9hDc3knkQcn71dRq/hxLq4WZT161ZsNFtrMZj+VvWvYWKgqegHIFWRyj9VODTm+WtDW4Ql6dgxuqiR7V2U5c8LlRG0UHpTWatCrjjyNtW9NvG0+4E6tkd16ZqmGOaHHSoqQ5o8shnYW/ifTbh1Rg0Z96XWdXtrWybypQXl+UYrimWh8yhA7k7Oma5Y5fC97kEDq+SXbO5t1J8392p2VaZt969GPuxJ5iMDbT6Xb70lVcr4hML6U3yx60+iq5iyF1xUbL7VaIDfeqM8GqAr7efanJTtq+tFARJUb5aXd7UxW4pdxqZEDt3tTu2aj3Gm7zuK1LKQSvuFQs2amdOPutVdvlNXB8xSHDpVm0VHnRWb8Kpk+9S6cV+2x/8AAqc/hCxr+SgHy0o4FDzQomZZQP7tUk1FJLlLZHB9T61ypNso0d23mq98kk9uUjfaWFP3cVBeXP2aPfnHFKPxk3ORuRJDK8Mi812PhW8iubP7O5GU9a5S/uUvJTIq/P61DHcTw5SGYxluM16M6P1ilyoqKPRHeFCUMyCsrVdf0bSnVLq9jBf0Nc/plrDeyeRPfyNKvWku7bwrFqbW2ovudI8gHkmuL6uoT5XqXCHMXtZ8WjSntpobNryzuNq+bE2djVsmaEGOe5kESEZy5xXP2mnzXKfZtLtjFa5yGnGPyrobHwfbfJNfXUtw3oW+Ss63s6cdyZrl+IrTeKbcSfZtOsp72X+ERrx+dItv40vSDbJb20Tdd4y1dbZ2McC+Tawxxjb2XBpWi2Z5OfWuBYhLSCM+aJzaeF7x+b/X7h93WOL5FHtVm28MaTbvuf7VMPSSbNbSqtG0f3al1GwbKK6Po2c/Yl/HpU62Fgg+W0h+XphKmx7UfvMYWMvUc7AqvaW7Hd5MY+iU02cOPlQD8KteTcv92Aini2ucf6iq9q49RIofZIyNrpGV/wBygaRpjqEksoHVf9irz21xwfs9N23CHb5FHtXLqPmkUbvQtHvvlmsE/Cqh8H6NjbH9pi/3JmFbKbs9D/3zT93tTVWUeoc0jCh8KS20hNnrt3GnZJG3qKSS28ZQyjy7q1uou4PyVtllzSB3J60e0cirmHJrd5bsEvtEkXb1eM5Wlh8T6LJOlo1yYpX/AOWcgw1bhVm681Vn0vTbmQST2UbyL3xzVqUHuhfEPLICNkiOPZqdvWsG88L7D52n6rPaSL0U8rVQXni3ST/pdrFfWy/8tY/v7f8Adq1SUvgY7HVds1H5vO3bWXaeJNPnIimd7eRv4ZBitqyt47m4jjZwEJ61lU/c6zI6kYO6msmTu3Vr65pdtp5j8h1O4c1lVNOpGrHniFuUZ5Y9aPLHrUm33pKsLiAbRtpaKKCQoo3ov3qN2aACiiiobAKKKKdwCgdaKB1qeewDZZYLfLTzJGP4SxxTVvtNP/MSt/8AvuuM+JupGGGK1VyC3pXn6zSrjEj/AJ17GFyuWJpqbdjZI9tutT0e1XzLjVYVHsarx61pF5EfsepQsW4HNeNvM7fK7MfrTVZkG6Jin0rqjkjX2i+UXxXBfx+IpmvJQ6Nu24OflqlbahqMYWwhvJUSVtoXfxUlwHlfe7Fz6uadptjLc63p4jQf6xa9+MI06Hv9CbHsXhln0Tw6v9oEh0G9hXKXnxF1WaZxZugjU4GVzXZ3Nh9utXtpGPzptJrzTVfCd9oLO+7fbs/ytXzWEhQq1W6u7ESan4p1PV7Z7O6cbG+9t4rCS3REMSjjtUsqshpNxr36VKFFcsENFcROjbNv41IyFR92ldytHm5HzVtzDiCx3YHy2rmp4obh1O+EoV6A96jEkm7bvf8AOpUklB3bz/31USLJ7IXUEwdYf94ZqbVNMeAC9QDy5j0Hao0uZMb2epdPug0htb2QmGXg57elZS5ovmCJm0xvv1c1K1NlOYym1OzetVD1rSD5tYgJRRRWgBRRRQB9R0bc0UV+TnnibfegKc0tFABVa7zcSxw9l+YmrDsiKWY/hUETh2LiriBIq4p+00tFS2Am33o/hpaQ9KQDacOlNp6/coj8QGPqn+tFUqu6r/rRVKvQpL3Sxw6UUqrxSN8tagFMf71L5g9KazZOaAEoooqwBXVR96tnT33wblrDZe1bmnlFgABrnxC0AtrQ3WlB3Ujda4jNCUUUUDCiiigAooooAKaHViQP4aSXd5bbfvVUsvMNxNzkKdtUBex7Uu00bvajd7VIBtP92s3VNJTUE+X5GXofWtLd7UtXGpKDuho4ybw7qUWWSEOPXdWc3yko/wDD1rtNduTBp0jIOWOM+lcvpVm1zfxqWyN24+9enRxEpQ55lDbWzmuvlhicj1rsdOjWzt0iXr3qSOBIBiGML2pdvPtXHXr+3Ae7bqZy1OpdvvXMiWMAOacU3dqXbj5qN3tT5ijlvEltLFc+e6fIw61i5yPlrv5oY7lDFOm9Grm9X0RLbM1svy+gr0sJibLkkO5hSjgVHUzLmo3X5q9GIxtFLt96NvvVlWGN1pKey803b71RIlFLt96NvvVJ2AjpGp+33prLTKSG0Uu33oZcU7lWEooB3U1nwdu2qER0Um72o3e1UAtFN3+1Nlcqu5UyfSgBzNUlmmZdrU2G2eQbvu06TNrKg67u9Tfm0AvXMS/ZiyLytZMvBO6tWzuvtIdNmNv+1WdqMfktuxxUU3ryllUkYqJpqR5dw6VC3zV0xRNyeFhNMiMxw1LqMP8AZ1zHNDmo7cTRSxSrGSGbrWlq8TzRpEsed3Q1NV++rFE+nXTzx75fl+lQavcwtCY94z6VTSG/tYtsZ5qnHp97PMWlzlqI0oc/MT1KeD/CtWfDyRXN+6Xgy5+7H61dbw7dHCIVy33P9quA17W5re/l03RJ3lv4j5aSR8fN/Eo9a7IJV7wpM66WHnW+E2PEeuXGga9Jb+GZ47nVp12Q245WNW+85+lb/hT4dCyKapr15Jq2rz/vJJpvuIzdlWq3w9+Fd/p8yeIteuv9Nn+d8jLP+Neqw2sUQyrEn3ry8djIUWqdF3fVl4idPDWpw1KtpZyMBF5eAvoPlrUi0+ZQP3uylSeRBsCjFK0jkYJrw6k5Tep5/tOb4h8cMdud/wBs+ZuoxSyQacwJV5Gb0NQ0K3NZchmSBbdOkNBncMdkcePcU2ms3NXyjuSfabjH8INN+03H/PZf++aavzUUtBEguZsf64flThdT5/1w/Kq7daE67afLECd7u4/57f8AjtM+2XPqDTXqJutKMYlRJWv7kfwofrTRqDN/x8W8R9MVE64Q1EzZq/ZxAsvdWZ+/Zj8KZ/obj9zcSR/7Jqv96mqtP2YFprZ35hkEvr82MVE9vcDrGQPWo8dMMR9KsRXVzGmFkBT0cZp+9HYZEFbPSnbTj7tPN5CzbpYdvuKXfA4yk1NSYjN1DSLDUBtuYQx9cVg6loWu6cTP4b1aSQL/AMu03zIfpXWPDkZRgaj2Nnay1oqkkUjmNM8dsrHT/EOny2c8TbUMhyknuK6WG/tp1Do4Abniob3SrO/hMd3bJKG9V5H0rm5vDt/pDl9KleSL/nmzZwvtWqjTq7aM00Ot3I3R1pPu1ymn6w91KbfcYpU+/HJxWzDqo3+XNn61UqLgHKaVNlcIjO7YC96WF0lTcjA1Be2/2q2ktt+3f3rG3vENFG8Q6jeWnk5aOJt7kN0rWC55xVexto7OLy05Pc+tW93G6nJ9EQMopGdc9aaX2KT1qLAPoqr/AGhEgzMhQfnTobyOYhDlC3Y1fKwLFOG1UMzlQi9SabTpbeG5t3trjJDelQ0B5B40vBf6vKYpPMjThawVXd8q16XrHgCCeeP+z18sM3zk1lXPw81AX5tYXUxhf9Z0zX0+Dx+Hp01GTNkzh9u3ijf7Vu3nhS/tEmWbiSLnHqtc86OjfMuK9anXhVj7hRI3IFXNBuf7P1q1vZMOkT9KpfMoHFBlZV6Vco+1g4S6ge72LJcwJcQsCknpWf4wsftugXEY6xDzFP8Au1xXgLxl9gl/s++lPkv8qknpXc+Kryzj8OXLTOfJuE2Blr4yrh6mFxKjIZ5FBNHKoF1HvD9WXgpUdzbI8wFlN5gbsRihiw4dRn2pIZfJlEu3O3tX1kf5hDI96ThJkqNonRipAqwZA8m/bip2hiuMzNAT/eIar5giUguDnilR03hd3LttWrFzHYyEPATH7baP7N82P93cZ3dtuPmo5ix7BouH4NN+XiprmJ540lKEvENjfLVeEjeELcZ71PPzAX0c6nB9imOXXkOazRuYnPVeK1UtTC29XweoNR39uksIu4Fwe+KiElCQrmftNJ92pNvvSMtb3GM3L6UUY9qKLgfUFFFFflB54UU4dKWrAgmiWZdpNQW9u8PG7ir1NbrU3AaGOaWiikAUh6U8dKWgCPb70tO2inKNvy0dQMbVU/eCqO1fWtTU1w61nOa76Xwl8wi9KR/u01qG6VrcCOin04dKLgRUVLQelMCEj2rQsTst3x99fumqDA9Kv2cbsvzCsq70JsakLb0BpW61HGNqhafXEUFFFFBAUUUY9qACil2+9JQAjDcKggj8uaT0f5qsUUAKFGKPloBUfLu596pzalZ27bJLhAfTrT5XIC5w1G5RUUM8UyCSNwUb7pFO3e1FrbjRFfWaX9u1s/8AFyD6NUGj6HHpoMlw/myt91/SrdKr07y5eUGydsMfu0zavrSA+9OA3VJQ3aKD8vtUFzdLbkIkXmSN0ArMvk1m4TcG+z46puqoRvoBs7iR8tN5A3HiuWhvNQtwUmmqlc6xqrl4jIdntXVHBTnqB2LXlpA2+acVQ1TUrdrGTYnBOFNYukWE1+4M+8rWtrmkXE/lC2bZFFHjaO9P2UaVRJsOU5n71MK/NUs0fkSmM02vXh8I0yGipqa1Vcu5E3WkqQqc02ruFhtFOoouFiKkapKa1WhpkdI3SnN1pD0pljajf71SVG6tVxJZHRuxSHpTa0QheGo3e1JSbvanygaQmSKJC/8AF0qjdytNNvVuF6D0qB6gdwBtrJQ5dSzes1hUb41+/wBadNbx3HEiZrDXVGhGyDJ/4DU0epXkwKKhBapdJ810BHf2yRXTpCMJ6Uy0sWuDvZdqVbtoGZt855qyu1elac3LHlAekKhAjchfu1Nt3gbhnbUStUmV21zu5ANs/uUxio+4oFMcsPm2/lWT4m1t9F0e8v4bY3EkEW4Rp13fw04JyaRrCPM0jB+Jnj1PDenxaLYwm71bUfltoYjlx25q78I/hhceGYz4h8UP52u3Q3tEeRArf1rN+EXgm5lvpPiB4vtzLrV7/qEk5FrF7V7AifN6n1oxWI9hB4ej13fc66tb6pD2VPd7jk+XjJqZHNNReamAOa8Vs8tqUvekIvJy1K1OIOKGVv7tIXKIOlIvJp33R81NjlVz8pqfhHYezYpjNk5pz1HtLfMtFwsPXpS0UoHtUzfKFhOfem/MPmqfZ70zZzQmIidjtNRIxb5SuwetWJUoCBkw1aDTIHeNV+Z8iovOtverTWUbfKaT+zofSnzBcqm4t87Uzmmr1zVz+zofSpfs8SDaqCjnC5n0nmoPl2mr5hH9wU0wp3QU0wuUlbNSY4+7UstqPvIce1RMkyKSBkL1NXGQxQxT5l4p4lCneYjLt/hHU1Se8aYGKEb3XsKdCm9cFiH9KOUC75ltL/qfMBX74bjFUdVuEs7cyMdw9utPlt1nws7P8nTaaZ9jtAfuOfqamJcTF1C3tb2zh1CGzlRs/OxX5ttNmsVfElrKJIWHXdzurf2MwwuPoaqXGltBm80rCSf8tYf4D9K6lWtZM0uZkE9/ZthOU9KemvO6lXj8t/8Abq/bXlpeI6bRHKv3oz96mXml212jfLgsMZFWpQb1RL94bBfvcrmGZHC9dtPa6uenmcf7tYyaddaNGWtn3x7sketaemXVpqSBw3lyd4j94VVSMUronlLHnk/M3zUeYxBWrC2aYpXtooonkfov3jXNz3dg5StbY+0IjKCG9avT2Ucik7AG7GiwgR085Ap3d6uHb/F1qZS1AzY5WQ+TNwV6e9WQeM0y8s1mxKv306VThvJQ3lzpjbSRBaaR/mpu9mTlqhN5bOdok5/3aXcBH61pyplpGX4mMKWQ1LaS1mdxA/jWuI8RaZbXNrHrmmqrRTfNIB/A3pXdXMazwSQyJkMrKwrgPDWoNpF9eaTqJEtsS3yH7or1sFzRXNDoVFnPFRtyKhKMw4rS1JLZLuRLNSIs7hmq+zcOa+jpT5o8xaRRVGVsq2DXW2Hi+R9Bl0e6QSbVYoWrmnQe9WEiNsEyPnqK9KlXfvrYGh2UQBXXnbmjzYf7lLcJvUSr/wACqsqfnVxQcpN5sPpVi3usRyWythJRVPYi09dtEolpD2JQ05b6deCQV+lRz7jhwtRLU2A0YtZmjUp9mBB60PYWdzi6S6EZ6+Waor0p6fv4TE/Dp/qx61MqNvhEy/M81xEEWVCV+X5adYO0Lm1uhmJqoWUzxzZSXZ/eqT7TMh2zqHG7rUuGhKRNqFutrcGJVwBVXhq13QX+m7w371OvvWP82cNU0nzFjtq+tFNorUD6dooor8sPPHDpS0g6UtABTW606mt1oASiiigBw6UtIOlLQAUu7n2pKUKMUAZ+qxMwEq9FrKfmtzUl/wBFNYu1TXZQloWRbfehqkIGaQgYrcCMDbTh0o2r604AYpoBtFP2r60ny0wGx27zybU+761sxqqcKKhsEAizirGz3rjrz5ibjwd1FNVcU6sSgooooIClWkpV60ALSN1paRutACUUUUAVJ7OadyWusR9k29PxqrcaRpyjPPmN93JrV7NWNBE+qzi4cEWqH7ueta02/iGh+jxyWySJNA8YVvl75rTR4n+4+fY1V1FZRbkW7lPl5qtpEE0KiaRyQ3Y1U1z++DNN12rTB2oZ9wpyjpWQhy0+RN6FN2N1NHSllljhQySHAXvRygOjSKH7kXPqar6r5k1sxT73tWfceIYopPKhXzS33R6VLFfzBfOvFARu1VGnKMuYuJzksjbyJA+aZNbSLCs7jCP0BrZ1HV7SX7lsny/dO2se5unupN54C/Lgfdr1oSnJK6sBf0zWHsl8rYMVqf29bTAAjG6uaX5RTXdmXFJ4aE5czKJdVaN7xnhIIZaqKvFLt5zS11Qjyx5RIRVzRt96WiqkDYmz2/SmMnvVh0xFlars38NCY0xhG2kofPegdKspDaa1OprU0yRjdaQ9KVutIelWjaI2mOf4cU+jbxVIlkBHtTOnbNSSd6Ra0ER7XP8ABRs21YVjj5qioTAjZN3tULpz938atbc1G6rjbVmiWhCkhzjYPyq8ifKG21RG3d94VbhfJ2g1EthNEwXApy9aSkZsDNY3AlWpE+aqn2hU60+O8RzhTzUagXfIT5N8gTnucZrg9M03xnN4wuY5VtpdL85uScsUpvxri1C98FSXGm3klu9lMsrmM4JU8VlfDHxlfX9uIWsn8212pNKX+Y+9ddHDVJUZVYHVQtCLbPYI2itx5MS4ReKspc89azIpvOUPn71So3NeS6fM9ThSb3NSO8RT85q5HMj8qaww3PNTJJs6MaxnQHI26G4G5sAe9U4LpGX96+NvrXO+K/E1qtt9ntLs+ardBWdOhOc+REHXOnGG/iqnavCszxeevy+pribf4g3ksUduLY5UYYmk1LTI75F1O21N1k3bpED4xXT9RnD3agz0IbXPHO2lYY7VT8P3thNp8cIuBuVV5LVpyRELkdPWuB+5JpiKe9s/dqRXVfvLSGLAJrhfiHqN7ZyRQ29w8cbpzs4rShS+sVORBzHbX+taTpUO+9ukDN0UGprG5tdTt0udPmSRO4zyK8R02CTUL+OzmmdzKf42zXp/hjwydBmkmF+5Dr/q+1dmNy6ng4W5/eFY6V0/2f0qJoyRwQPrT/MY1yHi2/1yfVbPTLCEpC3zNIO9efShOTshHViVqer5rM0hLmKEpdnLj5c1pLQwJKKQdKWobAbt96NvvTvvVUu7sxt5afMaabGiSR4kUl3wFqpv+0NsTOxfvGp/s8bD51zUu1VQIqgCruORXtrGOCczxtkt975almthJ+8XAkXocVLEixjaKf8AdFHMK5nHr0wabt96uywiQ5brVOZDE3tTTGmG3aetIxKnIbFNZ9gy1VlufOkKq3C1pcpyKesaPHfEXVs3kXafdZeM/Wq+n6u5kk03UP3dzF3PAk+n96tjcjHYf4veotQ0G21KNG6Sxfcat4zSWppEmih343pmq+peH4ZsXmn/ALi7T7rp3+tTaddyRILLUF8udeAez1oMzIx9aydR30CRl2935ey3vG2XDdU9atTLHIu2Vcr/AL1Q39pFe4ac4dfuyDqKo3N5eW1ylnDbean/AD0ppdWA+OK60/8A1Eu+Pd8qGte2mM0QlK7N1VINL8757+Q4b5vLHarqoEGB0WpnOJA+q9zZxXI/uH1qxQPvbajmIMq9sxDavNnlfao4vnjHy/eVa072AzWkkX96qkarjYgxtXFaxmUveK0kZVWYL90V5Jfgy61c3THmObbj1r1jWZ3sNPnuWZcqvArx+S53zSTN8pd99e/k8ObmZSRv6ta2D6bFqNuUV22grWA5Ctt7Vd0O1k1zUV08SEBl6Vfu/BevKHMNspQFua9KFanhn7OpI1MOGGaRi8dv5iRdW7fnTpobh5C/AVug3dKtXd4/kiwjh8uNPv471UVm/vGt4zctxfESQoVBjfmovJlWUI6YHrUydmBomvLmNwwfI/3aq5SK5ZdxXavy01huFSSvFMN6RbD396j/AIaa1BMkb5k2tUYTb/FS596KpjAdqFJicOKeq03b70XAS4Ta/mp0bmpxiWDLNk0wDemylh/dZVahgWdMunglWJlyH45pdStPJl3p0b9Kro2xw/8AdrTkC3MOWGd1Y25ZXAyKKl8l6KrmA+m6KKK/LzzwooooAKa3WnU1utACUUUUAOHSlpB0paACiiigCO+Vnt3VaxDwa6DO4baw7pQkxUVvRYEDdae/3aY3Wnv92uwsiam05qbQA7+GpbaETTordFqJelWbE7bgUpv3SbmqyKG+UcUm33pd27miuFiDbikbrS0jdaXMAlFFFABRRRQAUUUUAFFFFAFPVI57iAW9uv3ztY7ui1JbQi2hSFOi1Nt96NvvVRl0Ar3JuVA+zR7/AO9UkXmugWRcHb8wqTb70bcfNTvcBEhRak2e36UzzQOGrJ1DVG3lLduF71cacpMaRqyzRQjMkiiuU1CaSa5kbz8xdh60+a5lmPzuSarOD/8AXrtw9BR3KIyN1BeR/vuT+NLt96NvvXWo2AaelJtNP2+9KEz3rQdyKinlOfvU3b70DEopdvvRt96VwEopdvvRt96L8wB5hz92gw+Yu5E59qTbtNWLVgkoz0qb8oFBlwcUxutTzLukJHSo9nt+lapoCM9Kjap3UBef/QaT7NMeccetVcvlK5U5o2+9StCyfe/KkVOQP7zY+7V3iXaWwzZxmo93tWjeWb2Q8uYESbc421lMuTu3UQqRl8I3BxHHpShTSquaVVrTmEJtNRuhx8q1Pt96bKxSN2Tg4oTApfeJXutDRMU21HaecIczTeYWPXGKnV+Mba3TCJAtsO5qeOMIuVb/AHqKXftFMoc8yRpuZqoT6lxtWm3bF33N0qkU4+9VQpJgS2l+Rdj7QcI3etUaWJx5kYyrcj5qxoNPe9fy1P51csLa/hbYL0KF4xilUgofCwJfEUctz4S1Z1sftNxFBxAR8r15r8MtSsdOTY6OJXKtLE//ACzb0r1iXW4YbeeEzJ5j7RtxXNXOl6BPObmCyFvI3LkHrWmDqOFOcJrRmymvZHbW1zpV/bo9zGEVl+Uiob29U2EklkfMkTbjtWPoNndCUJD+8t+iZavQIfA919kKO8YkYZxXj16lLDS99nKnzfCcppuqPeK8cnDRdRVw3MUSF3baq9TSS+H7vS7xxN5aI/V99ZPip7OLTJ4o9btY3XbyXWqUqdSS10ZpGnOWyNa8uP8AiXSTwtncvy4riEtXdAXLb2LVo6V418D2lmmm6n4wsfMPyghwctXYaNo+khDcy3EVx8qvCUP96oeNo4KfLfUJ0pwXO1oefvYmEZdJB74prxGKMy7pEHrtavXZE0+eEB7WMP8ASq01taSxGJ7eN0bgjbW0c1cn70STyWO98mRXS7KlfrXbeF/GcgdLK8PnCXpjtVx/BuiSyFzb8N29Ks6b4Z0rS5TNBDl+2e1LE4vD4inaxm0dA0sTrxxurM1rQ7PWLcw3CAvj5D3q3SEsf4vu149NSoyvAjqeManbXOiauyHPmW7/ACn1rqNI+I6zXkVpcxGOJztLntWh8QE017US3SBJ/wDlnIK80tLb/SY2nB8tX3Ma+rpQp4/D89Rao0Pc1vI8YBz/AHsU/wAxO9VvD0llf2STQxjKqoJz1rV+yQn5tq18xU9ybRlIgR1JzuqcH3qFrVVbcjU5soPmrO47EwIxQSPWqzT7R0qLe/VmosMklhEzljmm7IIB+9oExWolcNMfObAqkiyb7QjfdqaFd3zGkT7Mx3IRUtJkSH0Ug6UtZSJCmsvPSnUUkwI2s7Nx80FRtp1j3jqyn3qJRVc40ZVzo6MT5DlA3pWZc/2zpDB7f/SYl+8G5aul2+9B4Oa1jW7lxfKcnPr1rqo+zXNrJbyqPkkP8LVJp+vW8qGCW4Ek8XGR3966Ka3t5vv20R3dcpXK6/4VlS7j1bw8EiuU/gPCNW9KVKbs9CufmNZnuHHCfeqa0gEf72Q5dqyNH177ZIbC/wBkGoRffQ8Z/wBoVuqy5x3WpqLkKLCHJ296VxsIFRxHnNSTMpG88Be9YL3iAVc0mGz92uD8Y+NVtr6zttKuf9VMpnweq1rX/wAQtFt4o3R95YbjjtXS8LWstNxJHSTOqL/vVzHifxCmgNEgj8x59xOO1adrrVrrNqlxZnPHT0rzfxhqUl1rTxurAIu3kVvl+FlOty1B25WP1zxTPq6iNfkT+IVzEqCrX3qYU3fw5/CvrMPRjQ0gXEseH32alGkEhin25SSta78e6wk8lnGcRr8hcrWLBDteNunzr0rvfiBokB8O2Wp2FqiuiL5xC9a4cZUoxxEFUV7lHnzSbyW/vUi1Aj8bqmVuK9WMbxuAu72od0+zSBm5bbtpjdKY3pTLH2abo5B+VV1XJap4X2Tx/wBxuGqa5hENw6Dkfeo+1YCvt496cO1O28UAbaJAFWprS4kAnhTfv64qrVhLqaOEIjYK/wAdRJSAjWGSA/voyN3SonHzGrBvLk43vn60kjebFvxuf2qugENX9PlLt5VZ6t+FSwSNDMjrWcvhA1vs9FQea/rRWHJMD6LopQ27pS1+bHnjaKa/XdSUAPprdaSnDpQA2in0UAIOlLTW60lAD6KZTh0oAWszU4RG6yL/AB9a1F6VXvo0kgOeq9Kqm+WQGI1Pf7tMb5WK1IelegWRMo4pp61Kymm7TU8wDV6VNZ/68bqh2mlGVIK9aciWjcXpS1Vs7nzRsfrVrPvXG1yiCkbrS0VmgG0U6iqAbRTqKAG0U6igBtFOooAbRTqKAG009OKeWC1BNcQwr87gU0nKWgGTqWoeS3kbjuaszdkmlvD9puXnPT+GolX0r1IQ5YmiY89aUgYoT7tLWsQbImUUoQY+7UlFVcRCR7U1crU7dKbs29KaYEeAeTS7V9KWitLgMZRRj2p9EW0OWNKQAbaTHyLk+lM+zXW4DyamDuDlHx71ILm4HV99ZuUogR3FlLDGJnXAbtVcZ/hBrahvRJbeRIVyvTNUpLtmToKzjOUviKM8oc0qx7jVhnMn8NJtC1rECJU8pt3emSfaG/1Iz61YdkkQu3BX7oqLfKP9U2N1O5fMVHS8xloqs6LDdx3ovZYBJFAd200jNMzfO9RukiXCOt3Om1fuK3ymssRF1afKjow0tbs3NY1Jr+5k3IhRUXyjj/vqucks5HdjWjt4zSVph4exhyois/e0Mk2N4o4lqMxX46bXrWaomrpUzLmMvzruH5prTeKguNSt/JkMn7jjvWxjd+NRTWdlcIYbq2Egf5cVrGrFO7DmOYg1azeJEhuo3O5uA1X0csOtUZvANsupbtM3ps+fYG+WtJtPu4AEeFhXXKpR05WNMj87Zy3SmG5QhvnAHucVHcWd7MdkcDn6CvPfjbHqul+Aby6DT27qVCkcferWhTVaqoJ7hOWh37y27cveQD6yCoG1Hwwi7rzxHYW+372Za+I/7W1F4gLjVbmRsfMfNaqmuXTGwiDTPlm7ua+p/wBVqjsvabnJ7fU+ufFHxx+FPhG7+xHW/tFwo5MPIrhLz9q34cW1y4Sz1Bzu++i/K1fLV/J+++9k4qkWBySoO3/Zr1cLwxgqcOWreT9TKeLnBn0j4g/aYhiuB/Z2imUt91i3y1DZ/tGarfWF5OmmxwSW+zYPvb91eC2sTPCJV/irQs7uWzQxbfv/AHs13TyLBQp2gjzsRmta3LE9ss/2k/HluiNamC3H8KkZxWr42/a68b6hp2maXpF89pLaR4vJVAy8vpXz0+pW9ifnuQPauffXPs087uN++Xcg9Vr5zNMqy+HLzQVyskniMRiG5s9S1v43fEfVlK3Piy8fdu4HFcfe+J/EN+rx3mtXkiv94GZua59PEKTnY0Pln+H3qZrkOtfnmfclKqlR0P1nJaPNTbqI2PDUr3HiPT0mmlf9+v33/wBqvrrSPH3iDw8UW1ui8P3TGVz8q/dr5A8IP/xU+nL/ANN1r6iWJySWHGeK/HeMMXWoV4zhNp2Pv8nwOGxFOUKlNNHruh/GezuZSmt2nkDbtEo716LoGraXr9t9p0jUo7yP6qCK+XvJ524q74Xur/w8l3f6ZePb3HmbkIPBWuXKuM8Vh0oYr3keNnPBWGxC58L7rPqWRNhHFPRM9q8g8P8Axd1KBom1iIXY7sOy132nfEzwrrL+VDdpbuv8BXFfa4PibA4qyUrPzPgMZwzmOEu3C68josKvFIYXY/K1CSrIAUcPu6Y71OtfRRqxnHmifNTjOMrSRxfjnw5f6qsbRW5kSL0b71cw+hX8MZeawdEX7xr18TAD1FNmaKRCjxAj3r0KOZVaUPZ9Ck9DjPh/50E09qylINq8H+9XaORltvSoEhgQkxRov0p1clWXtJ85Fg37TSOQ4pduaXYtZyC5BOmFyKg3dquPHvHNUJGKNzVxGPrM1iVAgRZtj+1WLy6+zW/mKpO70rn9730m9cketddKn9plJG1ZhGhxbz/vO2WrZtfNEYEjc1yywbB8mVPruq9Yalc2j4l5Ru/pRVoXV0DR0i06oYZFmjEi/wAVTVwTRFgooorMQqfeqQgN96oqKoCTYP7tNdBim0UrjuMZfWg4dcGn0UuZiiYWu+GbXWEDK32e4i5jnT7yN/UVS0rUrpZDpWsxLDeJ8qEdJF/vCuqrI8Q6DBrEAl2Yurf54JB1VvSuqnWT9ypsaXLas7DOMbeKq3yPNA0OSA3BxTdG1F76J7e5Ty7iAfvAf51ddKNacxnmeufD+ZWa70+Qu7N916xfEPhRdAt4ZpbyOSR/vx55FevyxszJuONrZryXxhDqUutSteI+zPyD+HbXt4PGVas1Gb0BMk8KeKG0AH915iP+ldteaVp3i3TP7TjQRzbflx3ry9YONuMV2PhLxLBptp/Z95J5cafcfGct/drpx2HtL21DcswLyxazmkgkTYU7VViTI+Wp/EOoS3mpSSwpvDfdx3rV0jwsbuFLi9vxbI/RS3J/Cu+Vf2FHnqbjSKun6HqOqtELOHKK65cdq9E8WQzJ4WlsogHMUWPrUmkjTfD2l/JOuPvEmud1T4h6fL5lukW8fMM+tfPuVbGVlOMdEM8zVmHytUiE4pCg892TOMtjNPVa+uh8IC/w0nHvS9ttShI4oCyrvk7L60mykRRwSTTIkK5fd0/vV0OreHLu10iHVTGA5XEwByR6VlJfzQ7DAvkkL1HWtLRr+9vhc2FzeSSI8bYDH+KuLFe05ozj0GYnzYzTavPp8iEhf4TTJLaRV5HNdMZcwFSmk/w050dfvIaaOT90/lWgDyo2iprb5ScVGI5XUlUJC9aVN8R3sp2/7tS5gPzDcQl1X51bFLc23lfMvSp7eB4iRj5Gpbi287BZvu1AFLzn/vUVP9jooA8+b/gq38D9hWHwjr7v6eURXrn7OH7Yfgb9pfU9R0zwfoepWraXEr3Es6HYm7tmvwxW6mB3meQBeSc/w1+wP/BL74Wnwf8AA+fxtfW4S78Wz+aG7mBfuV8Di8HDD0+dHnn2IdynDLjvSU+RTu60yvNAKcOlNpw6UALRRRQA1utJSt1pKACnDpTacOlADlqOYb1x/e4p9LtBHNC3Aw7iHy5TF1299tMxir+oQ7ZPMH8X3qp7V9a66c3LQExhG6k2+9SbV9aNq+ta2Hci8setLt96e1MWgokt/llDZq/LcLDcJCV+93rNVmDcVNqW7EUp67qymiDSoqC2m86IPU46Vg1ygFFFFIAoooZgn3qaVwCiopr22hx5r7N1EVzBMP3UgNPlYEtFUrnUEtW2Sc/SmDWrbjihU5vZAaFIzYXdUUN/Bc/cbHtVXWndbfYjEButChrZgRXmrxL+5gTe/wDEc9KyJZJJWy7k0mznNLtNehThGGqGhrLx0pm38Kk3cbaK2KGhRikb5afRj2p3Ajw396lC8daeVXApp60kwAqMU3b7089KbVAJtFIy8cfNSt1qRIvlyaVwIlB7jFLtXHanv82Kbt4ouBGy7QRSKxH8LVIVOaNvvV3ARW4pmCflqTYtLtX1oTKI1XFI/wA1S7V9aRk5p80SyEqMU3Z7fpU+z3o2e9HNECvs+ah0/fj/AHamZP7tYMt54mPi+LT49F3aM0W6S+/uN/dpOQQfKbm33o2+9SFelKIqlTD4iuyH+7UbR/7P6VcMTe1RsMda2TIkVvKb+Fals7SWQ72XipFRidq1t20MaQACsa1VR0JKNtaeQ/nRr8+3mrshtZIt88IJxj7tUdRubq2XNum87utKkzyRo82EON2K55Nz2K5rF+yS1hUL5KflXkX7WE0Q+Ftx5aAN5i9K9Qa6iQZa5iUepkFeN/tS3qS/C29azuLa4lRx+6WQFjXo5NSk8fSk+5NSeh8J/arjHzPVHxBqM62sK5/iqs+sSW7eTJYXCP6EVV1HUjPEifZiSvQGv3x1IRjynmt+9aI57hzLl2+8tSI6NayktVNLLVb0AlI4i33dxqU+G78Wkvm3wyy/w1y1MTCEbsU6FSpudVotvv0+PH/Aiag1i4S1j2SyojsvHzda5+z8N3jWAi/tyVBjoGpmv6RaXS2cU1xPI9tEoDBq+br8S0YScCsPwpjq8vay0RSu5POkcyXdZ0DypCZrt/4uprd0TQtKkv7Kzubd5Y5X2vvfBK16xo/gb4ew2U+pXmgI6wL8qPM20187js1+uy5aaPq8qyT6jLnmzxG1vLVph+8Py+i1r/bLYKPnf/vmt7xx/wAIt9rs28N6VHZxqrbwGzlqwxJwMhP++awocJzzX95WlY6MRxN/Zn7qnG5qeEryVfEunn7HKNsynJWvqqw1XT7nZDczNZztysU42MfpXyt4Zn2eILB3c485e9fUd5d2d5+7urdJB5a8kfMPxr43jDw7w+Is4SdzryTjzF0JPnirG61qiLv84OuP4OarQv5VjcfWuRMM2nTO+g6xJbD/AJ9pDvT8SafZ+JtYWSeyvtLPlxffmi5R6/Hs14Ix2W6w95H6TlHFuEzNqE9GdTHd7kX5afkOfn3/AINisjS9Str23EqSYfd8wfitBXKn1+lfJOjVw9VKas0fXTlRq02os+nvAKO/hCyeZ/MdejH71bu3iuQ8B6r5Pg+ze4njSMdSzqMVoan448MaPCJtV1/TraNm2h3uF/xr93yulOrhKcrdD+cc6Ufr1T1NtzgUkUiTJuU1Qs9VsNZtku9PvILiKQbleN8qVqSEeRIRzhvu13unKB5ZdA20UDkZoqbiY5elO/hqPPvTt3tTEKzVTurZplJXhv8Adq3940oKRgvJ0Wlzgc/eGRVEO3H9argBfarN5M08xboF+7VYg4r0KT5kUmRqd0oQDcPX0qfyh8oYfep0EIiX1NDt97FaNmxatZDDEkSv92tyuULv13Vswa5auQk3BX9a5K9J/EjNo0qKalxDMu6FhTq43GxFgooopcogoo4XrTJbi2DYjky3pVKAD6KRTuFLUv3QCiiigDnPE+iXks0OtaNMYrm3b98g6Tp/dNbGnSx6pYpewSKdq/OoPRvSrYbvXC6hFc+DPGCazZO76PrO1LqIfcif+97VtGTrR5HutjRe8dobbd/DWZrHh+11WB0uE+ZV+RgOa6FAnlhom3q/zhvWo3TndShWlCV0Ne6zwe+hlsrqS1kT50O2q7SYrrviRpX2a6gvYhjzvvVxx3CvtsFVjXoqZqkWLC4ggvIp7kZjRtzVu+JmsI2tdZs5Wf7QNqAn5VrmvlxQ00kqiJ3JVfuj0rWphvazU7jJ7vVL25BiluH2N23VRWML0qZvm60bV9a2UYx2QiPZ7fpRt96c/wAo+Wmc+9XcBG+Wnq/+zTKVetMseRu71PphKXSOjYNV8+9S2z+XMr/7VZ1Ic8bAPvLmdZH2v3qn9vuc/fFdFZaNHqMc0jcEPxXPXlm9pcPDKMbamnOE/cW4D0vrk9SP++akF5Jj7qflVRF9KsCPauat+7oBIl7Op+8Mem2rD36uu1oQPeqagZNL24qeQVy+2pCQ7dgFIBIwJjYEfWs5OXwelN8yVH4cj6UuS2wzS8u4/wCeY/76orP+0Tf89DRT5ZAfjR4L8Kaj4z8ZaJ4OsrbzbrV7+K1WMdwzfP8A+O1/Qt8P/Clh8P8AwRoXgjTYfKtNG0+C0Qf7Srya/KT/AIJffCNPG3x9PjXULYS6b4OtTMjOmQZ3+XketfroXfeVPrmvhM4kvaqjHoeeSk7hSUxKfXlAFNbrTqa3WgBKKKKACiiigAooooAKKKKAGyoskZRqynRkbBrXqneRc761pz5QKdNbrUrLTGXmupPmAYelNp5UYpu33pgLAyo25qvSql3bOW6hflqiq1ahfEbpUT+Idhmmtt3o1aI6VjxFomyvZq1oZVkTcKyqREOooorIBN3tWPfarI58tV+9WpcOsMRlc8LXPbdzsxrehDmAGA+93am4b+GnbfenKOPvV1cg0DKf4qjZhUjNmm7Pb9K0KJbNh9pjrY1QB7FmPVaxIRskD/3avz6h58Jh8nHvurmnTfOmgMxVoZeakA9qRl5rpAZRTtvvRt96AG0U7b70bfejmAaelRPUrfLTGHG6mgIqKk2e1OCL6UXAj2ml38YqUKi/exT12Y+5RcCuvzdKGXsasMB2GKay8/douBBt96NvvU2F9KNo/uii4EO33ppBxU+z2/Sjyv8AZ/Si4FcD2p4C/wAVS+W39z/x2nrFx93/AMdquYCDavrTtoqXyv8AZ/Sjyv8AZ/SjmAgaIN61PCh8k/3c4p4j56Z/4DUsUX+iSf8AXWsKs9vU1TKflL6GjZjpU2z2/SneV7Vq2iGyHZ70nkrIQKsKn8O3d77alitvmEu78NtZurygRw2flj7mTVray9qmRePuUMvHTmsZVOYko3tusluS38Jr5e/bE8a+J/C7aNa+Htans45Rl0hbDOv1r6mupEhUNJ09K+K/25LmRtS0PYcjy2/nX03CdFV8ypxkroyaPCJPH/jC4jMUnivVHRvvAzVX0q/vLq9C3N/cy7z0kmY1yz3J2/J1qXSr2WHUoGL/AHmr9wlhqVNc0IJHBU5r3Oi8VNC2qCQ43pD0rlZwpuAQR81WPEN5NcaiZATjGM1krOwnjRz941yVEcsJy9tc6AyMAuW/hpj6lshkRmOKZcbFYIHB+XuapXKP5ErBhjbXmYmUeRns0qrnodHYtGbQFmA3r8tYuquiXIQnDKlaHhUW13LYW2qP5ds0uHc9q5bxXcpY+JdQs1vYjHFM3lkHqtflc/exDR+i08TyYdGrpV3GmtWUhPyRy7ia6u/8UlbE2EcmQztnH92vN7K8j8p5zIDt7irsWoR7QeZN3pzXvZTh4tupM8XMMTKUbQH6ldKbwY6UqzbR14rPu5vNmEwt5T7bKT7TcSnCWcw+or6ylmGFw0OWpNI+MxuBxOInzQgzd0SbZrFmV6+cn/oVfTC3LyyHcv3Ykr5h8Mpfy6/p4a34a4Uf+PV9NT3D2s3lalp9xaOoUMxT5Prmvm86znAzqKCqK/qbYbKsZGN/Zsm3c1o6b/x+XK/7tZ9u1nOm+C8SQe1XbRJPOvNnX5a+MzuUZ01OO1z6LJYyp1LT0Zsw6ZZaiHF3Dv8AL+7jjFQXHh142Z9M1Ke3LdUkbKfhTNImmJlDP/drXQtgFuTX5LnlK2Lkrdj9XyipzYT7z47+K3xR+Jdh4vvfDz+Lb6yt7P5Viglwg+tedvruq63dxNqut392VmTb5sx2/e+taPxsklX4t6yzNx5lc1psqfaYt7Y/fJ/6FX9I8PQprLaSlFbH4Vm0pfX6vqfaPhXxDr/hyC2k0bW7u2/cphA/y/dr17wx+0jr1ja/YvENtDewf38fvB+NeDW95DHY2yq2f3KdP92qz3ku0/N2roxeWYbFazijzoYiXNY+ydI+OXhjW4UlsJTbsnyrDIv8X1rt9C8YLrEPmXMCY/56ArXxR4IuXNm+VJOVwc/dr0PQdS1RL63hi1CdI3dQUD/L1r8jzjH0Muxrwclsfo2B4aeOwSxXNbQ+sTx/EP8AvqnKC33fm+lcx/wiOt7BsvJSdq9X9qmubHUPDS701B5/P+9vX+7XTaDsk9T5OcOWTidEEOaqahKQBCqn5utcx/wlmoA/MkbfhVKfxFqTsXJ+9XXTwE5MXKdBMnO6otvvXMf27f8Amb3cY9K6CwuHubZLgkHd2rrlhpUFdjtyl1elRSDdTlfmh3iBAcgFvu1k0IqSccVHn3q3LEp/4DULR7vurR7uxYkM00Lb43INXf7XucDcapCGX0IqRYjja1NwhLciRdGqTe9O/tGb1NUdvvTqj2cEKxd+2TOPvmoI5D5yv3qLzMfw0qN3qHCPQZvQSh0AqcdKzdPkDvsPXHFadcFSHvGbCmtTqCN1ZiGduap6lbW9/YS2UihkcdD/AHqu7DimtAv8Yq4y5dTRPlON8CeLbmTUbzwnqSkT2ZxDn+Na7Vpc/IRiudv9CtLa/Pia2ixqKIyqR92mJ4gkTS5b29jbzlXt/FXTOEa1S9NHTClzw5znPiHqS3l2tkrf6n0rkGRVre0jTp/FmrTxxtmV1Zxn+Gsa5je2nltphiSB2QivpsE4Qh7FfEhfCQbefaosPU7N3qPPzYr04e6S/eGbTSgHFPoq+YpIYQcU1UxUjUz71AyN6j/iqVwv3d1NwufvU7hEFbFS26STSBYhl2qQ2CGEzfafu9sV0HhuwSO2+0Mn7xuma5q+IUI6GbZqaZCtpaorJln647Vl+JdN3qLiNOd3zEV0MPyjdt5ouYRcQGJ12hlrx4V3GpzCUzgZtPdF3KCabOoSCPPBrfe1e2Yo3I9ay7yxeYMy/hXqU6vMUZm7n2qRVytRMhQhSvK1KjcV2RAbswcioZE2n/eqxTXXNBZV2+9FT+V7UUBzGT/wTE+F0PgL9n5vEV3D/wATPxVctdzM64bZ0VR+VfW1xChOV61zfw+0C28G+D9H8K2kPlQ6XB5ap6ck/wBa6XeCN1fl1aUp1XN9TzyHbtNFD5JplSA+mt1pKKACiiigAooooAKKKKACiiigApkqB0xT6KaQGY4wdtRt1q5dxfxCqtbwYEZ6U2pT0pNprdO4EdSK2KNpo2moZY3b71Zs32MydmqDaantdgbc/Wokrk2LtFGVxmismhFLVVP2cfWset6/heaELEMmsfY/9w104doshpV3dqkw33VU1cs7PjzJBW8pxiETNXpUgR3YAHA71bvnjRY4YoeP4j/dqpRGfMBaFkCBmcL7USWFzCNx+dPUVXC/LT0urqEbYcv7Fqj3gIH4pF+YVrMtlcRAyYjkbrVKaHyWKhsoOhpxqcwFairAhk2l/KOKj3DO2tOcCOipaKdwIWptTN/DTKLgMop9FDAiIGakWgqc0BTmpAXdmkLHNLSFTmgA+9S7V9aXa3pTlVs0ANCMw+WnBGBqVEVvvVN5S+hqWwKvzU7DVK0e2jy1o5gI9vvRt96l2mgIzAtj7ozU84DAu0c1Iqj7JJ/10pu3cu6nIf8ARC2eGl4rKrLRGtON0V6ciZpyq1PQDO6tYu5mwRMCp4xuO2gISKsQw8hqxqMEOhi3Gp3tlMJ4+f1p8afnVjaMba52xGKbbzwV/uj/AIDXxH+3HYTpfaTdzukiYYAQnJC19x3TKiz7P+ebV+en7SeoXFx8RrmF3Jt7f/Ugn/vqvo+HsdUwOKWIh0O7LsEsbUcGfOXm3P8Az4XH/fNEc16LuJrfSZJXUMyq3Fde/wAo6VUlkihnjuzKIzErYJr7utxfiqq0sj2JZDQpavUxvEMN6tzAsQjg3w72Vz0asB7PUWkSV5ojtbsa7jxm8dxf2023/l03ZFcvnJx/eryZcQ4iUtWbU8kwtuaxT1GK5lvY1kuTGNnartvpoMePtLlG296dfwrNqMS4+7Gq1eihYbFVcfMv8656uZVqn2zWnllCGsEe/eHPhX8KrzQrbTrm8n/tuW3gk8otj774Y14p8VvBmgeFvHWoaFpULvbWsmwPLyxr3/Q9S0LVdZs7extIEu7WwWK8kjHzDYN9fNvjLxCNe8UalqO8HfcuFy3VVauGlHmk53FBP4WYOnQQu8lvsAQvtwK9W0qHSdL0e2SK0g8x15JRTXj+gyv+8TaMo7Mw9Oa9GtrkTWFqgzlV9K9bASU4OLexzYl9CHxxPE8Nu0KRpsP8AxXMpM+M5NXPFUyPJaRhsn5s1ThjbaGwcV8tnspOt7p6+AmvZqKNnwhLK3ifS8nP+kp/6FX2i6JcxeXdRJKGXo65r4y8Hxf8VNpnI/4+U/8AQq+14o9yDbn7qmvxXjf2yrwnA+5yPlkmpmDP4O8P6jKXWD7PL/ejOP0rKfwjrmmahNJZX32pP7snBauz2bTnFQi4MRyDytfNYPiPNMIuWVRtdmdtfIsFiJ+05dfI5q1t77TGd9U059kv3TFzV+21XQbuc2yX6QOn8MvDCtKfUWddsvI96y72302+TyprBP8AfC4avajxZ9bqp16euhwrJ6mEjJU5aHwF8d5nT4q6+Yjys3BFcPYT3lxe28azfemQdP4t1dP8aU+w/FPX7cSB0M1c74e/eatabf8An5T/ANCr+lcvxcp5dGdP+U/EsZS/4Upqfc+wLPwt4ztLK2ldYr1Gt0ZVHD/d71I0N3Chi1HSbmydl++6/KK9U0BgmjWGXAPkJ39qvX8cc2nzrIiSIw+YcV4OH4pxuEn7Osro+kqcOYHFU/aUXqcX4Pjt40KQzBwyI2Dx81dTe3lxpFnc6hbPslt4Wljb0ZVrmpdG065l34lt5URfKkjPSs3xLB41s/DmoR2DJrNtLbPuD8Sou3tXyOd0I5nmH1qm9brRn02V4qeBwH1WrHTXU8kuv23/AI/TxPbL4r8jdLs8wIvCqcV9JeE/2gfGz6Dp82p3gvxLCrvuX+JvvV+cj7lmC858/p/wOvszw+jjQtOyhG60Tt/s19ti8NCEIWWp+b4iDUuaJ9IeGPi7omusIr8fZJG+76Fq7y3ktbyPfDOjhvQ18n6c6pIC/Fd/Frbqw2TlG6KQ1eRjM2eX2Vrnt5Lk39qQnLmtY9vks2X5k5FOhku4hsSYoF7UaPcyyaPZee4Mnkrk1abDV7lOo8TSUmeRXp+ym4dizZarceVsmHmOvQ1bhWaeRbi6XAT/AFYrH8s7cD+9mtWKe4uLT9y/7xfvis6tPlMOUvhmY7TUlu8Mk8lsq/vE+c/7tMjSTCGU5OOawtG1Wwm8bX+nRTyvcRW6s6HoF3VySV46BynWBBj7opphQ/dXDVJvRfvU2a7hhQyOcBawvPoS0U7p7exO2Y4rOudasYEDIN5PpWRrepNeXBO/IrM3j+KvTo4T2kLz3Cx19hfRXqZXAPpVoDnFchZ3v2J96c119lIl1AkyHIb72O1YYij7ITRYhJjcOtai3XFZ21eKsRDnFefOHMQ0XFuM1LF84qsoZTioNT1L+zbCS5P8IrH2fM+VExNNri2Q7HuIwfrS3MtrFD508wVf71eSHWrnVLh9kpBkOFwa3/FVhrGjWlnHf6qLhHjXEfpXVPBKFSFJvc2UTY1bxbo9tbyJbOZpMdK861DW7+8mLs5WP+4KklC84XmqzQrnNe7hMFTwprSnKOhr+Ctch8O6hLc3VtuEsXy/NXO392b2/u79fl8+ZjV14fMjZG/hqrdWT2yhliOxlzmtqEKVKu6j3Y37xXQtjaaNozupwAxRtNelfmYIa1A6U7aaNpoGNbpTfu1JtNNI9qdxMgduaCN1PdeKuWely3Ufmo2RuxgVnUnyahctaVoUl9EfNlxB8rbP71dXbW0VvGkSHhflpljbfZbVIB/CKnQbiwX+FcmvDxFac526GfxD1+U0rvuGG6UxqryvsmjNZxJtyyI7+zLAvFWSydq6L5XXbXP36fZpyOzGuzDz1sWjG1SLa/mLx/eqmudua17xEmjIXrWbMNkADdRXpwY4kdG3NRg+9TKvyVrcqwz5aKj8tvQ0UXCx9LovPpUm/YCKMe1Navy44BN2aKKKACiiigAooooAKKKKACiiigAooooAKKKKOYBkqh12mqMyeW23bxWjUVxCso3f3a0TAz6KkKbRTdq+tapgNop21fWnbB/dq7BzEdFSbB/dppAzRYsdFM6fSrUcyP8AdqmEGKNxQ8VEokGhj3prW0LCqouDj5s5pqXLhupqfZuOoFpLSJP4ac+1EZu1KkyuoZWps6eapX+9Su+o0ZU/ztmoWTd7Vqtp0eP9aarXVssGzY+d1axmUU9rKOtA255NSMvNRkDFbJgTZTHytT4ygPzgEelVoxTifeq5QNFr+IJhYQB9aozyQy/dgx75qL+KlZeBUKCi9AGbF/vH86dsHqaXavrRWlwIyi+ppPLHrUjUgUYp8wDPLHrR5Y9al2r60bV9aAIvLHrR5Y9al2r60bV9aAIvLHrR5fvUu1fWk+b+GgAZcUIjE1JsZutSIjVm2AIgxUyoufvCkjj3cmn/AHaybYA6D2qF05qRmNYfi/UdRsNCludJ/wCPtZkTJ7I33jRFyb5Uhonl1exiu/sBmR7j/nmrZI+tUNb13UNNlsEsbYS/arlIXBbGFb+KuL8W/GL4OfDy/nl1/wAY6bbToi+cVfdKWx1rxHx9+338EYYY7XQv7Y1eSzuopzLHGAHVW+ZRXdTyzGYiP7umzX93FrnZ9iRRPIvz7PvMtZtpPqrXVzZX0UAs0bfAQvNfFN1/wVL+GyTSPafDPV5UXoCcVmRf8FR/AEt0Zo/hPqEYbrmYmlPJMetJU2FKrRs9T7x3KamjVm+6K+JbL/gqJ8Mcj7T8M9QjH95XzXQWf/BUT4GbB9q8HazD7quaf9lY+Kt7JmXtKL6n2IuEGXkijH/TR8VYjccNvjceqNmvjq4/4KN/sz61Mr39r4it07/uRtrY8L/tw/sxPqc1xZ+N9YsoXTiK5hGxP92ueplmP60mbqFCUL82p9cK0KQmaWUIq9Wrl7j4qeBbZ9j62MfxHHSvIdQ/bG+AmpeFb6XTPiZYvI0LFIpOHdq8EtfHvhbxTbRTReL9H8qdv3gM2H+92p0Mqq1L+0TRthqFGpK05H1X4m+OHgDSrZ3h1MXLzlYtnTCt3r4g+PmvaPqvj+a40u/S4tpdp808Y+X0rvrTwfpWttPLd3aCFX2wmOYHzF/vdafL8HPBlzGWnV5P4iflNdDoSwqufU4HC4TCfvIO7Pmx9StHG1Z4P++60vCUWg3/AIntP+EhsjfaXFHK1xHC/wA3+zXuOneFPgjd3KQ6drdvcyysyRR/Z/m3L+FdPovh/wCE+myTywvApiTbPhAPmX7wrhq5hyvkW56cp0akdmfMvxKv9D1fxTcXPhHSb230rykhhikibcm1fmrloNPuXbCWl25U/wDPFq+4NX0XwBoPh/8At4qn2SVlRXihVz81c82s/DazMUUlw8c0xVFSS2AJ3fdrkePnF7hdTXLCLPlH/hFPEl5dxzRaHeeV8v7wRNXTTeB/Et1L9ottCuUiZV2jZ6V9NP4p8F+H7+PQbvz/ADXdF4hG1N/3c1rN4w8NW/iA+GItHuHlt1UvIi/K+5c1E8wrSXuMpVVT05T5t8MeHPiH4e8T3HiCz0K8dLqF43tijDO5Mbs03wR8JZbCG4Hi7wlc3FxK8rpMQRhnr6gtvG1pqU/2LQreRL9ldoTOmE+RctmuZsPil4tnunlvdV04p8/m2QjBY7fu4rnlmdeG8hRpqrr7I8F8N/sxzeRcyWz3lxPLvlSN4mDfe+Va4fWNC8Z+G2ewvrdEmt9yy+qfhX218OfjL4u8Q+Bdb8QQaNp9xqekz+TbW8cf30/u14j8avitoPjF7hdS+HMWj65En765DkMT7iuvA51XTtCVznqYSE5e/A+aHS8vmS4urnJRm2pjpUuxzx50gHoGqPz1fMg4Vnak+1KDt716csTUq/HqWsPCnH3Tf8IWMMvibTkmmkAa4XcQcGvsC40q/iCS2WpSnbGuEL/LXxx4TldvEenABx/pC9Vx/FX2Sd5Ee5/uxrX5Xx5i/YVYRsfY8NYbni5FGXVPEll8l5GJkb+ONaqHxdDuKz2lxHt5zsrdydhDNn5abYW9vNHJ50KPubHK1+f08yhPScT6f2XJ1MnTdesNZGbK8jfa2CCcP+VafkXPUQSY+lKfCnh+eTfFZfZ5W/5axcEVLN4SmEITTPENxC/+1zXTRlhpVeandeplUqtRamj87fj1b7Pi1rzb/wCPfiuU0Hct/Eq8Hzk5/wCBV2fx9t59O+Kur2t+3m3e797JH0NcJYX8dre27MjktIuOK/rnIJ0f7Po876H85Z0pRxtV+Z9oWviC9Szt0F2U2wpx+Fadr4z1OKI28v70MMZJxXn+naxYXMEHnOUk8pM54/hrZSU7htYV9LUweWYmOqR4FLMsZg3eLZ29hreJd110lCrkdttdJ9psZdNvBHf4H2SXnb/smuK005hO9R+NWLlRFp946cFrZ+h/2TXwuacNUZVHPDn02X8a1Iw9jWhdHxfZwxza3HC74D3jLkf77V9sWfg7WLfRrKbSrr7bttkzFJxj5flxXw7Z3Cxa5BJ2W8/9nr9A/D+qoNJstp/5YJ0b/Zrzc9xGJw8Kbp7H02SYfB5hCSrbnMbb+0AbVdNltg3CsFyprbTUoCw8sqT6PxV/VZRcsNzEo3Yt8tV9Z8PaVqEwE0BB2/eRyMfL7V48ZUsyS9urWGqrySrOGF1T3Pojw+6tpNk4/itomb24rSD1U8M6akHhrSlSXePscX4cVfeLYcV9XT5YQUYbHytaoq03UAfe5rV0F4xe+XMcK69ayhyanhfym3NRV/eQ5TE6m/ubHT7eS8mceQiM+a8k+GXinQb/AMZeIJpLrbPKdkIcYJXNddrd5D/Yt7CWynkMcbs15T+z19nuL7XdZvPsrh/kUkjI57VWHwfLhak5eQHut5qcEMJkTJxxz3aub1HVZ7wbV+UelO1+aBLmKFLkEbFOAw21QQK/CumP4eaMPh1bnDlIdnBz1pHRsdKutaOF3N1pFhVs/wCzXX7SMXYTRTVWx0rc8OXL2zFWf5P4gayzDzxjFSplF2qazqpVVYR1K6vb/ao4cjD963IgAMrXnLb1ZXD/AHWzXdaLere2KP8A3BivJxdD2STM2aVVb62iuojb3Cb42GGFWqY65riXchI8w8RaDPoc/wBp05T5Snd9Kpz6ze6u6PqEjyGMbVya9TmsIbuMwTICjeteaa5pX9j6jJHsxGx+SvdwGJpVvcmveRqivv8Aaj71RBjUgPybq9No0iShgoKnowr1F/DOlP8AD+O5u4x5y2+/f+FeTebk7WH+7XokOtvrngptNlukinhG3B7ha8XNaNXmpzh3LPL9ijK7cc0mz2/StSbSrpEE8sY8s9JE71TaJV+7ivfp1IyjdAV9vvRt96kZfWp47Ca5XdaoZH9KJVoxAqqmT1qMiR38qGEyP6Ba1k0JFhabU75YU6iJOtVo9UNt8llCI9vy+aRkmpVbn+BAIdJmhQS3g8tH7HqK1dMvdGsItgkOfWsG8urm55nnZvrUDKuKJ0Z1Y++xM7I69p/8MtVJPEFsl9HMjExquGHrXKJ/smpl3bSG6N1qIYGHUix1jeJbMjgVUm8RWzyxDyzjuc9K5tPl6U8Hdmh4OnEfxHYxa5YYHJrP1K5hvJsxGuf5X7rUqu6nhjThg4R1TA0HRgaq3kbMuVpvnvj5m5pRPnh619m4hErRW7tgmpvKZMVKroelOxlc8VoiyHZ7fpRR81FMD6Mooor8vPPCiiigAooooAKKKKACiiigAooooAKKKKACiiigAooop3Agmj/jWoT0artQTRj7y1anqBVIbGKF6U4jcc5pG+WuhNANPWmt1pd2aNm7ndSAbRT/ACx60eWPWnYCMsc0wMc1IU5+9Tdnt+lMBySOn3alivGX5XFQfdoLDFQ1zAaiTJIuUqnfdUp9m3yVBdh/MJNKmuWQEB6008il29qdsfH3a6LlkO1l7UvzelTJEzsFC1dSzUD5+tS6nKTczcOR0pdvvWg9shHFV5bcj7i1KqcxXMV9ppm1vSp/Jk9Ke9s6Rl2qucOYq7W9KaQc1NTT1qkwI9po2mnKuadj2ouAwIcfdpdrelPXpS1QDQjelOAOKKcOlQ3ygOVGztp4TaaE+9UlZt3AVU3HdUh6UifdpazkA1k3Kd1fK37WXi7xs11P4N8PyPZWIh/fyx8Gfdz1r6r3Yryz47eA4/FHh5tQtov9LtfmIQfM6162RVqNHGwddXQnsflb4t0K8813u0kkf+J5H3muDa2S2nnjVQHdGGNtfSvxG8NQ28ssxfy933Y9v8VeA+JLBLS9EyPnazcba/aI04VaXNE8y9pHEXkTRx7HTDr2qmjLWvqjrcM8yoBu7elZm9G+6leXUp8krAmMak/4AP8AvmlZox998U1pbRR/x8H8qy5irllLG6mjEsdsSjfdOKqyL5ZIePBXqNuKtrqbJCkFvfyRxr94dc1XmmhmHz3jk+pWsaj5i0y5p+g6xqVo9/p+iXE9uhwZY1+XdSXem6rYLm+sbu2RTtydwqzo/i3xDoVgdN03xG8NtvysYT5RU2peMte1ix/s7VNSjuIFfIyPmFcs6cZxsaKpy7DLPxJ4jsNn2DX9Uj2/d/0htorobD4xfE7SsJD48vELrtCF65JE3kbHFdh4e8SeEdJ0qOz8ReBl1d13fv45sOfm9K4vqnJry3N8PWlJ6zsdBoHx88d+GkQWNxaSjduy8WX3fWug0n9oXXUN695osVx9vOZiF5G772K8v1ufRLzU57vw/pUumW8+3Zayv5mz+9zW5cr8JV0CN9M1vWINc+bzYXjPlO3s1ZVMly6T56kNWd9PM8VS9ynU0PoTw9+1X4Zs/DNz4V1Hw1ItvcKu52bP3a6NP2i/gjrCQf2npE8dym1klK/c218aWaLe6lHYfbUgL/eklfCpXW698PdT0HRjrw8S6Rf2a7fkt51Mp3egry63DuWqVndXN4Z1j4u9z67tPjB8G/FmrfbZtbjj2PE5hmXGWX7uDXY/8JL4U1/xlaarpXiewa1RV8wb1Ga/On5HO503Ffun0rasbPU7fTv7cttQVIv44/Oww/CuPFcJ4fk/dyaZ2UuI8Q378Uz9LJr7REuvOsLWKed4nUmA8D5a+d9BhW38bTvNdYLNPmLdlkr5x0fxt410XZ/ZfirUYNvPz3DPXQ+FfiDq2leILfxBfv8AaZ4pvOfPHnL/AHTXlYzgjFxtOlJM9nLOK8JS5vaI+tfh34juPB/wH8U+IdHf/TG1Bkjl7Bt3SvD/AIu6zN4m1a31i7AS9urVZbgD+Ntte1aP8V/h18V/htq/gLQdLi8L6hK6zpAX3pM/8RWvH/Hnww17VNe8221DyIIIVjX5PmG3+KvKwfDmY0sTyNHas6wc4Ofc8ZTc0I2q2NzdVq3pNxc2OoxX8cMTmArgSjIPzV37/CGGRVSbXpV2eiVJD8GbXaf+Khn6r/BX0yyPHKV+WxxzzfCcruzpPG2jvH4i8J6hHEP9MCHjaK+gRayYAaJztiTkLWX8Ofg/4L+KjW9n4svryFfDlrmKe2lZGbA6kV8peKvjt8UfCXjnWNM8H63/AGhomnXjwWwnHMiq3evhOMeEMXnOJtTesT1cj4twmXUvZyPsHaEXDcUlhujtnz/er5d0T9s7xaqeT4t+HqTlVx5lq3/j2K9g8N/Gzw94l8HSeOY9MvbPw/av5VzfSxkJDL/davyvGcEZzgrznS0PssLxNl2LV1UPS45hndmrA1HyyK4bQvip8OtdUmw8WWZK7dokcDO6ugj1K0vkMlneWk6bWbMcyntXlwy/F4epFVKbXyPWWJw2Kh7k195+f/7Q969z8Ytf7o03WuN8Pxp/atmkrDZLcooPXvXunxu07SF0e4v7jS4v7Tvbxwtz0ZF/9mrl4fhfZQ/C7RPibo82+4i1ZLG9hPfnCuD2r+p8rdsupPyPwfM6VswmvM+sI/Bnhy+0qzjvNKSV/s6bpBtGeKz7j4X6SkRfT72e1kX7qM2VrptHlRNJs1eTeVt05/4DUs1yG+7Xx/8AaWKw1V+zm0fcRynC4ulD2sEziG8N+ILAlLd0uY/R6o6zNq2n6bcPPoRSNIXUlWyOld2bjnrVDV5mOm30Lqjo8D4yvT5TW+H4oxSqck9Wedj+BMByPEQ09D89/ORtRG4/euf/AGevs3w5qUUOkaf5Nz862yKw3fxYr4+TTbT+1E3ISPtf97/br650vwBMdKs7yz1sRu0KssTp149a+sqZzgsvppY3qfJUMjx2Olz4J/AdO2qS3IAaWtuw1RzMh4wqN1+lcSNE8T2Df6TbJIn/AD0R+taFtczL+6ktrjYytuOzFDwOWZlT9rhKiV9SpLMsFLlxdNn2X4bm8/wxo8suNj2aMhHOflqTUWQriNgT6V8vaZ+0j4y0Sxg0e2trBrezRYo3bAJVa7LwN8Q/FHxAmvNS8yP7Si7nt4/ufKvY1rDByw1lUeiMYYSc/fsd1rOteK7EFbO0ijX/AJ6g/MK5KbU/FaS/an1V45M8D1WpIdY1R7cPezPKjJmUbPuNuxijXf8ARpooQ+/cm/O3H3q93BeylO0UmOeHnDc5a8sPENzem8PiG5jC7v3Yf5X3VT8NeE7Hw9Jd3n9o3I89WbaHxXSL85qLVLBX0+dzuBRGYGvWm4/BYxsQW0svmCaK7vwXRe7GrMGg6x4i1i3srfUb3dlWC78fxV51/wAJ94ish9kgnQRou0ZXOKhj8feI45zdjVpI7jb95ThRWsctlKnL2Yj6lgtfE1hrvn6jpMjJFEtqZQ/yhB91q0SnzPJtwKr/AAR1LUPEvwutLnWLx7i5uJG3Ssetb+o2EiKY0hya/P5TcMQ6VTpoBgswam/xU7ynjYpICH9Kk8v3ruuZ2Itua6fw3efZ7GUqm/ZyawVj/wBmtzw1C0q3Np/fjauPGqMqeomjPh8XXFrqMz3C74WO1QO1dZYajbX8QmicEtXm2pQPbX0sDrzuqxompXOn3Ixny/4qyq4OMqanAjlPTUCs+a4Px9sku4lUgleuKva34qa2jVbJs7xywrkZrie7nNxcEuW9aeX4SUKntJAkQBGFOX0p+33puw+te3bmLiMcHgKM1ejuTCFtzkbvlNWvDtrBNeGe4YeVbrvcetO1G6tb29e9t4dsX3UH9a5Z1nKfsiixmTTI41nuQbe4/g67Kr6xpGlQ2D6nY3IkXKoB0O76Va02R7m3MDaZJfS/wBe1Wr/wPdjQkv7ttl0HZzCOdlcNar7KXJzWf5mlNKTSexU0/wAO6fHaf2hqurDy8ZSHHWqWoeI7dUNtpFqsIXjzNvWsu5upLmJIHc7Ity43VU8oL92u/C4RyXPXdyqqhGXubDZpp7lt88pc+9R7TjFSbfejb713R93QjmISDmkdW21KV560hUYre/ugV9relPHAp233o2+9QmAlFLt96NvvVgRP96kqQpz1pPLHrQA3d7U5Pu0eWPWnAbRtoAKHmdfuiiigVxPPk/u0UtFAXPpCijJ9aXJ9TX5a27aHAJRu520uT6mm/wAVUAtFGAOgoBI6GgB2xqaRtpxJz196aSeuT0qYtsAopu5h/EfzpdzDGGPHTmq6gLRTck8E5p2B6U2AAbjtp2xqRclqVieOT0x+FT1AbRQCcAZPAwKMnGM8UrgFFGT60ZJ6mqAKRlBGDS0hJ9aAK8kbIfao3TIqaUnOMnFRkGtYuwELJtoHSpGXjFAXjoK0T1AZRT9vHSgKOwq7gQP96nP92nOvOaRxjp26e1LmAhakpzZPOaTk96a2AckzxcI2KcJmc4k596i2+1ORRu5ApaAPWBWbLNx2qwjRyrjZUKdcdqmhAx0pTZRJFHFEdyJipWbJzTRTj6Gue7Mxh24pjfLTm6U1uOlXEoN3FEgWRGRujUgzg88k5pQoHIABptu9gKUlu0TFduRULIc/darkzNv4Y8cjmoWLnjcfzrSMmiiDaq9qXavrTmXJz36U7Z7CtObUBoAxS7V9acBxzSHrVp3C4m1fWlAGKSnDpWfKK5MEGelPCio4896lT71KWgXHgDFLtX1oVqeCM1g2URslMa1jmUiRN4ddpBqwuM96kG3NLmsRzHxr8fPgTe2+pXGsW1sX05yzgejV8W/EjwktqXmihwFLV+xutaZp+sWEun38ayQyjbz2r4f/AGjfg2/hq4lltbZ5ba4LeW4HD1+ncMcR/WILB1viWxxVafU/PG9j2TPDt+7WI3y16L468M3WnXzyeSQFbBrz+5RUk+Wvp8UnfUxSKznJpmF9BUzK1Jhq4ZFWK2WX+7/3zRkt1x+VTOrbai2t6VnblGNKA/SmqvNPbo+7jZ96ia3mhCySKAJfuYbOaz5g5R2Xxw5FNE9whykzg+zU1W4prUcxaY8X11nP2hz9anGsX3lpC7o6R9MjpVSio52gtIuJq04yAox/u5qWHVRBh0tXTb935yR+VZ1OXpWbvL4y1obUfiME/NCauR67GCWVCN3UbuPyrnFbinKcDrVQsnqiva8mx21prFs4DyEfSta31K1lwAwHvurzdGXHWpkbpya6o1LmTZ65o+svpt9ZX1vc7JLO7Rl2NyU3Lur3TxV4hv77xleaz4b1mOSzukTZH5oIXgbuK+OYrmdPlSZwv+9Vy21G+jYOl1KNvo5rkr4R1aqqwep2YbGRpQ5Zn2N4b1q78R6PcvKoW8srhw7Duv8ADVKz8aQPrJ0Y2E8jsVVWQcV83aP478SaOhGna1cQeft3qG+V/rXTaJ4816xl+0RTQu7/ADF2X5t1arC1ZfaOlYqjLc/Qj9mm3iudZ1W0mYiO4gaEnb/CRivJvGf7FnhKz8XXdonxIs7a9vZmuI7aZ8MN7fdrjfhJ+1t4k+G1z9on8KWurJLt3hOGNZfxA+NumfEX4pxfEKXQ7zSoGeIy2zyZZNv3sba+ZxeW5h9anUjs0WqtGWx1uv8A7EXxA0WOS6029stQt4oGdnD43/LXV+GvAd5efsS+JPCsFsHmmvGMiLHlnYN6VpeKP2jvBPjDxT4Yj0Dxbd2WlabbbNQjlRgrvjC7v71d58LvH/hmz+HN4trr2mPexPLMkMrja/3tvHevOxH172UY1odV0NI1YNWPzruvhLc2yxiayvbZ4kwjhXSuh+HXh7VNE8TWd9carqf2aJlV4hK2wrmvsj4LfEXUvizruq6F458K6O9tapK8e2HY+1fU1wdnqXgnxPqOq6PY+EZ7SXTrlkEoYbT81VKOGqydOrS1NKeIqUf4c2jlf2tPhLDb6J4U1Hwgkvl6kvnXEcvZ8fM1c98Kvgn8QPHHwg1jwTo6RG7sNRi1WJC/8Ctlq+of2h/DthN8JPDj3d2IPs6L5I28v8tYP7KqXtpc+I7CzVDJNpropbtxWGHquOEcYrY0dSVX3pbnz/Z/H7w1pUx0XxGtxb3dg32aYgcbk4rpLL4x+DdTT/Q9Ygd/4UH3jXA+PP2TPi1b6lqN/c+G55Ipbl5PNhcOpVmyvSsf4TfBO+0r4p+H08TWlzFbLdbZkmhIRlavNnleHr3mme7QzzFUoqHRHulhr9rfgPb3SSBu38VWtRuIm06dtv8Ay7v/ACNfOvxp0rW/Bfxk8QaV4c1e5gs4p/NhQcDa38IrrvgtafErxbr+j2Vxr8aWl5ceW63HPyVxS4a9nJYiFQ9T/Wh1aLpzj+J5lr3wg1LQvDekfEF54pNP1G/8log3zRtvr6s8P2sL6DZK6Ahbddv/AHzVf4i/BDxjpXgjxf4V02KDULfRL9NVVs4xAxG5cVx2g/HT4ewQ21hdXFxbzrFsceWdqbfvVzcR4OtmFOPsFdovhbMsNhpVFVlY9JSBE+ZE/Pmp3VfLfai52N1Wsuz8V+GtVggvNO1mKWC4OyGR2xvarF/cD7NOkLpJJsbAV818VRo4uhVjComkfcRxWFxdGUrqWh5BfXmi2er3FstipTf85L52V7p+zxq+j2kt8LCIS5jyy/jXi3jP4eW2leEbPx7Z6l5/2y4eG5tircPu+Xmum/Z21WHRLq81e/fMc/7pVPZa/WMyrxjlfuy1sfneBw1XF4lwitNT2rxb4z1nwxcX62OhJJHLNujfZnYnpXJ6r4+XUri3m1RfIuJV2/dx92uh8S+MIY9Bj1ezQXkavsVNv368k+It3qPiBdK8m1eN8uwKL9z67afCebr2ip1VbzNM2yidKl7SB6NY6zZ7xm7BLerV0F5tk0m4ded0TdPpXE/DWfw1rRttG8SeHXi1W3Xb5rHAk/u/N92vYPEFtYWHhLUbjSdKJSKHlBzmvs6uYUfbJQdz5OpSqUtGj5av2b7VItU3XINWJn3sZi/32b5PSo8bs7Wr7GjO1OzM2j7A+Bral/wpa2bSGxeLGzxnbn5q6/S9f1yLT7ebxFpckksg5CLjFc/+y6ksHw0QXM6mNLhmj9+K9H1ez0fxTF9ki1eKKWwkSZiG6fWvxvNK6hjKsbdSDldWvLXUDGbWAwuv3w/3qpqDnNdl4k0S1WFLqLHn7V3OP465LYo+bmt8LV56d0SIj7W2hc1Z0/VZLC486Pk9GBpsNwlq4k8vzPY1rLoltqsBurN9j7c7RV1KkNp7EsfLo9p4nge7i+S4Xn61ydxbSWUj20ybHXjFdRot1JpFybW5Upvb5TUXiuxiIfUBycVlh6soVeR/D0Ecp5a7Sh5pnlfLTULt8xWrKKO/WvWgw5iDyVPQU8QsTtUVZEYxmum8N6B57C7u1wi84Nc+IxaoxJbM2w8LX81k0sfA6sPWueu2NpMYHUjb2Neq6jfxabYSzonyxLnAryW/1NtZvTfbAA/YVzYCtOvJuexXMW4fE97p1k9ppiGN5P8AWOOprsYPG0Vx4ZkmkwLtU8twe7etefqNp3UxXwNnauuvgKNdqaK5hjks7St/G2ajctmnzFVG7+Go69GD5Y8pVwooooJDHtSEDFLRWiZSGbV9aTb71JSbfenEYzb70lPKjFJVXAjbrSVI3WmnpU8wDaKKcOlXEBtFPooM5IZRT6KVyLH0bRRSjtX5acwEYNNxzmn45ptWgClABpKfQAh6/lTD0P0NPPX8KYRwfxqY7ANooopvcBR1p1NHWnDmqYCr1oalH3qRqnqAg6UUdqKOoBShaVelLTYDSO9IwwKfTX6UAQyDmoyOKlcc0witFsAwilC8U7aacF4ppgR7eKQL1+tShePypAvJ+tHMBE60yQccVO68dKikHFKMtQK5GKSnEZoA5rfowG0q/eFLjijuKlAPTqamh6VClWIBlaUh3JlHFB60qjikbrXOiGiM9KY3NSsKiNWtCgHSnjpTQOKcKp7gV5V+Y1HjnFWJF5NRleapMZEVpdvtTiuTTgPWruFyPbxUb8MasYHpUMi/OapSfQaZHTh0pNvvSjpRzMZMGANSI26oV61LH1qJ7ASDpTl60irTwBmsmQFO3cbqNq+tB6Ug5SrPKyoWr5U/b2+KWr/Drwt4at9HsYp5NSvMy+Z/cU/MBX1eyI3yzKCjdRXz9+2N+zb4j+O/hrT5vCetW9rqPh4SzW1pN928Y/dTNejlVanQxdOdR2RNSPMfF3iPTdD+Jfhk+K9ARA0g2z2q8mN/4q+ZfFOl/wBl3UkTRlG3dDX0N8Jfg7+0fp/jS8s9P+HWoQpDuXUYZxi3kVfvbG/vVx/7Q/w81LQdRN/NYPbFXxcQuuGjav12njqGMXJCd5HI4cp4Oy5o2+9SbOStJs5rLl+yQQMvFJtUDcx4qVh/DUN2NsDqtRP4RL3ipfXETxfZ7Y5kl+8fSoLW3maMmVshPu/NT9M0s36yKLgxCLvT4rOSxaWOUkn+GvO9t79jX2fUcB7UbfehadWvMRAbt96NvvTqKAb1G7fenL8tFFBV/dFB96VfmptOVuKCCRPlFTKelV9x/vU7eeK0W4SLyMMdKmt24qkj8VYhkrdMSVzRh4ZOK2rGYq+1W4rBhm6VpW0mMNW9NlW5TstOvigxuyK1oZ/NA2tXH2l0ysOeGrdtrnyWB6itky0zfjeTG1iH/wB4ZqzBlXDo5jlVshkbCj8Kz4ZQ4Doa0If71KcYy1kaKR1Gm+LNf0uf7TpuqXFvI6bHZX+Z1rT0jxpqulPK9qEH2g5m9XauPSXGKspLxurinhaU3do0VSR6742/aC8QeOfDOn+GtZ0uBItP/wBXJGfmatD4LfHXw58OtWvL7XbKcxXEPljyzXiW9mNIeoPGfeud5NhatN0oq1zSOInHqfRHw9+PEb/F7WvEOq+KriDw5dRbbSwlbKI2PSus8B/Fu6+IviPX9O8R3OjR2FlPE2mSuihz8/r/ALtfJaxDG3aPvb/+BVchuJlKMkhQo3y7eK8+rw3Q5HCG/Q3jmE9mz64+Mer/AAfT4mW/h688BxaxPdWyyz38LK7dO1Yt54P8MeGPiX4el8GWUkFnPKjiPr5e7mvnJNY1KK5F8L+fz1VR5hfJ2r2rUi+Ivi+C8t79NXkNxalXhY8421wvh2tCNoS6GixUZI+3rvRx4i1bxzoxmEX9o2CQrIezV8reJP2GPGNnbXF5Y69bXrou/wApOSd38NWPD/7VfxA03VNQ1K+02w1E38flSCT5Aq/w/dp3hX9o+/0rWoL68trv7PE0ryC3dn3s/wDveledSyfH4RudJXRdOtSjoS+O/gjcr8CfCdpoXhud9Rt7lluXtl2Shs968y0LwJ4z0fxXaaVqT6nabXXzVZmI2Nx1r35v2ltEt/B1nomiXN5baj9paW6luUGDE753Crviz4j+HvFfiO2+wanYG3W2t089F+Z5d67lrkjg68b+2pXvc9Clj+SPuSJdY8AanqXiKL4Zf2KZ/Dl5pHmJMEx5dxt6/wDfVeFtZxfDi5v9M16Ypf27PEkK85Vfutmvt5fF+mpr+kaHpdzbTvdQsrybxuj2r61yvin4H/B34j+M7yy1OC4OtrC0s8tu/BT+9Xl1Ie0fJiIOx1YDN6mBm5Uz5nbxFLpXwu8N3l+nmR6ldumwt0/Gug1e/n07T9KubGDeJ93mYXK/nXsfi/8AZR8H+IvAOh+G9E8bix/sa4c21zdcB2b7yHH+zV3Tvgfc6D4BttDi1C01iWG72ySZ6wL94g1nQ+rUJXgz0v7dqV4NSOX0/RbRLSJpkjcyIr/cwRu5q5q3ja50HxD4f0aFUktL87J43/jVvlri/ixcfF3wd4if/hEvD09z4fi8pIjGm9HX+LJ+9XO/EC+8eP4w8Najpfg+5NpAIHlcDOxmYblrvpYarOSalo0ZVcXSrJ3WpwPxTex8PfEjWdH08FYFm8wZPTd/DWPDfuwGHzXQ/HvwdrumfEi71i904i21SFJLWVmxv/vce1cRbxSRqnmoUP6V+pZfX5qEY36Hz073Z9wfst+IYX0iTw5cJvH+vU7v4W7V7FqOg6K0cv8AZ1q8E90Pnli+9+NfOP7OL+Vr0UayKA1t8w3rzX0dcI81lPCGlDuOCnavzXiCly41yj1FFc3ulLVXntLGC2cOURVi3nu1Yn3hjFZlr4U8bQ6jcXN3rUVzYNEwii3sSG/vVf0y2vorMJqJAuFb5vm+WubCYj/l0b1cMo0+ZO9h23/ZxVzT7+bT5Q8bfL3FV2X1o2r616EuWUeVnBI7VbW21+084IM9/asbVoVTS5LG7U5X7jYqTwtq32G5W2f/AFcvFdNrFrDc2kkaouW6GvH5nQrcr2M2/ePJ2tsfLSpbPJKkUXVjWpqGmyWZLbDsrPR2jZJU6q2a9+FXmjeI4nRaX4X8i4S4uvnCjIFdNn5NoAAHYVT0u5F1ZRyBsnbg1cCFhtFeHVqSqSvMTKGqSwLZyfa/9Vt+cf7NeVXK2qXjw6VCzwMfl74r0Txm3kWHknrJ1rkPDmgpqWqpZZkCMrPle1erl84UKbqyKgZklhqUajNq3ze1NvNOutPijmutmJemK2rvQ9UN3Pa2U07wRNtaWVsAfSsZ7S5DNHPM8gX5eW6V306/tFeLNDQsNKkktBPMq7H4FZT2c0czRvyVPy1fjeRIBbeYdmc4zTYgpv41c8dya0jOUfekSmZ7RsPvLz6U1l/4DXc6p4b0gWH2+O48xyv/ACz6bq5O20rU9QOyztd4VsZqKeOhOJqUNvvRt9609Q8P6tphxeWpHuKobNv3lrrpVI1I80GRzEe33o2+9SbU/u0EDNW2w5iMqMU3b71KVGKbtFUmWRMvNIVGKe1NPSqSAj2+9OooqwCiiigTQUUUUBY+je1KO1Lwo/vUqsOOBX5alc4APWmEYNSkgnpTdnuaaAaBmnjpSBcfxVIoGOlNoCL+L8Ka3T86kchtysoAYYJHHXqAR3FVoLOK1RkR5m3FuXmd+fTLk4pRtbUoXcaMmjb+FG33oZIqdakHWo0XBqZGHTaKp76AA60j8VJxnoKZItStwGdqUDNOxhaN4PYU7agJ0pwFKBntTtvvSewDGHemOOKmO2mSLn5h+VAELDmmVPs/zio9tXdW3Abtp4XjpTxt/uCpFK4+6PypXAgC8flSBeT9aJbC3mmW5drgOmAAtw6oceqqwUn8KmBC5LIvXPTgCo5uwELr8tV5Bir74KcIKqyIR05pwl7wFMjigDk1JsI6rQF5ziutNagR44oPUVIEwvNNdOlKICL1q1CPlqukRz1P5VahTC4qJtASJ0NNbrUiAYPFNbIPAH5Vgn2AjbpUZ6VMzqRggCoiuelaPQAHenAZoVDjFOVab2AYwyaZt5qxgegpNoz0pXstQK23ml21NtGenFLgegquYCuV9qjki53DNWyoPSjauOaamgKGz3pdrelW2iVui4pPK9qfPECuqspqRPvU/wAo+lAU5oc0A4D2qbaaYlSVm2ABTSEHNSL/ABUMvNTcsiZeKbtNSlOOtN2+9FyOUjCf7OPouK8N/ak/Z30v4o/D7U7zTLRP7atbZ5MJx5+3mvdtvvTsjbtdBIM8qe6966MJjK2EqRrUnZozlA/n9v7Cez1C4sLiIxyWrtC6lcMGXtUDQ8fd5r6a/b2+EkXwy+OVzqun2xi0fxQPtUBxhBL1dRXzYUOfu1+wYSvHGUIYmPU42+WXKUDF9aikTitB046VXeNsdKuoBRC3EbkwsBuqMoTzKxL+tXHGDtqB14zXLOBdmVdvvSYapSue22k2e36VJKRHhqMNUmz/AGqXyx60A4yGDpSN0pxG07aa3SgQlFFFHMAUu72pKKAJopO1TxS/SqS/LUiSbatMDVhnVsCrscyqPvVjQyrnctXY5v7y1rCYG/Z3OfkP4Vv2dz8gDmuRtpGGGrYgugVHzYNdCmWdZZXmzA3ZFbdtMpAw2RXGWNy2fvVt2d5sYbjxWiY0zpUl6VMr8VRt5klUbWqwr4G3bSaHEshvmy1TKw4quvzGpUposnCA9+aerYPSow+00b8/LSCJL5maQn3qOnKvapZYq9adSBTmnBN38VUAIyqfmqxC7J8ytj6VBs/2qkTpUOlGQJ8pp2mp6pZTJc2WpXEDr91lds11en/Frx3pt8moWvia4Fwi7fMk5YrXCebsxUiSZPzVjPA4eUbTRrGrJHrem/tFeMLCxFjcW1ncxpI0oJU/eb71dn4f/ant7Oxisb3w3J8sUqM8b8fP3r50U7l6VIjbf4a82eRYGTuomscRKJ9R+G/2jvDH9k2FprN5cW88DP8AaCU3+YrN8v8A47W9D8X/AAa+lSXmlaxHPcO6qySLjCs3vXyC03FQOqqpbc4PqGxXM+H8PJ+6dEcdKx9k/ELw98N/HlhpGqalFFe3KP8AZxNFMowj/eYiuP8AjJ4H8H22kaOltYE/Ypkt08t1wU/vHb1r5mbUNRjTFvqF5GNvQTN97+Fqkl8UeJpY445tZuZhEdwEhztb+9WmHyarh5pwnog+tcyNfSkv/D/xft7qx1Ge32X8RiAdh8jMu5a+kdTf4u2/iy8vNK8amKwlk823gm5UL/dr5Xi8QXralFqtzsuJ4pElyV67WzXqlj+0ZrE1w8+r6ZBIV2+Vhv4a1zLB1MTblinZEU66ivfPdIfi94/0dZdF1vSrfU7tht822XDdOtT+E/immolNMvNBvLSJn2pNJ93dXikX7ROiJfjUtR0eS3k/jki531b/AOF8eA9S8R2F4NRvLC0WRd8TxZU/jXjzyXl/eKNnY6vrdFxaTPqFgc4209UP3dvNWdI+yalYQaraOZbS7iWSGQjGVqy0CqOE/wDHa8ZzXwnNzGS/mIQ0eQVOa7LSdXS5tkimf94B82a5/wCx5/h/SnCEoflyKxrQhUjqTbmLHi4vGyQouUfqa5o27gfN0rr2a0vYI4b0429xU0WgeH7kbIrkh/VjxU0sX7CnyNFHK6df3dpmGGQgfeq3b+ItQgnZ5pPMT0rVXw1FHdbIbqKQ7eAGzWW+gamzuVtGIz1xWiq4ep8SAo6rqFxqspeYnH8Iq94LX7Nq5m/uxtWdLC8chR0IK1PbXJgBeBSH27WNbTjCdN0oAaF5PJqejXDRzeW9vM25Rxla5B1bbWotxMkckaE7JetZ7IX3rFl0T+IDit8LT9low+IZNNbMi7INjr1PrVe5vEkQKkHlv/Eacyfw1C0X413qMQ5TX03xJHZW/wBmkg8xMd66jw3ren3I8mBBFI3b1rgAntVzSA6alF5TbHyuDXJi8JCUHKINnqLoky+VPGJEbs1c9rPg+1nV57QbX9K6Ey7YY3nkUnbztNVr/WtNsE8y7nEaMMgFsGvAw9SvRl7gcx5feaZfWkpjlt3+u2q6QTO4jWF97dtteiapMup6P9v0pkcepri31S92sgKI/rt+7X0OExM8RC5USvfWyQSmCM5KIoPs1UijoxRwQVqcyO7F3bJb7x9aSeaa5kCHB7IK748yLkVm61HViaF4ZDFJw61Dt962U4iuMakpzLSbfen8QxKKXb70bfeiwCUUu33oosB9IP8AdpEFMor8yseeSFjmkplFMB9MZyBRRQAuSTTqZRQAEDNG1fWiilYA2r60v3RupKcOlMBFlapPvAUwKc0tMBxG6mBTmlopgSD5falqJu22ioSAdTlUHrUdFMCTaKYUGPu0lFKwCrS02m/NV2Am/hppAb71NpdwqGgFwuMVFs3U89aKEBHLHwtQsnNWuzVGR7VomBBj2pGVakZNxo2e9O4DEqVDTApzUq0NgDMVpuSRTmptQkAbV9aRlWloq7gA6Uq9aSikA+imUUAP2r60bV9aZRU2AftX1pCBim0UWAKKKKLAB71H/FT3+7TFXNFgJEFWNg/u1CiN/dqyq1LZY1UAp21fWn0VFybkZAxTdg/u1Nt3ClELN92i4XINg/u01tqg7evSrPk9tprJ8WeKPC/gnSZNa8S6tFZWyHG8nkt/dA/ipKd9ImkYOp8B8p/8FEvhr/wmfwnsfENtGHvNDu125+8Ub71fm5/wh+on5tg+b5sV+kX7QH7UHgfx54K1TwRoemPcG4+RZzxn/aFfGN5pT2cSeW29MKPpX2uS5liMHhlSZ7mByKGIhz11ZnkEvhrUVHFpVSXw7qfa1r1K4V8dDVUoVba2zPpnmvX/ALaqy6GlTh2hF7nlM/hvV9/FpUEvh7VUXmz4r1xrG5lR7hLZ3jT7zqMqPrVaQxMMbk+mVp/2tUlujJ5DR7nk6aBe+aFktCgxVOXT7qJ3Tyj8teqXkO6LcAtYDxJuO+IZqlmifQwnk9OkrwODa2ukzuiI/wCA0myT0Ndw0UbfeiGKheC2x80KflSeM5tUczwBxRU55BppV8dDXYvbWjfN5KUx7e0x/qUq1izH+y5z0OP2n+7RhvQ11bW1of8AlilJ9jg/55CpWMQf2NUOV2mkx7V1H2K2/wCeYo/s61f7yCq/tGnHcf8AY1XucvRXU/2VY+go/sWzb+EU1mlEj+x6nc5qIlSNtXInat5NEteOKtxaJa5+5VxzaiugLJa72MOGVwOtXbW4O7azferXTRLJx8+R9KsweG9N3g75/wDvqr/tuhH4jRZDiGQ2M3vWxbz/AO1U1n4Y04jfvnI/3q39P8H2LyopknjDfxZ6U/8AWDCwV2aUuHcbV2SKFheOp25rbhmZ1Bat3Tfh1bSt8t9L8vqcV0Fv8MLaRN41GRR67hWX+tmXd2dMeFcd0S+846F9y1YDNiuw/wCFXhOV1Pikb4cv21KkuLMu/mNHwpmMfsnIbufalD11f/Ct77BVL+Mj3FR/8K11dfuXcB/4DWq4ny5/aMZ8NZhHeJzo6rUuV3V0Ufw613P+vgP4VaT4d6wOrRH/AIDV/wCsOAl/y8RzvI8dD/l2zlQD1p4+X2roZPBurQtt8gn6VA/hbVx0tHNbwzvBT2qL7zN5VjI7039xi/LTh1rVbw3rC9bRxTG0HVV/5c3/AO+a6YZng3/y8X3mTy7EreDM/bmlWrUulalENz2cn5VXaO5Hym0l/KtfreHqbVEJYatH7A5W5pzPxxUG2fn/AEaQfhT+cZZCKI1KctpEzo1f5R25mHWnvgio1ZVA4NL5i5xg1srfZFyyitYjXFQSpjmrLkYqvJ8o6VSuZ25SKR1Rdy1SuL3y8D+9TLm5ZiR0rPmfzcBiK3hT5jKo+Ynmu3lXaznFdF8M/At38QvGGkeG7ZjmadfO+XOVXmuShikuLhLSBDJK/RR37V+gn7JfwSPw78Pp4o1+zJ1jUx+734LQRddteXnWPhluFc38XQcEe1aT4etdB0ey0WCL5LKBI1wePu097BtuU/KtaVWZgW60qpuO6vymOIm58zOlMw3tygqB0LVvNZrIahl0zYhlYcDrXTDExejNeYxTFSruiXatUNZ8V+GNDlSHVNWit3lbagPPzVpqBIoKFHDpvDKcgr9a3d7aoLkSblYujEH1FOa8vFHy3Eg9s0FRioyDijkiWU7z98fMfGfWrP8AaEa2Is2s13r/ABAUx09aj8rcR1rRRjICqVtv47PefXdUGoSNMxNrai3DcNjpWr5O35jVrTdFk1aTyY0IHrVe2jR9+ZPwo4mWBwfm/iqNY2Y8LXo2pfDq/EAezAll3fdziug0bwVp0Fon220XzcfOP9qs6md0Ix90EzxtbcqhO3G31puGRtyHBXvXbfENILa6gggtfKjRMZx1rkWUH+KvSwmI+s0lNlNcw2z1LVba+jMTyXAf+A1T1O4vNR1CUaghQr91T2rrfAOlNqfiKNihaKL759Kr/EHTEs/Ec/ykDb8prNV6P1v2NtbAkZ2ha4ukg28yZgfjHpUerw6ZuNzZ3X3+dvpWW6qBtqJk44FdccPGnPniUmRhjmhman7TRtNdiLI2ZmO4nNM25qQg5pYk3k+i9aYEDdaSjdvORTh0q09AG0U+incVxlFPoouFz6Iooor8zOAKKKKACiiigAooooAKKKKACnDpTacOlAC0UUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABTcbvxp1OHSgCHb70Muak2r60bV9adwICpzTl604gZox7UXAKTb70tFFwE2+9G33paKoBlFK3WkoAKTd7UtI3WgA3e1G72pKa1AEm5P71DMn94VWdaidOM7qpIC550frTTNGo3Zqjjb3qveS+TCTVRp8+gGk1/aDgvinDU9NT78y1xszyE5ZzVK4huZC3lZNd0cCpLVgegf27o6/wDLyv8A31QPEOjZ/wCP2L/vuvNLm2vEj5SqzWdw6/IB+NaRyunLeQSPTJvGWgQNiS/iH/Aqi/4T3wwvBvkP0NeYTaBNOdzyxL9TWfe+GJoxujuYs+1bRyfDy05jNM9ys9c066jE8c8flN3L1eGt6Ii830WfTd1r5vfTvEe3YmqSRp93A+7USaNrxcM2ryf99U/9Xacv+Xg2z6ObxBpTuyQzF3X5sAcfnXwP+0g/xe+KXj+5Sw0S8/sjTmaG2iBOxh/exXtl7b+LYYBHBrsiBegFcVq9v4qjk859eePbwXZ8V35dw7Tpzb5rm2Cxn1ZttHiPg/8AZ6+LOu6iLB9ES3SX5vNlfAT616Dcfsd+NEZIR4g06UO2CMrxXmvxg8aeKvDUwbw/47vHuPm3wwzNXmNj8bPi5pE/2+DxbePIw24Zs4r23w1iKrvCSSPUfE1WK2Po3/hiXxM2pwQ6hrtmli3M0kZG4L7V6Bqf7LPwf0/R49KNsXliXc96ZcSu31r47/4aN+NCfMvii4+7t9awtY+L/wATNYJN94pvyX6nditKHC2IUrzmcNXPalbc+2tA+G/wv8IafeWGn2ttcJeLtmFxIr1x2sfAb4JavBIrWyWsu1mWVbnGyvi5/EHizJdPEF/vb7x85qqPrHjJwQfEd4Q3yn981evHh+EVucjzWrHqfTOsfAb4Kw6VLbQeM9uptuCTyT4RPw/irzW9/ZtmaTdpXxF0O8jZurzKmK8dksNSm3NJqE7lvWRqr/2bqQQxpfXCBvSRqb4fgJZ1WPS739n/AMcWs5SG50ueNfuypdDDVz1/8LvFFjIyXn2KNF+832hStcy8PiVbcW663e+Wv3U841Vm0/XLlBHNqNzInoZmNT/YdOJ0Qzuouhq/8Ib4hkkKW9tFL7pJ1qhdeGfENo4iudNMW7ufu1Fb6RrcD77e+vEb/Zdqt/2br92uJ7+9ce7Uf2FTkU89qdkTN4I1mG1F5M9ukbfdJlq8Phl4jlsvtls9pP38tJVJrPfQdXdAhuLtwvYtxRbaRq9m5a3vLmEt1/eGhcPw7k/27WKl14a16zYC406RD6AZq3aeCPEt3EZksQEUbss2Km+zeISOb2WT6u1ObTvFMy4+0XGMdBKdtJ8N0urF/btTsaGp/CDxppulwaqlpb3Mc67tkUylx+FZEHgfxa7Kg0K4Lt90YrU07QfGTn5bzUMdgJW21pjTfHkPzCXUML0+esnw3S6MFnk+xqaT+z58TdS0L+24tMt49pVfs0kyiQ7vapdX/Z++KmiRiWTw99o3BWxC+/71Yiah8RLdCz6pqqbehEjVah8SfEiQ7Dr2sEbenmN/jUf6sQ/mNo57PsdLY/s0/FG802K+jj0u2lnPyw3NyqEV3M37H3ir+y7OfTfF+h3F/Kv+kwSXKosP0b+KvHxJ45v5Qs1zq8h3dTcH/GtCOw8Vwrl5dTTcc5M71nPhqH8w3nVeWyPqH4bfsZeEjp+zxz40tZdVlX5IbS6A8v8AH+Kug1L9huS01WE+DPGlnJpOf3y3UgMqr7GvljR4fF5lW4SXVN//AD0WZhXYW2q/EKwjMlvf6qCv9+dtv868zE8KylpCrudlLOa8Foz6Xtf2QbG21WJk8e2X2KJlZ45CC7t/Eua9ab9n74RzDd8qFoPL+SfAz/fr4Th8VfEaS43SXd2f+2rVpnxT8Qk+X7ZeAf8AXwa5HwPJ71UbvOMZPVM9w1/9mvxfYX0n9k6rp93bMWZP3wGFrDh+BnxBe58gWlhhf4xcrXj9t8WPiFo968TalcyIvRC5Nb1l8V/EV4TNc3NxFxuOJG5rmfAzv8Z30uKsZBcstT2CH9nbxb9hlunv7ISovyQhwd/41z918LPHNmwU6Sjhj1315jcfGDW0czR3d7vTgHzjWbc/FzXr5gr3moZb/p4cU48Cc3/Lw3/1txXVHtGpfC3xho9tHczxWvz/ADBBMuazk8K+IfNSJ0jQt38zpXjmq+MPFV0iO1/evG3/AE8NxUMOt626jdqGoE/9dWrRcAx61CocX11/y7PZb/QdbsLk2xhSX5cq6PkNT4fDeuzLu+zIP+BV44+paqoDPc6if+2rVoW+paukYddQvQPQzNV/6iJfDVCXF1SW9I9Tfw3qyXEdo6RCSX7gLrUGp+H9V0eQR30cCO3Ta+a86Gq6uTu+1XB9zK2aa95qcuC13cyFuxcmtlwUo/8AL0xlxbU/59I7p7S7kXZtgNE3gjXl0Y679ntjBv27Q6l/++a5W203VL5AVubiPb/ebFaEXh7XvKHk6pcSd/L81sCtYcIqP/L1mL4rl/z5RHJot/t3SWPH+5Vd9BkiXfd2cYDdN61oJoPihztlmlUf75q1/wAIDqWoIGm1GcexauynwzGH/L5mf+tLnvRRg23hufU45ZLPTYykXU9MVC/hKcKzNFHXSJ8Mb+EEJqlwB6ByKzNR8JXtp8y6jKdv+1XZTyNR2qs56nECl/y6RgHQkJ2CHL/Sm/8ACE6lfk+QkSbV3bXetCbRZncK9/JGfY05fCV46Bo7+4Iz2c12Qyrl/wCXjOGWb83/AC6Rxd/4UuIpSkyp8vykiqb+Fbfjn/x6vUrb4bver/pF5OS1WYfhPbLIFkmuTXRDCwpf8vGc88fzf8u0aH7MPwu+H8/iRvF/j7WrG3tNKdXtbOWVQbiX++/sPSvt+x8YeBrjd/ZvinTpI2GOJF4+gr4jj+FWixENtlL+ua2bPwLplkmIbmVW9nIr57M8kWY1faSqu2xzOo5a2PsdvEmhE/Lq9oyr90+aKz9R+IfhDR13Xmswfg+a+VxojxLti1CcD/fNZOqhLEj7Q1zdj025rnpcIUn8VRgpH1jB8Y/h87bf7cVfqOK4P4nftFeHdPiTSvD979qeVm8xk42V4ZazaPcQbzYXLbe2zFVZo7C8Z2i0SXKjrsrrocKYSjU9pJt2GpyND4hfEXQvEqWz2rSPOgxJJ/s11Hwk+OemeHbP/hHvEl7K9qpzbyvyUX+7Xl0sUMDFp9EnAXsErQtLLRb2Dzm0WWTb0BTGK9uvlWErUfZtGyZ9MQfGj4eXKb01xB9RirFv8U/Al1cR2sOvQGSX7gLV8128GlM4h/4RuT8q37PwrpUsLXB0wROpyueCK8Wrw/h6cbqTFzH07FGZ0DxMhD9PmrTTw+wjDzX1vG7fwbxXkFlrv2HTIVt9QkklI2kFulUJtV1F2Mhv58t/tmvn3k9apL3JWKUj33T9D0yF9+o38IHpmuktL7w9ZRiK2mt0C9945r5a/tS/I+a+lP8AwNqiOsah0a8kb/gdYz4YrYj46gM+sv7c0b/oJW//AH3TX1zR2OP7Rh/77r5LbWLztcyj/gZpi6pesc/a5f8AvusVwdb/AJeBY+ndaHhrXoDBd6hbqE+4d4rgtT8NW1pLmz1O2ljZv79eSwX1ypLLcydf71WGvLnG4XMn3fWu3D5DVwztGpoPmPoPws+h+HbTY2o20ksq7pnD4zWR8RpdM1axF7bXlubi37K4JkrwmWWZ/mNxJn/fp0E12x8lLhwG/wBqlDh1xre2dTUrnOluJNr43LUauP7wrm912kpWSQsM1IJJM/fNe5HCcsSzoRtx95afsBH3xXOiaTH3zUq3O0fM5/76pPDsOY2JTFGfmemwzRRrJ/t1lpNvP3qkD5+U0exKbLAMSDANO3r/AHhVfaKaQM1ViUy1vX+8KN6/3hVOiixZc3r/AHhRVOiiwH0rRRRX5geeFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAOHSlpB0paACmt1p1NbrQAlFFFABRRRQAU4dKbTh0oAWiiigAooooAKKKKACkPSlooAjbpTT0p7LTSoxTTAZRS7fekqgGUjUtI1ADaRhuFLRWyAiZMVQ1HEq7RV+4cRpurMPOWbmtoAUjBxtZage2THU1ec+1V3YY+ZsV205AU3to+etQyWULqVfkVbcxbTzWe/nNnmumJJBNpti33Uf/AL6qv/ZkS/c3/Sp3TUc7YeaYy6sM4QV0RfmHKUbmT7N8ro9Z9zrFtbqXaKZ/91al1G58RI52Qxt6ArmuN1vUPGwDrFBCA3old+Ho+1Yi3r3jG1it821neOfZa8N8f3E2tuZna/CbejvgV1usan4thQ/aX8s+1ctfpeaj813I7+27ivqsvwsKOpnM8b1Hw6bi4d3Q/XrWTd+FuCywtXtk2mwsoxAufpWdd6Y7KcQxj617aqXOZo8X/wCEW+f5ojSP4aRR80Rb8K9Qu9HvlUuEjY+grFez1rcQluP++K6IyIaOCbwwjdISKg/4RhYj81u5r0qz8Pa/fvsit0/EU280HXtNfY9vG59q0UodzN0zzf8AsSBePsUn/fNH9iRk4FnJ/wB816E9rrzAf6An4JmprbSPEc4Hk6bk+8VS3DuLlPOf7Az/AMur/lSjw5K2Ntof++a9gh8F+JJot7w28Y77+Kkj8HasT5cPlySf9M+az54hynkcPhubd/x5v+VbNp4Mv5Eylg//AHzXoE3g/wAT2zH7TCsSL/GRWLc6zrGjSGJ5ZXX17VMZxfwsXIcjc+GruJvL8or7bar/APCMu337SR/otdpD4qhlO65tt/vitjTfFumWx3pYDPuKu7jsP2Z5zF4bi7aZcj3K1ai0mW3xsspB+FelP41sHGXswo9kqnceM9GXrBj/AIDUe0nI0hQOU06BlOx7K4z7LxWi1mXU7dKuAf8Abbirk/jrSl/1KFPpWLeeNp55N1v5nl+h71L940VCJLLptxcKVhttjJ1zVJtKntkzNCQfaoU8SXJcuc5/h9qkTxBeSybpn3pWLbibQoIfZwzGUNHvH1roRa3LxhnfP/AarabewSr/AMezj3xW3FfxqoQw142LxNToe9hMJDqZ4ivE+5PIn0ps41GZNv26f/vqtB7+2yV8rn6VE90zj5Lf8a8x4muj0YYagYz22pxdLy4P40zZqOPnvrnH+9WytxMv/LHNNe4nb/l2/Sqjiqktzb2FFR0Mg+VbjzZk8w+p+9UTa5Yr8rWua0bxdql3tn/Kue1SaOECWKzkz/u17VCTnC54daKjPQuvq9g6kLYD/vmq6zwz/NHYge+2q8f2x1DpbOFb1FdBpdncuoCwtn/cq23DVBBc25SSKbAUoQKuQxNnO4Cuhfw3eXlpy0cbr93LYrLfwxqO4p+oapb9p8Zqq8aPu2BUkdF3TIU9Kl+yGQjc4x6UReHLxE2/PU8Wh3KH5lkpqk47MHiYS6CrFs+XirlhpxecO8TlP9im2+iTyvs/eVuWujrbAfNdg+tD549TGdSnLobNjo6vAGS0uTWrY6b5J+eCcfWreiL/AKOEhu5s+hatT7HeSHH2qTNYuqcr3M5ISWCuhArcs4IfKHWqn9lXjfN9oYj/AHauwwzQpsd81zzqamZHeWm5SYm4rlr/AEKWZyxU4rrZCyg7jWdNfQrlWzmqw9eSYHIPotskwWSHea6DTbGCMAC04/3aRpoFl8woT/wGtOy1CB+FQp+FdM8QwJkgGPktgPotSNC4XJSp4r62Xsf++atpLHIAP71c7qcwrGCIZluTKXwvpVuO5tEPNtk+tW54Yg2MVGBCv/LImiwyCa/tkQhLBiWqOyvokYl9O2n3FaEJO4bYOPcVPNdWNqm+7lghT1ZqzfMOxQe5gl+Z9PH/AHzWL4jOqLahvD2nx/afQ8fLXQrqOnXa7rKaGYeqNmoLmWNF3lkH1atafMijjIR492D/AIl1nIfUjrSSWPxFnjLra2ED/wB0da62LUYsZaaIf8DpF1SwkbAvrcn/AK6Vv7Sp/KNGDFN4qtUjF5ZwM/rHWimuaqF+bTS/uGp0uraW03ktewB2/wBupw6r80MkUn0em1zayRdiP+2b5h/x5EU9NRuZPvQulWEmdhj5M+lL+9P8Cf8AfVZNeQ4ldbi8Y/K7AVE8M237n61d8pz3Rf8AgVDWyN94p+dDaLIhNtQDH3akiuP9k0osGP8Aq5hUgsJ/7+6srohIfFNzTsu2SJMU0Wbr820H8aPszMwycD03VL94BVdmH+uz71LDdFGyCN69KRbeEnavHtT1sI1+dpB9KnQaFebedzGpE+Zfu1E8MKDd5q0R3boNqOMVDRSRNskb+A05rd3I3KRTU1GbHapvtTuBuArORQJFsGKlVm71B5vtSef/ALNQ0BbRwKdkH5qpef8A7NSJNxSaBIs596KhEvNKz5osVYl3L6UVFv8AaijQLH0xRT9y+lG5fSvys4BlFPooAZRT6Qqc0ANopdpo2mgBKKXaaNpoASil2mkoAKKKKACiiigAooooAKKKKAHDpS0yigB9NbrSUUAFFFFABRRj2pdpoASnDpSbTRtNADqKbtNG00AOopu00bTQA6im7TRtNADqKKKAGt1pp6U5utJQAykbrUlIVOaaAgpGqQg4pjKaoBlIzADJp+01BcEAVrECnczmRtvQLUIUYqZhzuqMr82a3gBXcVXmhR/vrmrj/dqF+ldKYFF7aHHT9arOm0VoOvBqrKODmumDAovceV61C19833jVqZAwqq8Y5+Xmt0oy3AwtY8YWenzeU6kvt6Vy174u+0lv3QTdXY3WgaZdyb7q23v61TuND0KE/vbZK9PDzhDYVjz66s5/EP7qHEhqr/wrq/xyFr0AnStKUy2NsgLelZsniifJ/wBEJFepTxVb7Bm0cZL8O7kfxRj6tVe4+H95tz/ox/Gukudc1GZyyWL4qlPea9M/7uwkIrqp4uv1ZnY5G78B6pv2Rm2FUn8B63bMXUW0jt712/k+I2G77A/41DOnidMY0wHdXVHGT6sHA4v/AIRrxVD80Vpaf99tU8OneMguz+xrN/cjNdjZWfieaX/SIo4h6Fa2k03WYfmW8hH/AAGpeYTiTynnw8PeMJ8N/Y9nGfXbVOfwl4/lk2tNb2yeqCvTiupLxc3SFfRKWb5YQqfw0QzCqT7M8pk+G/iK4YPf6+8o/uJxT08DeKrKJv7G1WKMt2P3q7+W/wBQRGZbbf7ZrKudev4XLfYCPo1bLG1ZEuB51qOifFCzG+VvtZ9MZrlNTi8alymo+GnkPtFXs7eNL+H5fsh+X/Zqq/j+65zYj8Urpo4qrH7KDkPDvL1eE77nww8SeuynpeWrE4snXavzZir1fUPiBOYyp0sSewSuZn8VXckhf+wQecr+6rsjipy+JFcpykLWkwz9jcj2Sq9/bq6caQ6J6suM1vX/AIl1h5N50KPp1EWGrl9W1bXrttkySRxt90BKqFTm3Bsz7qCyA+a0CvVXZaEYWBj9VqQwXH35FP4mnMj4+7V88RpldreLI2oBUkVrAx+Z8UpDL/DRvm/hAB96zbLhP3jo9JsrXaPnl3e/3a2o4bZT+8TNcfZ/2rOQEnCD2rqtOjl8sLMxd/WvnswwzlLnufSYGu7WSL6xWGP9SKfttP8AnlQlnNncqD86nSzmx/ql/OvIdPzZ60ankiDbaf8APKnbol+5bZq9DYTvhkt6m/s67Hy+T/49UxpSN1KMjm7u+tmk2SwkD2FV3/sqYbPKcr7rXTHRJifmhp8OgSbwfs1e1hKrhCx4OJhH2m5hQfZioVIePpWnaYA+SMDc3pW3FpQj+9bc/SpPLtkH+oC/8Brq9tKXQzhBdzCnvLq3b5LTzttEOvXinH9lfhWrcXNsmN+F296is9S0hZvNeYUe0n2FOlDe5as76GeHfeWhg/CrUV3o4PL/APjtdDpmq+GZIwLqBNnc1owr4LupAsNoj/Sn9YlHocM3yvQ5yxutFLk7/wDx2tixh067G7II9634vD/h3G9bRPmqeHTdMiP7q1x9K56mI5iLmVFZ2NvymAauRXNui7fOTHvir76XZSj7hqlN4b0d3Z3gJdu+6sOdsUicXmnofLe5Qu3TFJNNYvjMw+WqzaDpy/MsZb8ab/Y1ofl8g/8AfVOyZNh8sthg/vR/31VJzpzfxx/iauf2Hp7DlCKgfwppJ+7Efzq04xCxGIbZ/wDVPbf99U9bCff+5W2/OmN4PsD/AKt3j+hpV8MS2/8Ax6Xj1fPDuFhzWOsL86LbVUmi8ShD5K25/GryadrVqcwXZP1oS51WN/3tvk+xpKpyhY529tfH1yfKs57SP5fm/vVl/wDCMfEd2JbWwh9lru/t2oE/Ja/nTvO1XG42iAVp9Zl2QWOHHhL4hOMSeJDg/wCzVS5+Guu3hP27WXl3di7ba9D865b/AFiYpryer04YqcR8qPNk+GOsWw/0PWHt/wDcenN8NPEk4xL4olcema9EDp/fH/fVSifYBjFbfXag1TR51D8IrwoPO1u4L9yHarCfCKFGDNezn23mu8N/c5xEvNQXGoay8ZSJF/HpU/Wa7GqSOO/4VRaZ/wBZLn/fqeD4aeS22O8uEH/XVq3JLvxDjHlQ1H9o8SY+WGOtPa1ZbtF8iKK+F9Yhj8q2vnkT1NB0XxCmN85NXPtPiFf+WX5Gj7dryH50pc8+6HylQaLrb/ekP/fVPXw/qzry5/76q5Hfaw53bKuR3+pD78XHes25jSM+30HVoR+6cjd975qsDRdZ/imb/vqteLUWwPkINSfb2PesXUmXYxptL1NWCgnH+9SppupDv/49Ww12+fmoW4z/AA1DqSFymfFaXKMyzMcrUpS5cYZ81ZMoam9vvClzBylf7PJ/FR9nkqwvzUN8ppXGlYiCOv3qmQnFC0feNQ2MkHSjavrSJ92lpFiH5fanoTim04dKVhfCSr1pJWYDIpV61seGtFk1zVorMIShK7j6LWFarGhFynsRcgXw7qjKG3NyM/dor3RPDdoiKnHygDpRXzH9uLsaGvRSbjRuNfLHnjt3tRu9qaOlLQAu72o3e1JSFjmgB272o3e1N3GjcaBXHbvajd7U3caNxoGO3e1JSbjQOlAC0UUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUCchd3tRu9qa2VNG40Bcdu9qN3tTdx/vUZ9xQMdu9qN3tTc+4oz7igB272o3e1Nz7ijPuKAHbvajd7U3PuKNxoAdu9qN3tTdxo3H+9QAtFJn3FG4/3qAFpN3tRuP96mM3PWmgDdn5aRlpqtz1oZveqANvvWfNvWQ760R0pjwxS/M6ZNaIDNprLVySFFHyLgVAU9K2UtAKjqwWqzn2q7KPkqq6tW6kBA3zVBKON1Wiq5+aq823ZXRBgVHXioJU+WrD9KryM22uiAFaVeCqmsy601Lj5pWNacrEA1TuJWrppycdgMuXSbRFLMM1WazhwflH/fNaM7s1VK66dSYNFN7MEfulAqq8c0X3mIrYVVqCdkzt710xmzOxl/6T/wA9Hpkv2rb8kxH171f2pikdRt+auhT1Boy999/Gxpkkk2379WZ5FT5RVGaYVrCSkFircSzKfv1C88hXbup00u+q0j8fereJCInlZR8xqhM0gzsP3vWrMo3HO6oSB/FXRH4gaMsx3LHdkflUZjn2n5Yz9VrUYJntUZVMFVxXRCfmLlMhYpkPzQQf98UPNOg+W2i/74rQcKOpH51XmnhQHLD/AL6rSMvMiRnzajcxgltPik/4BVKTXUfi48OxOP8Arnirl1qEKoSHA/4FXM3uvrBJtLgj61tG0upkaDP4e1H93c+Gox9Kp6j4U0ab54LcR/8AAazn8QsTut9oLd91QnVLqT71x/49W6h2kWOuPCelqh3vj/gNZU3hzSGyPP5XvV2XUWSMmSQH8azPtbPl/Mgx6E0JPqNRLFtpVhbfNFMj/wDAq19Oi824RFXj1rO0+L7ZzEYCPY11Om6WqIPm5auPGSgo6nsYOTizQi0u1ZQxINSJp1oh3Lj/AL6pUsHUfep620X8a5P+9XhucD2VMSWFcDbKEqPCJ965z+FWFtoe3H/AqkFnakcyYNXTlFblSm4rczXvJol+XGfcZpE1Kd/vyBPolWbm1tIoy7S7gtQ2baYkh8ybAau+koy1R5eIvKdxwuC5+a4l/CnpYTTnbvkI92rTQ6Io3LcDNXrOWwePh810/CY6mV/wisdxFsuOd1T2HgnS7eTc9sr1uw4cjZzVyFCp+Za53WnESTRFZ6XZwrtXT4iPdK0IbaGMgw2FvGfaOpbdPlqVpUh+9XPUnORk4S5hyibPMUX/AHzVlF9qqJdRM2KuIylc1lrIjkkPA9qY68+tDNt6U5fmqWmIZj2ox7VIyFunFIyOg53UczHySGY9qCP9mhmb3pGdsfdp/EHKyG4keEDYm/d/47Vd768A2pD+NWnmC/eFRPcnH7tP0qoqIcrKySXzN+9c49KmT5D8v8VBkun+7DR5N597ya1DlZKHb0pXPy1XZL1T/q6D9qxytBfIOcbxtqu9sjfKzU/bc+lJh/4+tBKgQ/2fCo705LPoE/WrLdKYfl+6cVWppyDfscw+ZsUBGX5duaX5v7zUqM2aV5lcouzp8tKqUbjTstT1FyshKcU07f7masNtqHbu7UtS+Uau3723FFPwF+8KTC+lHNMBAntQyHP3akX/AHaX/gNLUBNm6nogpu72pysv96kwDYP4sUzyY88Zp+5P71G9f7xpARmNl+6aUBv71PZ0/vU1SrD5TRzAOX5ab92lyvrSfK38Qpc0Q5h69KVfmFIpXH3hSo3O3IpcyLiOK5/2aMcbc0E+9WbCyvNSmW3srQzyelZyrQpq82Q2JbQy3M6QwoWd22jFe1eBvCQ0HTRPdKPtj859BVPwT8Oo9FjTU9VQSXjfMI/+eddsIlDbv0r43Nc1+tfuqWxjJjfmoqTC+lFeB7Qi5Bub1pNzbutFFVIwGh2x940rSPj7xoorNACuxP3jU6UUVpEBx6U2iigAoooqACnDpRRVxAcn3qcetFFSwEooopFhRRRQAUUUUAFB70UUCZBO7Arg1Q1GeaOEPHIVb1FFFBjUMz7dd/8APw/50fbrv/n4f86KKDGmNa9u9x/0h/zpPtt3/wA/D/nRRQaxHJdXD/emc/jU4mlx980UUFi+dL/fNHnS/wB80UUAOE0uPvmjzpf75oooAPOl/vmnpLJt++350UUAI0smfvmlEsmfvmiigqI7zZP75oWaX++aKKaKYebJ/fb86Y0smfvmiir6EIPNk/vmjzZP77fnRRSBirLJj75p3myf3zRRVDDzZP75pjzS7vvmiigIiqzN945qXYu37oooqxMpywxFySgzVO5jRYXKqAaKK74bIcTPeonoorS5ZDIAV5qFo0x90UUV002BXlij2n5BUIhiGcIKKK3uxMDDEw+ZAaYbS2I5hX8qKKd2SSfYrT/n3T8qa9laY/490/KiitIt3EytLYWX/PtH+VQSabYf8+kf5UUVabEZ8+mWH/PpH+VVX0vTtn/HnH+VFFdcW+UBr6Vp23/jzi/KpbbRNJdvnsIT/wABoore75QNC28NaC7fPpVuf+A1oxeDvC7ddEtT/wABoorirTknoxPYafBPhOQ/PoFmf+AU1vAXg0jnw5Zf9+6KKxdSfdjSKlx8OvA8kZD+GLEj/rnWFd/DD4fCQ/8AFJaf/wB+6KK6qE5X3Iq/EQ/8Kv8Ah9/0KWn/APfumN8MPh/j/kU9P/790UV1xnLuUV5Phf8AD7d/yKWn/wDfumH4YfD8dPCWn/8Afuiitozl3LgPs/h54JhlHleGbFfpHW/B4N8LL93QrQf8AoormxLfKddElm8NaAI/KGk2+302VB/wi/h8L/yCbf8A75oory03c70ypP4X8P8AP/Ept/8Avms6Xw5oSn5dLgH/AAGiitbsTKN3oGjBONNg/wC+aoR6Bozn59NgP/AaKK9HCtmIN4f0VWG3TYB/wGnxabYRN+7tI1+goorpm2Z9S8lvCmNsYFTxRR5+4KKK5W2E/hLgijx9wUPFHn7gooqbsQgijz9wVJGig8Ciii7GywlTpRRSbZgSUHvRRRd3NokbdKbRRRdkSHbV9KNq+lFFF2NDaRulFFVdldSu9RtyOaKKabKK07FR8pxUAYsPmOaKKpt8okSYG3pTXAwKKK3ptmgzAwvFORRnpRRQ27mfUftX0pG4HFFFW27GvQr+bJjG80+dmUfKccUUVMG+YUSsZZD1c1cjRSvK0UVMmwJWVQgwKcqKTytFFYSbAvLa25TmJanisrT/AJ4J+VFFZ3dwLKWFn/z7J+VaEWlacRzZxflRRUtsTLsWjaU6jdYQn/gNXofDWguTv0q3P/AaKK4q05dyWWU8LeHdv/IItv8Avml/4RXw7/0CLf8A75ooric5dzCe5LH4U8Obf+QNbf8AfNOHhPw3n/kDW3/fNFFR7Sfc0iXbLwl4ab72i2p/4BXU6Jo+l6fFtsrCGEf7K4oorzcVOT3ZZpt0H1plFFeb1OeQUUUVmSf/2Q=="
hero_bg_css = (
    "<style>\n"
    ".st-key-hero {\n"
    "background-color: #F4F0FF !important;\n"
    f'background-image: linear-gradient(90deg, rgba(247,243,255,0) 0%, rgba(247,243,255,0) 100%), url(\"{hero_bg_uri}\") !important;\n'
    "background-size: cover !important;\n"
    "background-position: center 85% !important;\n"
    "background-repeat: no-repeat, no-repeat !important;\n"
    "min-height: 220px !important;\n"
    "padding: 25px 28px 22px 28px !important;\n"
    "border: 1px solid #E7DDFB !important;\n"
    "border-radius: 22px !important;\n"
    "box-shadow: 0 10px 26px rgba(81,38,111,.08) !important;\n"
    "overflow: hidden !important;\n"
    "}\n"
    ".st-key-hero .page-kicker {\n"
    "display: inline-flex !important; align-items: center !important;\n"
    "color: #5422B8 !important; background: rgba(255,255,255,.72) !important;\n"
    "border: 2px solid #8B42E8 !important; border-radius: 999px !important;\n"
    "padding: 4px 12px !important; margin-bottom: 5px !important;\n"
    "font-size: 11px !important; font-weight: 750 !important;\n"
    "letter-spacing: .45px !important; text-transform: uppercase !important;\n"
    "}\n"
    ".st-key-hero .page-title {\n"
    "color: #111044 !important; font-size: 36px !important;\n"
    "font-weight: 850 !important; letter-spacing: -1.25px !important;\n"
    "line-height: 1.08 !important; margin: 0 0 5px 0 !important;\n"
    "}\n"
    ".st-key-hero .page-sub {\n"
    "color: #17133F !important; font-size: 15px !important;\n"
    "font-weight: 500 !important; line-height: 1.48 !important;\n"
    "max-width: 60% !important; margin-top: 0 !important; position: relative !important; z-index: 2 !important;\n"
    "}\n"
    "@media (max-width: 900px) {\n"
    ".st-key-hero { background-size: 100% 100%, auto 125% !important; padding: 18px !important; }\n"
    ".st-key-hero .page-title { font-size: 32px !important; }\n"
    ".st-key-hero .page-sub { font-size: 13px !important; max-width: 60% !important; }\n"
    "}\n"
    "</style>\n"
)

is_dash = current_page == "dashboard"
with st.container(key="hero"):
    chip = ""
    # compact hero + attached status strip (dashboard and data pages)
    compact_css = (
        "<style>"
        ".block-container{padding-top:0.2rem !important;margin-top:-1.35rem !important;}"
        ".st-key-hero{padding:11px 24px 13px 24px !important;margin-top:0 !important;}"
        ".st-key-hero .page-head{align-items:flex-start !important;min-height:0 !important;}"
        ".st-key-hero .page-title{font-size:26px !important;}"
        ".st-key-hero .page-kicker{margin-bottom:2px !important;}"
        ".st-key-hero .page-sub{font-size:12.5px !important;margin:4px 0 0 0 !important;line-height:1.45 !important;}"
        ".st-key-hero .hero-title-row{margin:0 !important;}"
        ".st-key-calc .stButton > button{min-height:40px !important;}"
        ".st-key-hero .last-run{margin-top:2px !important;}"
        ".status-strip{margin-bottom:12px !important;}"
        ".status-cell{padding:9px 18px !important;}"
        ".status-cell .stat-icon{width:34px !important;height:34px !important;}"
        ".status-cell .stat-val{font-size:20px !important;line-height:1.15 !important;}"
        "</style>"
    ) if current_page in ("dashboard", "data", "weights") else ""
    # other inner pages: compact, rounded, free-standing hero
    inner_css = ""
    if current_page not in ("dashboard", "data", "weights"):
        inner_css = (
            "<style>.st-key-hero{padding:16px 26px 20px 26px !important;border-radius:20px !important;margin-bottom:12px;}"
            ".st-key-hero .page-title{font-size:28px !important;}</style>"
        )
    if current_page in ("methodology", "results"):
        inner_css += (
            "<style>"
            ".st-key-hero{padding:14px 24px 18px 24px !important;margin-bottom:10px !important;overflow:visible !important;}"
            ".st-key-hero .page-title{font-size:24px !important;}"
            ".st-key-hero .page-kicker{display:inline-block !important;margin-bottom:2px !important;}"
            ".st-key-hero .page-sub{font-size:12.5px !important;margin:4px 0 0 0 !important;padding-bottom:2px !important;line-height:1.4 !important;}"
            ".st-key-calc .stButton > button{min-height:38px !important;}"
            ".st-key-hero .last-run{margin-top:0 !important;font-size:11px !important;}"
            ".st-key-hero [data-testid='stVerticalBlock']{gap:0.2rem !important;}"
            "</style>"
        )
    dash_css = (
        "<style>"
        ".st-key-dashrow [data-testid='stHorizontalBlock']{align-items:stretch !important;}"
        ".st-key-dashrow [data-testid='stColumn'] > div,"
        ".st-key-dashrow [data-testid='stColumn'] [data-testid='stVerticalBlock']{height:100%;}"
        ".st-key-dashrow [data-testid='stElementContainer']:has(.winner-showcase),"
        ".st-key-dashrow [data-testid='stElementContainer']:has(.rank-card){flex:1 1 auto;}"
        ".st-key-dashrow [data-testid='stElementContainer']:has(.winner-showcase) > div,"
        ".st-key-dashrow [data-testid='stElementContainer']:has(.rank-card) > div,"
        ".st-key-dashrow [data-testid='stMarkdownContainer']:has(.winner-showcase),"
        ".st-key-dashrow [data-testid='stMarkdownContainer']:has(.rank-card){height:100%;margin-bottom:0 !important;}"
        ".st-key-dashrow .stMarkdown:has(.winner-showcase), .st-key-dashrow .stMarkdown:has(.rank-card){margin-bottom:0 !important;}"
        ".winner-showcase, .rank-card{height:100%;box-sizing:border-box;}"
        ".st-key-rcard{position:relative;}"
        ".st-key-rcard .st-key-dash_full_analysis{position:absolute;top:12px;right:18px;width:124px;z-index:3;}"
        ".st-key-rcard .st-key-dash_full_analysis button{height:30px !important;min-height:30px !important;padding:0 12px !important;border-radius:999px !important;border:1px solid #D9CCFA !important;background:#F5F3FF !important;box-shadow:none !important;color:#5B21B6 !important;}.st-key-rcard .st-key-dash_full_analysis button:hover{background:#EDE9FE !important;border-color:#C4B5FD !important;}.st-key-rcard .st-key-dash_full_analysis button p{font-size:12px !important;font-weight:700 !important;color:#5B21B6 !important;margin:0 !important;line-height:1 !important;}"
        ".winner-showcase{display:flex;flex-direction:column;}"
        ".winner-showcase .ws-meta{margin-top:auto;}"
        ".winner-showcase .rm-val.name{font-size:14px !important;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}"
        ".winner-showcase .ws-winner-pill{font-size:23px !important;align-self:stretch;margin-left:0 !important;margin-right:0 !important;}"
        ".winner-showcase .ws-score-row{font-size:14px !important;}"
        ".winner-showcase .rm-lbl{font-size:11px !important;}"
        ".winner-showcase .rm-val{font-size:17px !important;}"
        "</style>"
    ) if is_dash else ""
    st.markdown(
        f"{compact_css}{inner_css}{dash_css}{hero_bg_css}<div class='page-head'><div>"
        f"<div class='page-kicker'>{page_kicker}</div>"
        f"<div class='hero-title-row'><h1 class='page-title'>{page_title}</h1>{chip}</div>"
        f"<p class='page-sub'>{PAGE_SUBTITLES.get(current_page, PAGE_SUBTITLES['dashboard'])}</p>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

if excluded_companies:
    st.warning("Excluded from the calculation (missing or negative values): " + ", ".join(excluded_companies))


def build_dashboard_pdf(ranked_df, display_pcts, winner_company, active_df, res,
                        runner_up, lead_pts, methods_agreed, ahp_top1, topsis_top1):
    """Three-page PDF: (1) Dashboard, (2) Numbers, (3) Summary & decision.
    Returns bytes, or None if reportlab is missing."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                        TableStyle, PageBreak)
    except ImportError:
        return None
    import io
    from datetime import date

    PURPLE = colors.HexColor("#5B21B6")
    LIGHT = colors.HexColor("#EDE9FE")
    GRID = colors.HexColor("#CBD5E1")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=PURPLE, fontSize=20, spaceAfter=8)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=PURPLE, fontSize=13, spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("body", parent=ss["Normal"], fontSize=10, leading=14)
    small = ParagraphStyle("small", parent=ss["Normal"], fontSize=8, leading=10)

    def tbl(rows, widths, align_right_from=1):
        t = Table(rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
            ("GRID", (0, 0), (-1, -1), 0.4, GRID),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40,
                            title="NEXUS decision report")
    story = []

    # ---------- Page 1: Dashboard ----------
    story += [
        Paragraph("1 · Dashboard", h1),
        Paragraph(f"Date: {date.today().isoformat()} &nbsp;&nbsp; Alternatives: {len(active_df)} &nbsp;&nbsp; "
                  f"Criteria: {len(CRITERIA)} &nbsp;&nbsp; Current leader: <b>{winner_company}</b>", body),
        Spacer(1, 10),
        Paragraph("Criteria weights (AHP)", h2),
    ]
    w_rows = [["Criterion", "Weight"]] + [[CRITERIA[i], f"{float(display_pcts[i]):.0f}%"] for i in range(len(CRITERIA))]
    story += [tbl(w_rows, [300, 120]), Spacer(1, 12), Paragraph("Final ranking (TOPSIS)", h2)]
    r_rows = [["Rank", "Company", "TOPSIS score", "AHP score"]]
    for _, r in ranked_df.iterrows():
        r_rows.append([str(int(r["Display_Rank"])), str(r["Company"]),
                       f"{float(r['TOPSIS_Score']):.3f}", f"{float(r['AHP_Score']):.3f}"])
    story.append(tbl(r_rows, [50, 210, 130, 130], align_right_from=2))
    story.append(PageBreak())

    # ---------- Page 2: Numbers ----------
    story += [Paragraph("2 · Numbers", h1), Paragraph("Company performance (raw values)", h2)]
    raw_rows = [["Company"] + CRITERIA_SHORT]
    for _, r in active_df.iterrows():
        raw_rows.append([str(r["Company"])] + [f"{float(r[c]):.2f}" for c in CRITERIA])
    story += [tbl(raw_rows, [125, 78, 78, 78, 78, 78]), Spacer(1, 10)]

    names = list(active_df["Company"].astype(str))
    norm = np.asarray(res["topsis_details"]["Normalized_Matrix"], dtype=float)
    wmat = np.asarray(res["topsis_details"]["Weighted_Matrix"], dtype=float)
    story.append(Paragraph("TOPSIS normalized matrix", h2))
    n_rows = [["Company"] + CRITERIA_SHORT] + [[names[i]] + [f"{v:.3f}" for v in norm[i]] for i in range(len(names))]
    story += [tbl(n_rows, [125, 78, 78, 78, 78, 78]), Spacer(1, 10)]

    story.append(Paragraph("TOPSIS weighted matrix", h2))
    w_rows2 = [["Company"] + CRITERIA_SHORT] + [[names[i]] + [f"{v:.3f}" for v in wmat[i]] for i in range(len(names))]
    story += [tbl(w_rows2, [125, 78, 78, 78, 78, 78]), Spacer(1, 10)]

    story.append(Paragraph("Scores", h2))
    sc_rows = [["Company", "AHP score", "TOPSIS score", "S+ (ideal)", "S- (anti-ideal)"]]
    sp = np.asarray(res["topsis_details"]["S_Plus"], dtype=float)
    sm = np.asarray(res["topsis_details"]["S_Minus"], dtype=float)
    for i, nm in enumerate(names):
        row = ranked_df[ranked_df["Company"].astype(str) == nm].iloc[0]
        sc_rows.append([nm, f"{float(row['AHP_Score']):.3f}", f"{float(row['TOPSIS_Score']):.3f}",
                        f"{sp[i]:.3f}", f"{sm[i]:.3f}"])
    story.append(tbl(sc_rows, [125, 97, 97, 97, 97]))
    story.append(PageBreak())

    # ---------- Page 3: Summary & decision ----------
    top2 = sorted(range(len(display_pcts)), key=lambda k: float(display_pcts[k]), reverse=True)[:2]
    story += [Paragraph("3 · Summary & decision", h1)]
    story.append(Paragraph(
        f"<b>Recommended partner:</b> {winner_company}", body))
    story.append(Paragraph(
        f"<b>Runner-up:</b> {runner_up or 'N/A'} (TOPSIS lead: {lead_pts:.3f} points)", body))
    story.append(Paragraph(
        "<b>Methods agree:</b> " + ("yes, both AHP and TOPSIS rank the same company first." if methods_agreed
                                    else f"no, AHP favours {ahp_top1} while TOPSIS favours {topsis_top1}."), body))
    story.append(Paragraph(
        f"<b>Most important criteria:</b> {CRITERIA[top2[0]]} ({float(display_pcts[top2[0]]):.0f}%) and "
        f"{CRITERIA[top2[1]]} ({float(display_pcts[top2[1]]):.0f}%).", body))
    story.append(Spacer(1, 14))
    story.append(Paragraph("Decision", h2))
    story.append(Paragraph(
        f"Based on the weighted criteria and the TOPSIS ranking, <b>{winner_company}</b> is the recommended "
        "shipping partner. Review the runner-up and the numbers on page 2 before the final choice.", body))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Note: this report is generated automatically from the current inputs and weights.", small))

    doc.build(story)
    return buf.getvalue()


# =====================================================================
# VIEW 1: DECISION DASHBOARD
# =====================================================================
if current_page == "dashboard":
    st.markdown(
        """
        <style>
        /* Tighten the dashboard canvas without changing the other pages. */
        @media (min-width: 1100px) {
          .block-container {
            padding-top: 0rem !important;
            margin-top: -1.45rem !important;
            padding-bottom: .25rem !important;
          }
          .st-key-hero {
            padding: 9px 22px 11px 22px !important;
            margin-top: 0 !important;
            margin-bottom: 7px !important;
          }
          .st-key-hero .page-head {
            align-items: flex-start !important;
            min-height: 0 !important;
          }
          .st-key-hero .page-title { font-size: 34px !important; }
          .st-key-hero .page-sub { font-size: 13px !important; max-width: 52% !important; line-height: 1.45 !important; }
          .status-strip {
            gap: 8px !important;
            margin: 2px 0 8px !important;
          }
          .status-cell, .status-cell:nth-child(n) {
            padding: 7px 10px !important;
            min-height: 58px !important;
            border-radius: 12px !important;
          }
          .status-cell .stat-icon {
            width: 30px !important;
            height: 30px !important;
          }
          .status-cell .stat-val { font-size: 18px !important; }
          .status-cell .stat-lbl { font-size: 8.5px !important; }
          .status-cell .stat-sub { font-size: 9px !important; }
          .st-key-dashrow [data-testid="stHorizontalBlock"] {
            gap: 10px !important;
          }
          .winner-showcase {
            padding: 9px 13px 8px !important;
            border-radius: 14px !important;
          }
          .winner-showcase .ws-emblem-wrap { display: none !important; }
          .winner-showcase .ws-top-strip { margin-bottom: 3px !important; }
          .winner-showcase .ws-winner-pill { font-size: 23px !important; }
          .winner-showcase .ws-score-row { padding: 3px 8px !important; margin-top: 4px !important; }
          .winner-showcase .ws-meta { padding-top: 5px !important; margin-top: 5px !important; }
          .winner-showcase .rm-lbl { font-size: 8px !important; }
          .winner-showcase .rm-val { font-size: 12px !important; }
          .st-key-rcard .rank-card { padding: 8px 12px !important; }
          .st-key-rcard .rank-card .cmp-title { font-size: 14px !important; }
          .st-key-rcard .rank-card .cmp-sub { font-size: 10px !important; }
          .st-key-rcard .rank-card [style*="grid-template-columns:26px 140px"] {
            gap: 7px !important;
            margin-top: 4px !important;
          }
          .st-key-rcard .rank-card [style*="padding:7px 0"] {
            padding: 4px 0 !important;
          }
          .st-key-wcard { margin-top: 7px !important; }
          .st-key-wcard .q-card { padding: 8px 12px !important; }
          .st-key-wcard .cmp-title { font-size: 14px !important; }
          .st-key-wcard .cmp-sub { font-size: 10px !important; }
          .st-key-wcard .w-grid { gap: 7px !important; margin-top: 7px !important; }
          .st-key-wcard .w-card-cell { padding: 7px 9px !important; }
          .st-key-wcard .w-name { font-size: 10px !important; }
          .st-key-wcard .w-pct { font-size: 13px !important; }
          .st-key-wcard .w-type { font-size: 8px !important; }
          .st-key-wcard .w-track { height: 5px !important; margin: 4px 0 !important; }
          .st-key-wcard .st-key-dash_edit_weights { top: 8px !important; }
          .st-key-wcard .st-key-dash_edit_weights button {
            height: 26px !important; min-height: 26px !important;
          }
          .st-key-wcard .st-key-dash_edit_weights button p { font-size: 10px !important; }
          .st-key-dashrow, .st-key-wcard { margin-bottom: 0 !important; }
          .st-key-dashrow [data-testid="stVerticalBlock"],
          .st-key-wcard [data-testid="stVerticalBlock"] { gap: .35rem !important; }
          .st-key-dashrow + div { margin-top: 0 !important; }
          .stApp [data-testid="stMain"] [data-testid="stVerticalBlock"] {
            gap: .45rem !important;
          }
          .stApp [data-testid="stMain"] .stPlotlyChart,
          .stApp [data-testid="stMain"] [data-testid="stVegaLiteChart"] {
            margin-bottom: 0 !important;
          }
        }
        @media (min-width: 1100px) and (max-height: 820px) {
          .st-key-hero { padding: 7px 18px 9px 18px !important; }
          .status-cell, .status-cell:nth-child(n) { min-height: 51px !important; padding: 5px 8px !important; }
          .winner-showcase { padding: 7px 11px 6px !important; }
          .st-key-wcard .q-card { padding: 6px 10px !important; }
          .st-key-wcard .w-card-cell { padding: 5px 7px !important; }
          .stApp [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: .3rem !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    cr_val = float(crit_cr)
    if st.session_state["weight_mode"] == "Sliders (100%)":
        cr_disp, cr_ok_txt, cr_cls = "N/A", "Not applicable in slider mode", "orange"
    else:
        cr_disp = f"{cr_val:.2f}"
        cr_ok_txt = "Consistent & acceptable" if cr_val < 0.10 else "Review weights (CR ≥ 0.10)"
        cr_cls = "good" if cr_val < 0.10 else "orange"
    n_cost = sum(1 for t in CRITERIA_TYPES if t == "Cost")
    n_benefit = len(CRITERIA_TYPES) - n_cost

    slider_mode = st.session_state["weight_mode"] == "Sliders (100%)"
    cr_cell_cls = "status-cell quiet" if slider_mode else ("status-cell" if cr_val < 0.10 else "status-cell warn")
    cr_note = "Slider mode has no pairwise matrix" if slider_mode else cr_ok_txt
    cr_val_html = "&ndash;" if slider_mode else cr_disp
    agree_txt = "Agree" if methods_agreed else "Differ"
    agree_cls = "stat-val good" if methods_agreed else "stat-val"
    agree_note = (
        "Both methods agree" if methods_agreed
        else f"AHP: {esc(ahp_top1)} · TOPSIS: {esc(topsis_top1)}"
    )
    kb_alt = "Watch" if excluded_companies else "All in"
    kb_alt_cls = "warn" if excluded_companies else ""
    kb_crit = "Set"
    kb_crit_cls = ""
    kb_cr = "Slider mode" if slider_mode else ("Consistent" if cr_val < 0.10 else "Review")
    kb_cr_cls = "" if (slider_mode or cr_val < 0.10) else "warn"
    kb_agree = "Agree" if methods_agreed else "Differ"
    kb_agree_cls = "" if methods_agreed else "warn"
    qbg, qbd, qcol = ("#F1F5F9", "#E2E8F0", "#94A3B8") if slider_mode else ("#ECFDF5", "#A7F3D0", "#059669")
    st.markdown(
        f"<div class='status-strip'>"
        f"<div class='status-cell'><div class='stat-icon' style='background:#EEF2FF;border:1px solid #C7D2FE;'>{icon('truck', color='#6D3FD8', size=42)}</div>"
        f"<div><div class='stat-val'>{len(active_df)}</div><div class='stat-lbl'>Alternatives</div>"
        f"<div class='stat-sub'>shipping companies</div></div></div>"
        f"<div class='status-cell'><div class='stat-icon' style='background:#F0F9FF;border:1px solid #BAE6FD;'>{icon('checklist', color='#1E6FD9', size=44)}</div>"
        f"<div><div class='stat-val'>{len(CRITERIA)}</div><div class='stat-lbl'>Criteria</div>"
        f"<div class='stat-sub'>Evaluation criteria</div></div></div>"
        f"<div class='{cr_cell_cls}'><div class='stat-icon' style='background:{qbg};border:1px solid {qbd};'>{icon('shield_check', color='#059669', size=44)}</div>"
        f"<div><div class='stat-val'>{cr_val_html}</div><div class='stat-lbl'>Consistency Ratio</div>"
        f"<div class='stat-sub'>{esc(cr_note)}</div></div></div>"
        f"<div class='status-cell{'' if methods_agreed else ' warn'}'><div class='stat-icon' style='background:#FFFBEB;border:1px solid #FDE68A;'>{icon('scale', color='#EA580C', size=44)}</div>"
        f"<div><div class='{agree_cls}'>{agree_txt}</div><div class='stat-lbl'>AHP and TOPSIS</div>"
        f"<div class='stat-sub'>{agree_note}</div></div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    @st.cache_data(show_spinner=False)
    def _cached_sweep(df_, pcts_, types_):
        return sensitivity_sweep(df_, list(pcts_), list(types_))

    try:
        _sd, _, _ = _cached_sweep(active_df, tuple(float(x) for x in display_pcts), tuple(CRITERIA_TYPES))
        _flips = [float(v.split()[0]) for v in _sd["Smallest change that flips #1"] if v != "Robust"]
    except Exception:
        _flips = None
    if _flips is None:
        stab_html = ""
    else:
        if not _flips:
            st_lbl, st_fg, st_bg, st_bd = "Stable · winner never changes", "#047857", "#ECFDF5", "#A7F3D0"
        else:
            _m = min(_flips)
            if _m >= 15:
                st_lbl, st_fg, st_bg, st_bd = f"Stable · {_m:.0f} pts to flip", "#047857", "#ECFDF5", "#A7F3D0"
            elif _m >= 8:
                st_lbl, st_fg, st_bg, st_bd = f"Moderately sensitive · {_m:.0f} pts to flip", "#B45309", "#FFFBEB", "#FCD34D"
            else:
                st_lbl, st_fg, st_bg, st_bd = f"Fragile · only {_m:.0f} pts to flip", "#B91C1C", "#FEF2F2", "#FCA5A5"
        stab_html = (
            f"<div style='text-align:center;margin:8px 0 2px 0;'><span style='font-size:12px;font-weight:800;color:{st_fg};"
            f"background:{st_bg};border:1px solid {st_bd};border-radius:999px;padding:3px 12px;'>{st_lbl}</span></div>"
        )
    _ru_name = str(ranked_df.iloc[1]["Company"]) if len(ranked_df) > 1 else ""
    _lead_pts = max(0.0, winner_topsis - float(ranked_df.iloc[1]["TOPSIS_Score"])) if len(ranked_df) > 1 else 0.0

    # ---------------- Compact one-screen dashboard grid ----------------
    st.markdown(
        """
        <style>
        /* hero raised closer to top */
        .block-container{padding-top:0.15rem !important;margin-top:-1.45rem !important;}
        .st-key-hero{border:0 !important;
          border-radius:18px !important;box-shadow:0 4px 18px rgba(80,60,160,.06) !important;
          padding:10px 26px 11px 26px !important;margin-top:0 !important;margin-bottom:12px !important;overflow:visible !important;height:auto !important;min-height:0 !important;}
        .st-key-hero .page-head{min-height:0 !important;align-items:flex-start !important;}
        .st-key-hero .page-kicker{background:rgba(255,255,255,.82) !important;color:#5422B8 !important;border:1px solid #8B42E8 !important;
          font-size:11px !important;font-weight:750 !important;letter-spacing:.04em !important;padding:4px 12px !important;border-radius:999px !important;margin-bottom:5px !important;}
        .st-key-hero .page-title{font-size:36px !important;font-weight:850 !important;color:#1E1B4B !important;font-family:'Plus Jakarta Sans',sans-serif !important;margin-bottom:5px !important;}
        .st-key-hero .page-sub{font-size:13px !important;color:#3E3958 !important;white-space:normal !important;padding-bottom:2px !important;max-width:560px !important;}
        .st-key-hero .last-run{display:none !important;}
        .st-key-calc .stButton>button{min-height:38px !important;background:linear-gradient(90deg,#FB923C,#F97316) !important;
          border-radius:999px !important;box-shadow:0 8px 20px rgba(249,115,22,.30) !important;border:0 !important;}
        .st-key-calc .stButton>button p{color:#fff !important;font-size:16px !important;font-weight:600 !important;}
        /* KPI strip */
        .stApp .status-strip{margin:0 0 12px 0 !important;gap:16px !important;position:relative;}
        .stApp .status-cell,.stApp .status-cell:nth-child(n){padding:14px 20px !important;min-height:92px !important;border-radius:16px !important;
          border:1px solid #EEEAF5 !important;gap:16px !important;box-shadow:0 5px 16px rgba(60,40,140,.06) !important;}
        .stApp .status-cell:nth-child(1){border-bottom:4px solid #F97316 !important;}
        .stApp .status-cell:nth-child(2){border-bottom:4px solid #5B46F6 !important;}
        .stApp .status-cell:nth-child(3){border-bottom:4px solid #10B981 !important;}
        .stApp .status-cell:nth-child(4){border-bottom:4px solid #3B82F6 !important;}
        .stApp .status-cell .stat-icon{width:52px !important;height:52px !important;border-radius:50% !important;border:0 !important;}
        .stApp .status-cell .stat-icon svg{width:26px !important;height:26px !important;}
        .stApp .status-cell .stat-lbl{font-size:11.5px !important;color:#3D3480 !important;font-weight:800 !important;}
        .stApp .status-cell .stat-val{font-size:26px !important;color:#1E1B4B !important;font-weight:800 !important;}
        .stApp .status-cell .stat-val.good{color:#1E1B4B !important;}
        .stApp .status-cell .stat-sub{font-size:12px !important;color:#7A7690 !important;}
        .stApp .status-cell:nth-child(3) .stat-sub{color:#059669 !important;}
        .stApp [data-testid="stMain"] [data-testid="stVerticalBlock"]{gap:.7rem !important;}
        /* cards */
        .dc-card{background:#fff;border:1px solid #EEEAF5;border-radius:16px;padding:16px 20px;
          box-shadow:0 5px 18px rgba(60,40,140,.06);box-sizing:border-box;font-family:'Plus Jakarta Sans','Inter',sans-serif;}
        .dc-title{font-size:17px;font-weight:800;color:#1E1B4B;display:flex;align-items:center;gap:9px;}
        .dc-sub{font-size:12.5px;color:#7A7690;margin:2px 0 8px 0;}
        .st-key-dc_row1 [data-testid="stHorizontalBlock"],
        .st-key-dc_row2 [data-testid="stHorizontalBlock"]{gap:16px !important;align-items:flex-start !important;}
        .st-key-dc_row1 .dc-card{height:262px;overflow:hidden;}
        .st-key-dc_row2 .dc-card{height:222px;overflow:hidden;}
        .st-key-dc_row1,.st-key-dc_row2{margin:0 !important;}
        .st-key-dc_wts,.st-key-dc_rank{position:relative;}
        .st-key-dc_wts .st-key-dash_edit_weights,.st-key-dc_rank .st-key-dash_full_analysis{
          position:absolute;top:14px;right:18px;width:128px;z-index:3;}
        .st-key-dc_wts .st-key-dash_edit_weights button,.st-key-dc_rank .st-key-dash_full_analysis button{
          height:30px !important;min-height:30px !important;padding:0 12px !important;border-radius:999px !important;
          border:0 !important;background:#EEEAFE !important;box-shadow:none !important;}
        .st-key-dc_wts .st-key-dash_edit_weights button p,.st-key-dc_rank .st-key-dash_full_analysis button p{
          font-size:12.5px !important;font-weight:700 !important;color:#4C3BCF !important;margin:0 !important;line-height:1 !important;}
        /* KPI cards: top-right pill, soft colored wave, value-first layout */
        .stApp:has(.st-key-dc_row1) .status-cell { position: relative !important; overflow: hidden !important; }
        .stApp:has(.st-key-dc_row1) .status-cell > * { position: relative; z-index: 1; }
        .stApp:has(.st-key-dc_row1) .status-cell::after { content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 46%; z-index: 0; pointer-events: none;
          background: radial-gradient(110% 100% at 0% 125%, rgba(91,70,246,.16) 0%, rgba(91,70,246,0) 62%); }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(2)::after { background: radial-gradient(110% 100% at 0% 125%, rgba(14,165,233,.16) 0%, rgba(14,165,233,0) 62%); }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(3)::after { background: radial-gradient(110% 100% at 0% 125%, rgba(16,185,129,.16) 0%, rgba(16,185,129,0) 62%); }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(4)::after { background: radial-gradient(110% 100% at 0% 125%, rgba(249,115,22,.16) 0%, rgba(249,115,22,0) 62%); }
        .stApp:has(.st-key-dc_row1) .status-cell .kpi-badge { position: absolute !important; top: 12px; right: 14px; z-index: 2 !important;
          font-size: 11.5px; font-weight: 800; padding: 4px 11px; border-radius: 999px; line-height: 1.2; white-space: nowrap;
          background: #F1ECFF; color: #5B46F6; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(2) .kpi-badge { background: #E6F4FF; color: #0284C7; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(3) .kpi-badge { background: #E7F9F1; color: #059669; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(4) .kpi-badge { background: #FFF0E3; color: #EA580C; }
        .stApp:has(.st-key-dc_row1) .status-cell .kpi-badge.warn { background: #FEE2E2 !important; color: #B91C1C !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-val { line-height: 1.05 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-lbl { font-size: 13px !important; font-weight: 700 !important; color: #3D3480 !important; margin-top: 2px; }
        /* Match the reference: white cards, larger round icons, soft radius, no heavy colored bars */
        .stApp:has(.st-key-dc_row1) .status-cell, .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n) {
          background: #FFFFFF !important; border: 1px solid #EEEAF5 !important; border-bottom: 0 !important;
          box-shadow: 0 8px 22px rgba(60,40,140,.08) !important; border-radius: 22px !important;
          min-height: 118px !important; padding: 18px 22px !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-icon { width: 72px !important; height: 72px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-icon svg { width: 34px !important; height: 34px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-val { font-size: 30px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell.warn { background: #FFFFFF !important; }
        .stApp:has(.st-key-dc_row1) .status-cell.warn .stat-val { color: #1E1B4B !important; }
        /* ===== Reference canvas (1600px wide design) ===== */
        .stApp:has(.st-key-dc_row1) .st-key-hero { min-height: 180px !important; padding: 24px 36px !important; margin-bottom: 4px !important; }
        .stApp:has(.st-key-dc_row1) .status-strip { margin-top: -12px !important; margin-bottom: 10px !important; }
        .stApp:has(.st-key-dc_row1) .st-key-hero .page-title { font-size: 46px !important; }
        .stApp:has(.st-key-dc_row1) .st-key-hero .page-sub { font-size: 16px !important; max-width: 60% !important; }
        .stApp:has(.st-key-dc_row1) .st-key-hero .page-kicker { font-size: 13px !important; padding: 6px 16px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell, .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n) { min-height: 160px !important; padding: 16px 20px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-icon { width: 80px !important; height: 80px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-icon svg { width: 44px !important; height: 44px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-val { font-size: 52px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-lbl { font-size: 19px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-sub { font-size: 15px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .kpi-badge { font-size: 14px !important; padding: 5px 14px !important; top: 16px !important; right: 18px !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 .dc-card { height: 330px !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card { height: 240px !important; }
        .stApp:has(.st-key-dc_row1) .dc-title { font-size: 20px !important; }
        .stApp:has(.st-key-dc_row1) .dc-sub { font-size: 14px !important; }
        /* Alternatives card: same look as the reference (lavender truck circle, purple wave) */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-icon {
          background: #EFE9FF !important; border: 0 !important; box-shadow: none !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1)::after {
          height: 52% !important;
          background: radial-gradient(120% 110% at 0% 120%, rgba(109,74,224,.42) 0%, rgba(109,74,224,.12) 45%, rgba(109,74,224,0) 65%) !important;
        }
        /* Alternatives card: match the reference crop */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) {
          background: linear-gradient(170deg, #FFFFFF 0%, #FBF9FF 55%, #F1EBFF 100%) !important;
          border: 1px solid #E9E2F8 !important; border-radius: 22px !important;
          box-shadow: 0 10px 24px rgba(91,70,246,.12) !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-icon {
          width: 80px !important; height: 80px !important; border-radius: 50% !important;
          background: radial-gradient(circle at 50% 40%, #EFE8FF 0%, #E0D3FF 100%) !important; border: 0 !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1)::after {
          left: -6% !important; right: -6% !important; bottom: -22px !important; height: 74px !important;
          border-radius: 55% 45% 0 0 / 100% 100% 0 0 !important;
          background: linear-gradient(90deg, #6D3FD8 0%, #8F6BF0 60%, #B9A6F7 100%) !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-val { color: #1E1B4B !important; font-size: 52px !important; font-weight: 800 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-lbl { color: #1E1B4B !important; font-size: 19px !important; font-weight: 800 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-sub { color: #5B5670 !important; font-size: 15px !important; }
        /* Smallest KPI cards: final override */
        .stApp:has(.st-key-dc_row1) .status-cell, .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n) {
          min-height: 118px !important; padding: 12px 16px !important; border-radius: 16px !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-icon,
        .stApp:has(.st-key-dc_row1) .stApp .status-cell:nth-child(1) .stat-icon {
          width: 62px !important; height: 62px !important; min-width: 62px !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-icon svg { width: 30px !important; height: 30px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-val { font-size: 34px !important; line-height: 1 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-lbl { font-size: 14px !important; margin-top: 0 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-sub { font-size: 12px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell .kpi-badge { display: none !important; }
        /* Alternatives card fixes from the screenshot: smaller wave, title-case label, larger truck */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1)::after {
          height: 40px !important; bottom: -12px !important; left: -4% !important; right: -4% !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-lbl {
          text-transform: none !important; letter-spacing: 0 !important; font-size: 15px !important; font-weight: 800 !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell .stat-icon svg { width: 34px !important; height: 34px !important; }
        /* Bigger purple wave on the Alternatives card */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1)::after {
          height: 54px !important; bottom: -16px !important;
        }
        /* Alternatives card: label moves to the top-right, sub-text gets a readable color */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) > div:last-child { position: static !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-lbl {
          position: absolute !important; top: 16px !important; right: 20px !important; margin: 0 !important;
          text-align: right !important; font-size: 15px !important; font-weight: 800 !important; color: #1E1B4B !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-sub {
          color: #6D5FA8 !important; font-size: 14px !important; font-weight: 600 !important;
        }
        /* Alternatives card: label on top, number below, black sub-text (as in the screenshot) */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) > div:last-child {
          display: flex !important; flex-direction: column !important; align-items: flex-start !important; position: static !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-lbl {
          position: static !important; order: -1 !important; top: auto !important; right: auto !important;
          text-transform: uppercase !important; letter-spacing: .06em !important; font-size: 12px !important;
          font-weight: 800 !important; color: #1E1B4B !important; text-align: left !important; margin: 0 0 2px 0 !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-val { order: 0 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-sub {
          color: #000000 !important; font-size: 16px !important; font-weight: 500 !important; margin-top: 2px !important;
        }
        /* Alternatives: lift the truck circle so more of the purple wave shows */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-icon {
          transform: translateY(-14px) !important;
        }
        /* Alternatives label: a bit larger */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-lbl {
          font-size: 15px !important;
        }
        /* Zoom fixes: the page is scaled to 85%, so full-height containers must be taller to still fill the window */
        @media (min-width: 1100px) and (max-width: 1599px) {
          [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            height: calc(100vh / 0.85) !important; max-height: calc(100vh / 0.85) !important;
            overflow-y: auto !important; overflow-x: hidden !important;
          }
          [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
            min-height: calc(100vh / 0.85) !important; height: auto !important;
          }
        }
        /* Alternatives: keep the sub-text above the purple wave so it stays readable */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-sub {
          position: relative !important; top: -10px !important; z-index: 2 !important;
        }
        /* Alternatives: make the wave smaller and lift the sub-text clearly above it */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1)::after {
          height: 40px !important; bottom: -20px !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-sub {
          top: -16px !important;
        }
        /* Criteria / AHP-TOPSIS / Consistency cards: same look as Alternatives */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n+2) .stat-icon {
          width: 80px !important; height: 80px !important; border-radius: 50% !important; border: 0 !important;
          box-shadow: none !important; transform: translateY(-14px) !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n+2) .stat-icon svg { width: 34px !important; height: 34px !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n+2) .stat-val { font-size: 52px !important; font-weight: 800 !important; color: #1E1B4B !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n+2) > div:last-child {
          display: flex !important; flex-direction: column !important; align-items: flex-start !important; position: static !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n+2) .stat-lbl {
          position: static !important; text-transform: none !important; letter-spacing: 0 !important;
          font-size: 15px !important; font-weight: 800 !important; color: #1E1B4B !important; margin: 0 !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n+2) .stat-sub {
          color: #000000 !important; font-size: 14px !important; font-weight: 500 !important; margin-top: 2px !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(n+2)::after {
          left: -6% !important; right: -6% !important; bottom: -16px !important; height: 54px !important;
          border-radius: 55% 45% 0 0 / 100% 100% 0 0 !important;
        }
        /* Criteria: blue */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(2) .stat-icon { background: #E3F1FF !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(2)::after {
          background: linear-gradient(90deg, #1E6FD9 0%, #3B9CF5 60%, #8CC8FF 100%) !important;
        }
        /* AHP and TOPSIS: orange */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(4) .stat-icon { background: #FFE7D1 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(4)::after {
          background: linear-gradient(90deg, #E8600F 0%, #F7963F 60%, #FFC28A 100%) !important;
        }
        /* Consistency Ratio: green */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(3) .stat-icon { background: #DDF7EC !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(3)::after {
          background: linear-gradient(90deg, #0F9F72 0%, #2BC48F 60%, #9BE7C9 100%) !important;
        }
        /* Agree card: badge top-right, exactly as the reference */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(4) .kpi-badge {
          display: inline-block !important; position: absolute !important; top: 16px !important; right: 18px !important;
          z-index: 2 !important; font-size: 14px !important; font-weight: 800 !important; padding: 5px 14px !important;
          border-radius: 999px !important; line-height: 1.2 !important; white-space: nowrap !important;
          background: #FFF0E3 !important; color: #EA580C !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(4) .kpi-badge.warn {
          background: #FEE2E2 !important; color: #B91C1C !important;
        }
        /* Consistency card: green badge top-right, exactly as the reference */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(3) .kpi-badge {
          display: inline-block !important; position: absolute !important; top: 16px !important; right: 18px !important;
          z-index: 2 !important; font-size: 14px !important; font-weight: 800 !important; padding: 5px 14px !important;
          border-radius: 999px !important; line-height: 1.2 !important; white-space: nowrap !important;
          background: #E7F9F1 !important; color: #059669 !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(3) .kpi-badge.warn {
          background: #FEE2E2 !important; color: #B91C1C !important;
        }
        /* Criteria card: blue badge top-right, exactly as the reference */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(2) .kpi-badge {
          display: inline-block !important; position: absolute !important; top: 16px !important; right: 18px !important;
          z-index: 2 !important; font-size: 14px !important; font-weight: 800 !important; padding: 5px 14px !important;
          border-radius: 999px !important; line-height: 1.2 !important; white-space: nowrap !important;
          background: #E6F4FF !important; color: #0284C7 !important;
        }
        /* Recommended Supplier card: exactly as the reference */
        .stApp:has(.st-key-dc_row1) .dc-win {
          background: linear-gradient(180deg, #FFFBF1 0%, #FFF1D6 100%) !important;
          border: 1.5px solid #F5B866 !important; border-radius: 18px !important;
          box-shadow: 0 8px 20px rgba(245,158,11,.14) !important; gap: 10px !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-win .rib {
          font-size: 15px !important; font-weight: 800 !important; color: #3B2A00 !important; line-height: 1.15 !important;
          background: linear-gradient(180deg, #FFE08A 0%, #F9BE3A 100%) !important;
          padding: 9px 22px !important; border-radius: 6px !important; width: 78% !important; box-sizing: border-box !important;
          box-shadow: 0 3px 8px rgba(217,119,6,.22) !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-win .nm {
          background: none !important; color: #1E1B4B !important; font-size: 22px !important; font-weight: 800 !important;
          padding: 0 !important; max-width: 100% !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-win .sc-pill {
          display: inline-flex !important; align-items: center !important; gap: 6px !important;
          background: #FFF3DB !important; border: 1px solid #F8D08A !important; border-radius: 999px !important;
          padding: 5px 14px !important; font-size: 16px !important; font-weight: 700 !important; color: #1E1B4B !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-win .sc b { color: #E8600F !important; font-size: 19px !important; }
        .stApp:has(.st-key-dc_row1) .dc-win .meta { font-size: 13px !important; color: #6B6478 !important; }
        /* Pull the bottom row (Criteria weights / Final ranking / Recommended) up into the empty space */
        .stApp:has(.st-key-dc_row1) .status-strip { margin-bottom: 0 !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 { margin-top: -22px !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 { margin-top: 0 !important; }
        /* One wave for every KPI card: same size, position and curve (colors stay per card) */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(-n+4)::after {
          left: -6% !important; right: -6% !important; bottom: -16px !important; height: 54px !important;
          border-radius: 55% 45% 0 0 / 100% 100% 0 0 !important;
        }
        /* Same text sizes in all four KPI cards */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(-n+4) .stat-val { font-size: 52px !important; line-height: 1.05 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(-n+4) .stat-lbl { font-size: 17px !important; font-weight: 800 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(-n+4) .stat-sub { font-size: 15px !important; font-weight: 500 !important; }
        /* Alternatives text: same layout as the other KPI cards (number, then name, then detail) */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-val { order: 0 !important; }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-lbl {
          order: 1 !important; position: static !important; top: auto !important; right: auto !important;
          text-transform: none !important; letter-spacing: 0 !important; text-align: left !important;
          font-size: 17px !important; font-weight: 800 !important; color: #1E1B4B !important; margin: 0 !important;
        }
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-sub { order: 2 !important; }
        /* Key insights: a bit smaller and less cramped */
        .stApp:has(.st-key-dc_row1) .dc-ins-head { font-size: 16px !important; margin-bottom: 4px !important; padding-bottom: 6px !important; }
        .stApp:has(.st-key-dc_row1) .dc-ins-head svg { width: 18px !important; height: 18px !important; }
        .stApp:has(.st-key-dc_row1) .dc-ins { font-size: 12.5px !important; margin-top: 10px !important; gap: 9px !important; line-height: 1.4 !important; }
        .stApp:has(.st-key-dc_row1) .dc-ins i { width: 18px !important; height: 18px !important; font-size: 10px !important; flex-shrink: 0 !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card:has(.dc-ins-head) { padding: 14px 16px !important; }
        /* Key insights card itself: shorter box */
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card:has(.dc-ins-head) { height: 240px !important; }
        /* Key insights: nicer look (soft card, tinted rows, green check badges) */
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card:has(.dc-ins-head) {
          background: linear-gradient(180deg, #FFFFFF 0%, #FAF8FF 100%) !important;
          border: 1px solid #E9E2F8 !important; border-radius: 18px !important;
          box-shadow: 0 8px 22px rgba(91,70,246,.08) !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-ins-head {
          font-size: 17px !important; font-weight: 800 !important; color: #1E1B4B !important;
          border-bottom: 0 !important; padding-bottom: 2px !important; margin-bottom: 2px !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-ins {
          background: #FFFFFF !important; border: 1px solid #EEE9F8 !important; border-radius: 12px !important;
          padding: 9px 12px !important; margin-top: 9px !important; align-items: center !important;
          font-size: 13px !important; font-weight: 600 !important; color: #1E1B4B !important;
          box-shadow: 0 2px 6px rgba(15,23,42,.04) !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-ins i {
          width: 22px !important; height: 22px !important; font-size: 11px !important;
          background: linear-gradient(135deg, #34D399 0%, #10B981 100%) !important;
          box-shadow: 0 3px 8px rgba(16,185,129,.30) !important;
        }
        /* Comparison Analysis: legend moves to the top-right, on the same row as the title */
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card:has(.dc-lg) { position: relative !important; }
        .stApp:has(.st-key-dc_row1) .dc-lg {
          position: absolute !important; top: 18px !important; right: 20px !important; margin: 0 !important; gap: 14px !important;
        }
        /* Criteria weights: same height as Final ranking, so the donut and legend are not cut */
        .stApp:has(.st-key-dc_row1) .st-key-dc_wts .dc-card { height: 330px !important; }
        .stApp:has(.st-key-dc_row1) .dc-donut-wrap { padding-top: 0 !important; margin-top: -6px !important; }
        /* Whole top-row of the bottom section: same height for all three cards */
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 .dc-card { height: 330px !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
        /* Criteria weights and Final ranking: same box height, stretched by their row */
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 [data-testid="stColumn"] > div { height: 100% !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_wts,
        .stApp:has(.st-key-dc_row1) .st-key-dc_rank { height: 100% !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_wts .dc-card,
        .stApp:has(.st-key-dc_row1) .st-key-dc_rank .dc-card {
          height: 100% !important; min-height: 330px !important; box-sizing: border-box !important; overflow: visible !important;
        }
        /* Stop the bottom row from being clipped: both cards at 330px, no inner clipping */
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 [data-testid="stElementContainer"],
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 [data-testid="stVerticalBlock"],
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 [data-testid="stColumn"],
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 [data-testid="stMarkdownContainer"] { overflow: visible !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_wts,
        .stApp:has(.st-key-dc_row1) .st-key-dc_rank { height: auto !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_wts .dc-card,
        .stApp:has(.st-key-dc_row1) .st-key-dc_rank .dc-card {
          height: 330px !important; min-height: 330px !important; max-height: 330px !important;
          box-sizing: border-box !important; overflow: visible !important;
        }
        /* Shorter bottom row and a visible gap between the KPI cards and the bottom row */
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 { margin-top: -22px !important; }
        .stApp:has(.st-key-dc_row1) .st-key-dc_wts .dc-card,
        .stApp:has(.st-key-dc_row1) .st-key-dc_rank .dc-card,
        .stApp:has(.st-key-dc_row1) .st-key-dc_row1 .dc-card.dc-win {
          height: 300px !important; min-height: 300px !important; max-height: 300px !important;
        }
        /* Keep the hero subtitle out of the ship picture (the faded line sitting on the image) */
        .stApp:has(.st-key-dc_row1) .st-key-hero .page-sub {
          max-width: 60% !important; display: -webkit-box !important; -webkit-box-orient: vertical !important;
          -webkit-line-clamp: 2 !important; overflow: hidden !important;
        }
        /* Alternatives: detail text sits lower, like the other KPI cards */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(1) .stat-sub { top: 0 !important; margin-top: 6px !important; }
        /* Big value text (Agree, 5, 0.03, 4) a bit smaller, same in all four cards */
        .stApp:has(.st-key-dc_row1) .status-cell:nth-child(-n+4) .stat-val { font-size: 42px !important; }
        /* Take height from Criteria weights and leave a small gap above Comparison Analysis */
        .stApp:has(.st-key-dc_row1) .st-key-dc_wts .dc-card {
          height: 280px !important; min-height: 280px !important; max-height: 280px !important;
        }
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 { margin-top: 14px !important; }
        /* Final ranking: same height as Criteria weights */
        .stApp:has(.st-key-dc_row1) .st-key-dc_rank .dc-card {
          height: 280px !important; min-height: 280px !important; max-height: 280px !important;
        }
        /* Recommended Supplier: same height as Criteria weights and Final ranking */
        .stApp:has(.st-key-dc_row1) .dc-win {
          height: 280px !important; min-height: 280px !important; max-height: 280px !important;
        }
        /* Recommended Supplier: a bit smaller box and trophy */
        .stApp:has(.st-key-dc_row1) .dc-win {
          height: 255px !important; min-height: 255px !important; max-height: 255px !important;
        }
                /* Recommended Supplier: shrink the whole card a bit (width and height), centered in its column */
        .stApp:has(.st-key-dc_row1) .dc-win {
          width: 104% !important; margin: 0 0 0 -2% !important;
          box-sizing: border-box !important;
          height: 280px !important; min-height: 280px !important; max-height: 280px !important;
          gap: 6px !important; padding: 12px 14px !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-win > div:first-child svg { width: 78px !important; height: auto !important; }
        .stApp:has(.st-key-dc_row1) .dc-win .sc-pill svg { width: 20px !important; height: 20px !important; }
        .stApp:has(.st-key-dc_row1) .dc-win .nm { font-size: 20px !important; }
        /* Recommended Supplier: rebuilt to match the reference (folded gold ribbon, laurel trophy, star score pill) */
        .stApp:has(.st-key-dc_row1) .dc-win {
          background: linear-gradient(180deg, #FFFBF2 0%, #FFF0D2 100%) !important;
          border: 1.5px solid #F2B45A !important; border-radius: 18px !important;
          box-shadow: 0 10px 24px rgba(245,158,11,.16) !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-win .rib {
          position: relative !important; width: 76% !important; box-sizing: border-box !important;
          font-size: 14px !important; font-weight: 800 !important; line-height: 1.2 !important; color: #2E1F00 !important;
          background: linear-gradient(180deg, #FFE28F 0%, #F8B92E 100%) !important;
          padding: 8px 18px !important; border-radius: 4px !important;
          box-shadow: 0 4px 10px rgba(217,119,6,.25) !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-win .rib::before,
        .stApp:has(.st-key-dc_row1) .dc-win .rib::after {
          content: ""; position: absolute; top: 4px; bottom: 4px; width: 10px; background: #D98A12; z-index: -1;
        }
        .stApp:has(.st-key-dc_row1) .dc-win .rib::before { left: -7px; border-radius: 3px 0 0 3px; }
        .stApp:has(.st-key-dc_row1) .dc-win .rib::after { right: -7px; border-radius: 0 3px 3px 0; }
        .stApp:has(.st-key-dc_row1) .dc-win .nm { color: #1E1B4B !important; font-size: 20px !important; font-weight: 800 !important; }
        .stApp:has(.st-key-dc_row1) .dc-win .sc-pill {
          background: #FFFFFF !important; border: 1.5px solid #F2C27A !important; border-radius: 999px !important;
          padding: 6px 16px !important; box-shadow: 0 2px 6px rgba(217,119,6,.12) !important;
        }
        .stApp:has(.st-key-dc_row1) .dc-win .meta { color: #2B2B2B !important; font-size: 12.5px !important; }
        /* Hero text in white, with a soft dark fade on the left so white stays readable (picture stays visible on the right) */
        .stApp:has(.st-key-dc_row1) .st-key-hero::before {
          content: ""; position: absolute; inset: 0; z-index: 0; pointer-events: none;
          background: linear-gradient(90deg, rgba(64,36,120,.92) 0%, rgba(64,36,120,.78) 42%, rgba(64,36,120,0) 72%);
        }
        .stApp:has(.st-key-dc_row1) .st-key-hero .page-head { position: relative !important; z-index: 1 !important; }
        .stApp:has(.st-key-dc_row1) .st-key-hero .page-title,
        .stApp:has(.st-key-dc_row1) .st-key-hero .page-sub { color: #FFFFFF !important; }
        .stApp:has(.st-key-dc_row1) .st-key-hero .page-kicker { color: #FFFFFF !important; border-color: rgba(255,255,255,.7) !important; background: rgba(255,255,255,.14) !important; }
        /* Key insights: no panels behind the text, it sits directly on the picture */
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins {
          background: transparent !important; border: 0 !important; box-shadow: none !important;
          backdrop-filter: none !important; -webkit-backdrop-filter: none !important;
        }
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins-head {
          background: transparent !important; border-radius: 0 !important; box-shadow: none !important;
          display: block !important; padding: 0 0 2px 0 !important; margin-bottom: 2px !important;
        }
        /* Key insights text in white, with a soft dark shadow so it stays readable over the picture */
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins-head,
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins,
        .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins span {
          color: #000000 !important;
          text-shadow: 0 0 6px rgba(255,255,255,0.7) !important;
        }
        /* donut */
        .dc-donut-wrap{display:flex;align-items:center;gap:30px;padding:4px 0 0 12px;}
        .dc-donut{width:178px;height:178px;border-radius:50%;flex-shrink:0;position:relative;}
        .dc-donut .dc-hole{position:absolute;inset:33px;background:#fff;border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;}.dc-donut .dc-hole b{font-weight:800;font-size:24px;color:#1E1B4B;line-height:1.1;}.dc-donut .dc-hole span{font-size:15px;font-weight:800;color:#000000;margin-top:2px;max-width:88px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
        .dc-legend{flex:1;min-width:0;display:flex;flex-direction:column;gap:10px;padding-right:6px;}
        .dc-leg-row{display:flex;align-items:center;gap:10px;font-size:15px;color:#1E1B4B;}
        .dc-dot{width:14px;height:14px;border-radius:50%;flex-shrink:0;}
        .dc-leg-row .n{flex:1;white-space:nowrap;}
        .dc-leg-row .v{font-weight:800;font-variant-numeric:tabular-nums;}
        /* ranking */
        .dc-rk{display:grid;grid-template-columns:34px 1fr 70px;align-items:center;gap:12px;padding:7px 0;border-top:1px solid #F1EFF6;}
        .dc-rk.first{border-top:1px solid #EEEAF5;margin-top:6px;}
        .dc-rk .num{width:34px;height:34px;border-radius:50%;background:#EEF0FD;color:#4F46E5;font-size:13px;font-weight:800;
          display:flex;align-items:center;justify-content:center;}
        .dc-rk .num.t1{background:#FCE7A8;color:#B45309;}
        .dc-rk .nm{font-size:16px;font-weight:800;color:#1E1B4B;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
        .dc-rk .sc{font-size:15px;font-weight:800;text-align:center;border-radius:10px;padding:5px 0;background:#DDF7EA;color:#059669;}
        .dc-rk .sc.o{background:#E8EEFF;color:#3B4FD0;}
        /* winner */
        .dc-win{background:linear-gradient(180deg,#FFF7EC 0%,#FFF1DF 100%) !important;border:1.5px solid #F6B766 !important;text-align:center;
          display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;}
        .dc-win .rib{font-size:14px;font-weight:800;color:#6B3F00;background:#FBC93D;padding:4px 18px;border-radius:5px;}
        .dc-win .nm{font-size:28px;font-weight:800;color:#fff;background:linear-gradient(90deg,#5B2FD4,#6D3BE0);
          padding:8px 22px;border-radius:14px;max-width:100%;box-sizing:border-box;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
        .dc-win .sc{font-size:16px;font-weight:800;color:#1E1B4B;}
        .dc-win .sc b{color:#F97316;font-size:21px;}
        .dc-win .meta{font-size:12px;color:#7A7690;}
        /* comparison chart */
        .dc-lg{display:flex;gap:16px;font-size:12.5px;color:#1E1B4B;margin:0 0 4px 2px;}
        .dc-lg i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px;}
        .dc-plotwrap{position:relative;margin:8px 0 0 38px;height:112px;}
        .dc-grid{position:absolute;left:0;right:0;height:0;border-top:1px solid #EEEAF5;}
        .dc-grid span{position:absolute;left:-38px;top:-8px;width:30px;text-align:right;font-size:11.5px;color:#4B4766;}
        .dc-grid.base{border-top:1px solid #CFCADB;}
        .dc-bars{position:absolute;inset:0;display:flex;align-items:flex-end;justify-content:space-around;}
        .dc-grp{flex:1;display:flex;justify-content:center;align-items:flex-end;height:100%;}
        .dc-pair{display:flex;align-items:flex-end;gap:4px;height:100%;}
        .dc-b{width:54px;border-radius:7px 7px 0 0;position:relative;}
        .dc-b span{position:absolute;top:-17px;left:50%;transform:translateX(-50%);font-size:12.5px;font-weight:700;color:#1E1B4B;}
        .dc-b.a{background:linear-gradient(180deg,#9F86F7,#7C5CF2);}
        .dc-b.t{background:linear-gradient(180deg,#FDBA4D,#F97316);}
        .dc-xl{display:flex;margin:6px 0 0 38px;}
        .dc-xl div{flex:1;text-align:center;font-size:13px;font-weight:700;color:#1E1B4B;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
        /* insights */
        .dc-ins-head{border-bottom:1px solid #F1EFF6;padding-bottom:10px;margin-bottom:6px;}
        .dc-ins{display:flex;gap:12px;align-items:flex-start;font-size:13px;color:#1E1B4B;line-height:1.35;margin-top:14px;}
        .dc-ins i{flex-shrink:0;width:22px;height:22px;border-radius:50%;background:#10B981;color:#fff;font-size:12px;
          font-style:normal;display:flex;align-items:center;justify-content:center;}
        /* Raise the KPI cards (Alternatives / Criteria / CR / AHP-TOPSIS) and the row below. */
        .st-key-hero { margin-bottom: 2px !important; }
        .status-strip { margin-top: -16px !important; position: relative !important; top: -12px !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if hero_bg_uri:
        st.markdown(hero_bg_css, unsafe_allow_html=True)

    _pal = ["#7C5CF2", "#F59E0B", "#3B9CF5", "#10B981", "#A78BFA", "#EC4899", "#64748B"]
    _pcts = [float(v) for v in display_pcts]
    _tot = max(sum(_pcts), 1e-9)
    _acc, _stops = 0.0, []
    for _i, _p in enumerate(_pcts):
        _a0, _a1 = _acc / _tot * 100, (_acc + _p) / _tot * 100
        _stops.append(f"{_pal[_i % len(_pal)]} {_a0:.2f}% {_a1:.2f}%")
        _acc += _p
    donut_css = f"conic-gradient({', '.join(_stops)})"
    legend_html = "".join(
        f"<div class='dc-leg-row'><span class='dc-dot' style='background:{_pal[i % len(_pal)]};'></span>"
        f"<span class='n'>{esc(CRITERIA_SHORT[i])}</span><span class='v'>{_pcts[i]:.0f}%</span></div>"
        for i in range(len(CRITERIA))
    )

    _top_i = max(range(len(_pcts)), key=lambda k: _pcts[k]) if _pcts else 0
    _top_pct = _pcts[_top_i] if _pcts else 0.0
    _top_name = CRITERIA_SHORT[_top_i] if _pcts else ''
    rank_rows = []
    for _, r_row in ranked_df.iterrows():
        rk = int(r_row["Display_Rank"])
        cls_first = " first" if rk == 1 else ""
        _rk_bg = {1: "#FACC15", 2: "#60A5FA", 3: "#FB923C"}.get(rk, "#DDD6FE")
        rank_rows.append(
            f"<div class='dc-rk{cls_first}'><div class='num' style='background:{_rk_bg};color:#1E1B4B;'>{rk}</div>"
            f"<div class='nm'>{esc(str(r_row['Company']))}</div>"
            f"<div class='sc{'' if rk <= 2 else ' o'}'>{float(r_row['TOPSIS_Score']):.2f}</div></div>"
        )

    _mx = max(float(ranked_df["AHP_Score"].max()), float(ranked_df["TOPSIS_Score"].max()), 1e-9)
    _ymax = max(0.2, float(np.ceil(_mx / 0.2 - 1e-9) * 0.2))
    grid_html = "".join(
        f"<div class='dc-grid{' base' if k == 0 else ''}' style='bottom:{k / 4 * 100:.1f}%;'><span>{_ymax * k / 4:.1f}</span></div>"
        for k in range(5)
    )
    bar_groups, bar_labels = [], []
    for _, r_row in ranked_df.iterrows():
        ha = float(r_row["AHP_Score"]) / _ymax * 100
        ht = float(r_row["TOPSIS_Score"]) / _ymax * 100
        bar_groups.append(
            "<div class='dc-grp'><div class='dc-pair'>"
            f"<div class='dc-b a' style='height:{ha:.1f}%;'><span>{float(r_row['AHP_Score']):.2f}</span></div>"
            f"<div class='dc-b t' style='height:{ht:.1f}%;'><span>{float(r_row['TOPSIS_Score']):.2f}</span></div>"
            "</div></div>"
        )
        bar_labels.append(f"<div title='{esc(str(r_row['Company']))}'>{esc(str(r_row['Company']))}</div>")

    _top2 = sorted(range(len(_pcts)), key=lambda k: -_pcts[k])[:2]
    _top2_sum = sum(_pcts[k] for k in _top2) / _tot * 100
    _ru_name = str(ranked_df.iloc[1]["Company"]) if len(ranked_df) > 1 else ""
    _lead_pts = max(0.0, winner_topsis - float(ranked_df.iloc[1]["TOPSIS_Score"])) if len(ranked_df) > 1 else 0.0
    ins_1 = (
        f"{esc(winner_company)} ranks first in both AHP and TOPSIS."
        if methods_agreed else
        f"AHP favours {esc(ahp_top1)} while TOPSIS favours {esc(topsis_top1)}."
    )
    ins_2 = (
        f"Main criteria: {esc(CRITERIA_SHORT[_top2[0]])} and {esc(CRITERIA_SHORT[_top2[1]])} "
        f"({_top2_sum:.1f}% combined)."
    )
    ins_3 = f"{esc(winner_company)} leads {esc(_ru_name)} by {_lead_pts:.2f} closeness points." if _ru_name else ""

    _ic_bars = (
        "<svg width='22' height='22' viewBox='0 0 24 24'>"
        "<path d='M12 12L12 3A9 9 0 0 1 20.36 7.5Z' fill='#7C5CF2'/>"
        "<path d='M12 12L20.36 7.5A9 9 0 0 1 12 21Z' fill='#3B9CF5'/>"
        "<path d='M12 12L12 21A9 9 0 0 1 3.64 7.5Z' fill='#F97316'/>"
        "<path d='M12 12L3.64 7.5A9 9 0 0 1 12 3Z' fill='#10B981'/>"
        "</svg>"
    )
    _ic_scale = ("<svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='#6D4AE0' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
                 "<path d='M12 3v18M6 21h12M5 7h14M5 7l-3 7a3 3 0 0 0 6 0L5 7zM19 7l-3 7a3 3 0 0 0 6 0l-3-7z'/></svg>")
    KEY_ART_B64 = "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"
    _ic_bulb = ("<img src='data:image/jpeg;base64," + KEY_ART_B64 + "' alt='Key insights' style='width:34px;height:34px;border-radius:10px;object-fit:cover;flex-shrink:0;'/>")

    WINNER_ART_B64 = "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"
    row1 = st.container(key="dc_row1")
    c_w, c_r, c_win = row1.columns([1.25, 1.0, 0.9])
    # Criteria card: small icon button (top-right) switches between the AHP weights
    # and the TOPSIS share of each criterion; the caption under the title changes with it.
    if "dash_crit_src" not in st.session_state:
        st.session_state["dash_crit_src"] = "AHP"

    def _toggle_crit_src():
        st.session_state["dash_crit_src"] = "TOPSIS" if st.session_state["dash_crit_src"] == "AHP" else "AHP"

    def _donut_parts(_vals):
        _vals = [float(v) for v in _vals]
        _tt = max(sum(_vals), 1e-9)
        _ac, _st = 0.0, []
        for _i, _v in enumerate(_vals):
            _a0, _a1 = _ac / _tt * 100, (_ac + _v) / _tt * 100
            _st.append(f"{_pal[_i % len(_pal)]} {_a0:.2f}% {_a1:.2f}%")
            _ac += _v
        _css = f"conic-gradient({', '.join(_st)})"
        _leg = "".join(
            f"<div class='dc-leg-row'><span class='dc-dot' style='background:{_pal[i % len(_pal)]};'></span>"
            f"<span class='n'>{esc(CRITERIA_SHORT[i])}</span><span class='v'>{_vals[i]:.0f}%</span></div>"
            for i in range(len(CRITERIA))
        )
        _ti = max(range(len(_vals)), key=lambda k: _vals[k]) if _vals else 0
        return _css, _leg, (_vals[_ti] if _vals else 0.0), (CRITERIA_SHORT[_ti] if _vals else "")

    _wm = np.abs(np.asarray(res["topsis_details"]["Weighted_Matrix"], dtype=float))
    _tcs = _wm.sum(axis=0)
    _tcs_pcts = (_tcs / max(float(_tcs.sum()), 1e-9) * 100).tolist()
    _t_css, _t_leg, _t_top, _t_name = _donut_parts(_tcs_pcts)

    _csrc = st.session_state["dash_crit_src"]
    if _csrc == "AHP":
        _c_css, _c_leg, _c_top, _c_name = donut_css, legend_html, _top_pct, _top_name
        _c_sub_txt = "Relative importance of each criterion"
    else:
        _c_css, _c_leg, _c_top, _c_name = _t_css, _t_leg, _t_top, _t_name
        _c_sub_txt = "Share of each criterion in the TOPSIS score"

    st.markdown(
        """
        <style>
        .st-key-dc_wts { position: relative !important; }
        .st-key-dash_crit_swap { position: absolute !important; top: 14px !important; right: 14px !important; width: auto !important; margin: 0 !important; z-index: 5 !important; }
        .st-key-dash_crit_swap button { width: 30px !important; min-width: 30px !important; height: 30px !important; min-height: 30px !important; padding: 0 !important; border-radius: 8px !important; background: #F5F3FF !important; border: 1px solid #D9CCFA !important; color: #5B21B6 !important; font-size: 15px !important; font-weight: 800 !important; box-shadow: none !important; }
        .st-key-dash_crit_swap button:hover { background: #EDE9FE !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with c_w, st.container(key="dc_wts"):
        st.markdown(
            f"<div class='dc-card'><div class='dc-title'>{_ic_bars}Criteria weights</div>"
            f"<div class='dc-sub'>{_c_sub_txt} <span style='color:#000000;font-weight:700;font-size:15px;'>(From {_csrc})</span></div>"
            f"<div class='dc-donut-wrap'><div class='dc-donut' style='background:{_c_css};'><div class='dc-hole'><b>{_c_top:.0f}%</b><span title='{esc(_c_name)}'>{esc(_c_name)}</span></div></div>"
            f"<div class='dc-legend'>{_c_leg}</div></div></div>",
            unsafe_allow_html=True,
        )
        st.button("\u21C4", key="dash_crit_swap", on_click=_toggle_crit_src, help="Switch: AHP / TOPSIS")
        if st.button("View details \u2192", key="dash_edit_weights", use_container_width=True):
            st.session_state["active_page"] = "weights"
            st.rerun()
    # Final ranking card: small icon button (top-right of the card) switches the
    # ranking between TOPSIS and AHP, and the caption under the title changes with it.
    if "dash_rank_src" not in st.session_state:
        st.session_state["dash_rank_src"] = "TOPSIS"

    def _toggle_rank_src():
        st.session_state["dash_rank_src"] = "AHP" if st.session_state["dash_rank_src"] == "TOPSIS" else "TOPSIS"

    _ahp_rows = []
    for _, r_row in ranked_df.sort_values(["AHP_Rank", "Company"]).iterrows():
        rk = int(r_row["AHP_Rank"])
        cls_first = " first" if rk == 1 else ""
        _rk_bg = {1: "#FACC15", 2: "#60A5FA", 3: "#FB923C"}.get(rk, "#DDD6FE")
        _ahp_rows.append(
            f"<div class='dc-rk{cls_first}'><div class='num' style='background:{_rk_bg};color:#1E1B4B;'>{rk}</div>"
            f"<div class='nm'>{esc(str(r_row['Company']))}</div>"
            f"<div class='sc{'' if rk <= 2 else ' o'}'>{float(r_row['AHP_Score']):.2f}</div></div>"
        )

    _src = st.session_state["dash_rank_src"]
    if _src == "TOPSIS":
        _rank_sub_txt = "Ordered by closeness score"
        _rank_body = "".join(rank_rows)
    else:
        _rank_sub_txt = "Ordered by priority weight"
        _rank_body = "".join(_ahp_rows)

    st.markdown(
        """
        <style>
        .st-key-dc_rank { position: relative !important; }
        .st-key-dash_rank_swap { position: absolute !important; top: 14px !important; right: 14px !important; width: auto !important; margin: 0 !important; z-index: 5 !important; }
        .st-key-dash_rank_swap button { width: 30px !important; min-width: 30px !important; height: 30px !important; min-height: 30px !important; padding: 0 !important; border-radius: 8px !important; background: #F5F3FF !important; border: 1px solid #D9CCFA !important; color: #5B21B6 !important; font-size: 15px !important; font-weight: 800 !important; box-shadow: none !important; }
        .st-key-dash_rank_swap button:hover { background: #EDE9FE !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with c_r, st.container(key="dc_rank"):
        st.markdown(
            f"<div class='dc-card'><div class='dc-title'>{icon('winner_cup', color='#F59E0B', size=22)}Final ranking</div>"
            f"<div class='dc-sub'>{_rank_sub_txt} <span style='color:#000000;font-weight:700;font-size:15px;'>(From {_src})</span></div>" + _rank_body + "</div>",
            unsafe_allow_html=True,
        )
        st.button("\u21C4", key="dash_rank_swap", on_click=_toggle_rank_src, help="Switch ranking: TOPSIS / AHP")
        if st.button("View analysis \u2192", key="dash_full_analysis", use_container_width=True):
            st.session_state["active_page"] = "results"
            st.rerun()
    with c_win:
        st.markdown(
            "<div class='dc-card dc-win'>"
            f"<div class='win-art'><img src='data:image/jpeg;base64,{WINNER_ART_B64}' alt='Recommended Supplier' style='width:100%;max-width:215px;display:block;margin:0 auto;'/></div>"
            f"<div class='nm' title='{esc(winner_company)}'>{esc(winner_company)}</div>"
            f"<div class='sc'><span class='sc-pill'>{icon('star_badge', color='#F59E0B', size=20)}<span>Score: <b>{winner_topsis:.2f}</b></span></span></div>"
            f"<div class='meta'>Runner-up: {esc(_ru_name) or '–'}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    row2 = st.container(key="dc_row2")
    c_cmp, c_ins = row2.columns([2.2, 1.3])
    with c_cmp:
        st.markdown(
            f"<div class='dc-card'><div class='dc-title'><svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke-linecap='round'><rect x='3' y='12' width='4' height='8' rx='1' fill='#5B8DEF'/><rect x='10' y='7' width='4' height='13' rx='1' fill='#7C5CF2'/><rect x='17' y='3' width='4' height='17' rx='1' fill='#F59E0B'/></svg>Comparison Analysis</div>"
            "<div class='dc-lg'><span><i style='background:#7C5CF2;'></i>AHP Scores</span>"
            "<span><i style='background:#F59E0B;'></i>TOPSIS Scores</span></div>"
            f"<div class='dc-plotwrap'>{grid_html}<div class='dc-bars'>{''.join(bar_groups)}</div></div>"
            f"<div class='dc-xl'>{''.join(bar_labels)}</div></div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        f"<style>.stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins{{background:linear-gradient(rgba(255,255,255,0.10),rgba(255,255,255,0.10)),url('data:image/jpeg;base64,{KEY_ART_B64}') center/cover no-repeat !important;}}</style>",
        unsafe_allow_html=True,
    )
    with c_ins:
        st.markdown(
            f"<div class='dc-card keyins'><div class='dc-title dc-ins-head'><svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#F59E0B' stroke-width='2' stroke-linecap='round' stroke-linejoin='round' style='flex-shrink:0;'><path d='M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.8.8 1 1.5 1 2.5h6c0-1 .2-1.7 1-2.5A6 6 0 0 0 12 3z' fill='#FDE68A'/></svg><span style='margin-left:8px;'>Key insights</span></div>"
            f"<div class='dc-ins'><i>✓</i><span>{ins_1}</span></div>"
            f"<div class='dc-ins'><i>✓</i><span>{ins_2}</span></div>"
            + (f"<div class='dc-ins'><i>✓</i><span>{ins_3}</span></div>" if ins_3 else "")
            + "</div>",
            unsafe_allow_html=True,
        )

# =====================================================================
# VIEW 2: COMPANY DATA (SINGLE TABLE WITH EDIT ICON + CSV & EXCEL IMPORT)
# =====================================================================

elif current_page == "data":

    def _sync_org_name():
        st.session_state["org_name"] = st.session_state.get("inp_org_name", st.session_state["org_name"])

    is_editing = st.session_state["edit_table_mode"]
    status_html = (
        "<span style='background:#F3EFFF;color:#6543B8;border:1px solid #D9CCFA;padding:3px 10px;border-radius:999px;font-size:11px;font-weight:700;'>✏ Editing enabled</span>"
        if is_editing
        else f"<span><i>●</i> {esc(st.session_state['saved_status'])}</span>"
    )
    btn_icon = ":material/check:" if is_editing else ":material/edit:"
    btn_key = "btn_toggle_edit_mode_done" if is_editing else "btn_toggle_edit_mode_edit"

    with st.container(border=True):
        hc_title, hc_dl, hc_csv, hc_imp, hc_reset, hc_edit = st.columns([3.0, 1.6, 1.35, 1.35, 1.05, 1.15], vertical_alignment="center")
        with hc_title:
            st.markdown(
                "<div class='ttl-wrap'><div><div class='sec-title'>Shipping partners</div>"
                f"<div class='sec-saved'>{status_html}</div></div></div>",
                unsafe_allow_html=True,
            )
        with hc_imp:
            with st.popover(
                ":material/upload: Import data",
                use_container_width=True,
                key="import_data_popover",
                on_change="rerun",
            ):
                st.markdown("**Import company data**")
                st.caption("Upload a CSV or Excel file, review the preview, then confirm the import.")
                up_file = st.file_uploader(
                    "Choose a file",
                    type=["csv", "xlsx", "xls"],
                    key="file_uploader_data_popover",
                    help="Required columns: Company and the five decision criteria.",
                )
                if up_file is not None:
                    try:
                        loaded_tbl = load_tabular_upload(up_file)
                        required_cols = ["Company"] + CRITERIA
                        missing_cols = [c for c in required_cols if c not in loaded_tbl.columns]
                        if missing_cols:
                            st.error("Missing required columns: " + ", ".join(missing_cols))
                            st.caption("Detected columns: " + ", ".join(map(str, loaded_tbl.columns)))
                        else:
                            cleaned_up = loaded_tbl[required_cols].dropna(subset=["Company"]).copy()
                            cleaned_up["Company"] = cleaned_up["Company"].astype(str).str.strip()
                            cleaned_up = cleaned_up[cleaned_up["Company"] != ""]
                            for col_c in CRITERIA:
                                cleaned_up[col_c] = pd.to_numeric(
                                    cleaned_up[col_c], errors="coerce"
                                ).fillna(1.0).clip(lower=0.0001)

                            st.caption(f"Preview · {len(cleaned_up)} companies detected")
                            st.dataframe(cleaned_up.head(5), use_container_width=True, hide_index=True)
                            if st.button(
                                "Import this data",
                                key="btn_confirm_import_popover",
                                type="primary",
                                use_container_width=True,
                                on_click=close_import_popover_if_valid,
                            ):
                                deduped_up = cleaned_up.drop_duplicates(subset=["Company"], keep="first").reset_index(drop=True)
                                if len(deduped_up) < 2:
                                    st.error("Please upload at least two unique shipping companies.")
                                else:
                                    st.session_state["companies_df"] = deduped_up[["Company"] + CRITERIA].copy()
                                    st.session_state["saved_status"] = f"Imported {up_file.name}"
                                    st.session_state["last_calc_label"] = now_label()
                                    st.session_state["edit_table_mode"] = False
                                    st.toast(f"Imported {len(deduped_up)} companies from {up_file.name}", icon="✅")
                                    st.rerun()
                    except ImportError:
                        st.error("Excel support requires 'openpyxl'. Please install openpyxl or upload a CSV file.")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Error reading file: {exc}")
        with hc_csv:
            _csv_data = active_df[["Company"] + CRITERIA].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Download CSV",
                data=_csv_data,
                file_name="nexus_company_data.csv",
                mime="text/csv",
                key="btn_data_csv",
                use_container_width=True,
            )
        with hc_dl:
            _ru_name_dl = str(ranked_df.iloc[1]["Company"]) if len(ranked_df) > 1 else None
            _lead_dl = (float(ranked_df.iloc[0]["TOPSIS_Score"]) - float(ranked_df.iloc[1]["TOPSIS_Score"])) if len(ranked_df) > 1 else 0.0
            try:
                _pdf_dl = build_dashboard_pdf(
                    ranked_df, display_pcts, winner_company, active_df, res,
                    _ru_name_dl, _lead_dl, methods_agreed, ahp_top1, topsis_top1,
                )
            except Exception as _e:  # noqa: BLE001
                _pdf_dl = None
                st.error(f"PDF error: {_e}")
            if _pdf_dl is not None:
                st.download_button(
                    "Download dashboard",
                    data=_pdf_dl,
                    file_name="nexus_dashboard.pdf",
                    mime="application/pdf",
                    key="btn_dashboard_pdf",
                    use_container_width=True,
                )
        with hc_reset:
            if st.button("Reset", icon=":material/restart_alt:", key="btn_reset_data", use_container_width=True):
                reset_all_data()
                st.rerun()
        with hc_edit:
            if st.button("Done" if is_editing else "Edit", icon=btn_icon, key=btn_key, use_container_width=True):
                st.session_state["edit_table_mode"] = not is_editing
                st.rerun()

        org_l, org_r = st.columns([20, 1], vertical_alignment="center", gap="small")
        with org_l:
            st.markdown(
                f"<div class='org-row'>Organization: <b>{esc(st.session_state['org_name'])}</b></div>",
                unsafe_allow_html=True,
            )
        with org_r:
            with st.popover(":material/edit:", use_container_width=True, key="org_rename_popover", help="Rename organization"):
                st.text_input(
                    "Organization name",
                    value=st.session_state["org_name"],
                    key="inp_org_name",
                    on_change=_sync_org_name,
                )

        if is_editing:
            col_cfg = {
                "Company": st.column_config.TextColumn("Company / alternative", required=True),
            }
            for c_name, c_unit in zip(CRITERIA, CRITERIA_UNITS):
                col_cfg[c_name] = st.column_config.NumberColumn(
                    c_name,
                    help=c_unit,
                    min_value=0.01,
                    step=0.5,
                    format="%.2f",
                )

            edited_single_df = st.data_editor(
                active_df[["Company"] + CRITERIA],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                column_config=col_cfg,
                key="single_companies_editor",
            )

            if st.button("Save table changes", key="btn_save_single_table", type="primary"):
                cleaned = edited_single_df.dropna(subset=["Company"]).copy()
                cleaned["Company"] = cleaned["Company"].astype(str).str.strip()
                cleaned = cleaned[cleaned["Company"] != ""]
                if len(cleaned) >= 2:
                    for col_c in CRITERIA:
                        cleaned[col_c] = pd.to_numeric(cleaned[col_c], errors="coerce")
                    bad_rows = cleaned[cleaned[CRITERIA].isna().any(axis=1)]["Company"].tolist()
                    if bad_rows:
                        st.error("Missing values for: " + ", ".join(bad_rows) + ". Fill every criterion before saving.")
                        st.stop()
                    st.session_state["companies_df"] = cleaned[["Company"] + CRITERIA].reset_index(drop=True)
                    st.session_state["edit_table_mode"] = False
                    st.session_state["saved_status"] = "Changes saved"
                    st.rerun()
                else:
                    st.error("Please keep at least 2 shipping companies with valid names.")
        else:
            st.markdown(render_company_table(active_df, leader=winner_company), unsafe_allow_html=True)


# =====================================================================
# VIEW 3: WEIGHTS & COMPARISONS (SINGLE-SCREEN NO-SCROLL LAYOUT)
# =====================================================================
elif current_page == "weights":
    st.markdown(
        "<style>"
        ".st-key-hero ~ [data-testid='stElementContainer']:has(> [data-testid='stMarkdown'] [data-testid='stMarkdownContainer'] > style:only-child),"
        "*:has(> .st-key-hero) ~ [data-testid='stElementContainer']:has(> [data-testid='stMarkdown'] [data-testid='stMarkdownContainer'] > style:only-child){display:none !important;}"
        ".st-key-ptiles [data-testid='stVerticalBlockBorderWrapper']{padding:0.45rem 0.3rem !important;border-radius:12px !important;overflow:visible !important;}"
        ".st-key-ptiles [data-testid='stVerticalBlock']{gap:0.3rem !important;}"
        ".st-key-ptiles [data-testid='stHorizontalBlock']{gap:0.35rem !important;}"
        ".st-key-ptiles [data-baseweb='select'] > div{min-height:36px !important;height:36px !important;border-radius:9px !important;font-size:13px !important;}"
        ".st-key-ptiles [data-baseweb='select'] [data-testid='stSelectboxVirtualDropdown']{font-size:11px !important;}"
        ".st-key-ptiles .pt-names{display:flex !important;justify-content:center;align-items:baseline;gap:5px;font-size:11.5px !important;line-height:1.3;white-space:nowrap;}"
        ".st-key-ptiles .pt-names .w,.st-key-ptiles .pt-names .l{font-size:11.5px !important;overflow:visible !important;text-overflow:clip !important;flex:0 0 auto !important;min-width:0;}"
        ".st-key-ptiles .pt-names .vs{font-size:9px !important;font-weight:600;color:#94A3B8;flex:0 0 auto;}"
        ".st-key-ptiles .pt-badge{display:flex;justify-content:center;align-items:center;height:22px;margin:0 0 8px 0;position:relative;z-index:2;overflow:visible;}"
        ".st-key-ptiles .pt-badge .x{display:inline-block;font-size:10px !important;line-height:1.5 !important;padding:1px 9px !important;white-space:nowrap;}"
        ".st-key-ptiles [data-testid='stSelectbox']{position:relative;z-index:1;margin-top:0 !important;}"
        ".st-key-ptiles .pt-track{height:4px !important;margin:4px 0 4px 0 !important;}"
        "@media (max-width: 1100px){.st-key-ptiles [data-testid='stHorizontalBlock']{flex-wrap:wrap !important;}.st-key-ptiles [data-testid='column']{min-width:30% !important;}}"
        ".scale-wrap{padding:8px 14px 7px 14px !important;margin:0 0 8px 0 !important;}"
        ".scale-bar{height:8px;}"
        ".scale-ticks{margin-top:4px;font-size:11px;}"
        ".scale-note{margin-top:3px;font-size:11px;}"
        ".hd-rule{margin:2px 0 8px 0 !important;}"
        ".sec-title{font-size:19px !important;}"
        ".ttl-wrap::before{height:28px;}"
        ".st-key-wmode button{min-height:32px !important;}"
        ".pw-head{padding-bottom:8px !important;margin-bottom:2px !important;}"
        ".pw-row{grid-template-columns:28px 1fr 60px !important;gap:10px;padding:4px 0 !important;}"
        ".pw-ic{width:28px;height:28px;}"
        ".pw-name{margin-bottom:3px;font-size:13px;}"
        ".pw-bar{height:9px;}"
        ".pw-pct{font-size:16px;}.pw-row.top .pw-pct{font-size:22px;}"
        ".card-head-line{padding-bottom:8px !important;}"
        ".cg{margin:30px 0 6px 0;}"
        ".cg-ok{margin:8px 0 6px 0;padding:10px 14px;align-items:center;}.cg-ok b{line-height:1.3;margin-bottom:2px;}.cg-ok span{line-height:1.35;display:block;}"
        "[data-testid='stSlider'] [data-testid='stTickBar']{display:none !important;}"
        "[data-testid='stSlider']{padding-bottom:2px !important;margin-bottom:6px !important;min-height:0 !important;}"
        ".slider-card-header{padding:8px 12px 2px 12px !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock']{align-items:stretch !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']{align-self:stretch !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='stColumn'] > [data-testid='stVerticalBlock']{height:100% !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:first-child > [data-testid='stVerticalBlock'] > *{flex:1 1 auto !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:first-child > [data-testid='stVerticalBlock'] > [data-testid='stVerticalBlockBorderWrapper'],.st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:first-child > [data-testid='stVerticalBlock'] > * > [data-testid='stVerticalBlockBorderWrapper']{height:100% !important;box-sizing:border-box;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:last-child > [data-testid='stVerticalBlock'] > :last-child{flex:1 1 auto !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:last-child > [data-testid='stVerticalBlock'] > [data-testid='stVerticalBlockBorderWrapper']:last-child,.st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:last-child > [data-testid='stVerticalBlock'] > :last-child > [data-testid='stVerticalBlockBorderWrapper']{height:100% !important;box-sizing:border-box;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock']{align-items:stretch !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='column']{align-self:stretch !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='column'] > [data-testid='stVerticalBlock']{height:100% !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='column']:first-child > [data-testid='stVerticalBlock'] > *{flex:1 1 auto !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='column']:first-child > [data-testid='stVerticalBlock'] > [data-testid='stVerticalBlockBorderWrapper'],.st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='column']:first-child > [data-testid='stVerticalBlock'] > * > [data-testid='stVerticalBlockBorderWrapper']{height:100% !important;box-sizing:border-box;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='column']:last-child > [data-testid='stVerticalBlock'] > :last-child{flex:1 1 auto !important;}"
        ".st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='column']:last-child > [data-testid='stVerticalBlock'] > [data-testid='stVerticalBlockBorderWrapper']:last-child,.st-key-wcols > [data-testid='stHorizontalBlock'] > [data-testid='column']:last-child > [data-testid='stVerticalBlock'] > :last-child > [data-testid='stVerticalBlockBorderWrapper']{height:100% !important;box-sizing:border-box;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock']{align-items:stretch !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']{align-self:stretch !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='stColumn'] > [data-testid='stVerticalBlock']{height:100% !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:first-child > [data-testid='stVerticalBlock'] > *{flex:1 1 auto !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:first-child > [data-testid='stVerticalBlock'] > [data-testid='stVerticalBlockBorderWrapper'],.st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:first-child > [data-testid='stVerticalBlock'] > * > [data-testid='stVerticalBlockBorderWrapper']{height:100% !important;box-sizing:border-box;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:last-child > [data-testid='stVerticalBlock'] > :last-child{flex:1 1 auto !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:last-child > [data-testid='stVerticalBlock'] > [data-testid='stVerticalBlockBorderWrapper']:last-child,.st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='stColumn']:last-child > [data-testid='stVerticalBlock'] > :last-child > [data-testid='stVerticalBlockBorderWrapper']{height:100% !important;box-sizing:border-box;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock']{align-items:stretch !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='column']{align-self:stretch !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='column'] > [data-testid='stVerticalBlock']{height:100% !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='column']:first-child > [data-testid='stVerticalBlock'] > *{flex:1 1 auto !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='column']:first-child > [data-testid='stVerticalBlock'] > [data-testid='stVerticalBlockBorderWrapper'],.st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='column']:first-child > [data-testid='stVerticalBlock'] > * > [data-testid='stVerticalBlockBorderWrapper']{height:100% !important;box-sizing:border-box;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='column']:last-child > [data-testid='stVerticalBlock'] > :last-child{flex:1 1 auto !important;}"
        ".st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='column']:last-child > [data-testid='stVerticalBlock'] > [data-testid='stVerticalBlockBorderWrapper']:last-child,.st-key-wcols > [data-testid='stLayoutWrapper'] > [data-testid='stHorizontalBlock'] > [data-testid='column']:last-child > [data-testid='stVerticalBlock'] > :last-child > [data-testid='stVerticalBlockBorderWrapper']{height:100% !important;box-sizing:border-box;}"
        "</style>",
        unsafe_allow_html=True,
    )
    with st.container(key="wcols"):
        w_left, w_right = st.columns([1.75, 1.0], gap="small")
        top_idx = int(np.argmax(display_pcts))
        slider_mode_w = st.session_state["weight_mode"] == "Sliders (100%)"

        def pair_tile_head(i_a: int, j_b: int, v: float) -> str:
            if abs(v - 1.0) < 1e-9:
                lead, other, ratio = i_a, j_b, 1.0
            elif v > 1.0:
                lead, other, ratio = i_a, j_b, v
            else:
                lead, other, ratio = j_b, i_a, 1.0 / v
            share = ratio / (ratio + 1.0) * 100.0
            if ratio < 1.0001:
                badge = "<span class='x eq'>Equal</span>"
            else:
                word = (
                    "slight" if ratio < 2.5 else "moderate" if ratio < 3.5 else "strong" if ratio < 5.5
                    else "very strong" if ratio < 7.5 else "extreme"
                )
                badge = f"<span class='x'>{ratio:g}× · {word}</span>"
            return (
                f"<div class='pt-names'><span class='w' title='{esc(CRITERIA[lead])}'>{esc(CRITERIA_SHORT[lead])}</span>"
                f"<span class='vs'>vs</span>"
                f"<span class='l' title='{esc(CRITERIA[other])}'>{esc(CRITERIA_SHORT[other])}</span></div>"
                f"<div class='pt-track'><i style='width:{share:.0f}%'></i></div>"
                f"<div class='pt-badge'>{badge}</div>"
            )

        with w_left:
            with st.container(border=True):
                hd_t, hd_m, hd_r = st.columns([2.0, 2.5, 0.95], vertical_alignment="center")
                with hd_t:
                    w_title = "Your weights" if slider_mode_w else "Your judgments"
                    w_hint = (
                        "Drag to set each share. Totals stay at 100%."
                        if slider_mode_w else
                        "Pick a strength for each pair."
                    )
                    st.markdown(
                        f"<div class='ttl-wrap'><div><div class='sec-title'>{w_title}</div>"
                        f"<div class='sec-saved'>{w_hint}</div></div></div>",
                        unsafe_allow_html=True,
                    )
                with hd_m:
                    with st.container(key="wmode"):
                        t_sl, t_pw = st.columns(2, gap="small")
                        with t_sl:
                            if st.button(
                                "Sliders (100%)", key="wm_sliders", use_container_width=True,
                                type="primary" if slider_mode_w else "secondary",
                            ) and not slider_mode_w:
                                st.session_state["weight_mode"] = "Sliders (100%)"
                                st.rerun()
                        with t_pw:
                            if st.button(
                                "Pairwise (AHP)", key="wm_pairwise", use_container_width=True,
                                type="secondary" if slider_mode_w else "primary",
                            ) and slider_mode_w:
                                st.session_state["weight_mode"] = "Pairwise (AHP)"
                                st.rerun()
                with hd_r:
                    if st.button("↺ Reset", key="btn_reset_weights", use_container_width=True):
                        reset_weights_only()
                        st.rerun()

                st.markdown("<div class='hd-rule'></div>", unsafe_allow_html=True)
                if slider_mode_w:
                    st.markdown(
                        "<style>"
                        "[class*='st-key-srow_']{padding:0.3rem 0.8rem 0.15rem 0.8rem !important;border-radius:12px !important;box-shadow:0 3px 10px rgba(15,23,42,0.05) !important;}"
                        "[class*='st-key-srow_'] [data-testid='stVerticalBlock']{gap:0 !important;}"
                        "[class*='st-key-srow_'] .slider-card-header{background:transparent !important;border:none !important;border-radius:0 !important;padding:2px 0 0 0 !important;}"
                        "[class*='st-key-srow_'] [data-testid='stSlider']{background:transparent !important;border:none !important;padding:0 6px 0 6px !important;margin:0 !important;min-height:0 !important;}"
                        "[class*='st-key-srow_'] [data-testid='stSlider'] > div{padding-top:0 !important;}"
                        f".st-key-srow_{top_idx}{{border-color:#FDBA74 !important;background:linear-gradient(135deg,#FFF7ED 0%,#FFFFFF 70%) !important;}}"
                        ".st-key-sliders [data-testid='stVerticalBlock']{gap:0.45rem !important;}"
                        "</style>",
                        unsafe_allow_html=True,
                    )
                    with st.container(key="sliders"):
                        for i_s, c_name in enumerate(CRITERIA):
                            acc_s = ORANGE if i_s == top_idx else CRITERIA_ACCENTS[i_s]
                            ic_s = CRITERIA_ICONS[i_s]
                            is_top_s = i_s == top_idx
                            type_col_s = "#059669" if CRITERIA_TYPES[i_s] == "Benefit" else "#64748B"
                            badge_s = (
                                f"<span style='background:{ORANGE_SOFT};color:{ORANGE_DARK};border:1px solid {ORANGE_BORDER};"
                                f"font-size:9.5px;font-weight:700;padding:1.5px 7px;border-radius:999px;margin-left:4px;'>Top priority</span>"
                                if is_top_s else ""
                            )
                            with st.container(key=f"srow_{i_s}", border=True):
                                st.markdown(
                                    f"<div class='slider-card-header'>"
                                    f"<span class='w-badge-icon' style='background:{acc_s}1A;border:1px solid {acc_s}40;'>{icon(ic_s, color=acc_s, size=12)}</span>"
                                    f"<span class='weight-row-name'>{esc(c_name)} · <span style='color:{type_col_s};font-weight:600;'>{esc(CRITERIA_TYPES[i_s])}</span></span>{badge_s}"
                                    f"<span class='weight-row-value' style='margin-left:auto;color:{ORANGE_DARK if is_top_s else '#0F172A'};background:{ORANGE_SOFT if is_top_s else '#EEF2F6'};'>{display_pcts[i_s]}%</span></div>",
                                    unsafe_allow_html=True,
                                )
                                st.slider(
                                    f"Relative importance for {c_name}",
                                    min_value=1,
                                    max_value=80,
                                    key=f"w_slider_{i_s}",
                                    label_visibility="collapsed",
                                )
                else:
                    st.markdown(
                        "<div class='scale-wrap'><div class='scale-bar'></div>"
                        "<div class='scale-ticks'><span><b>1</b> Equal</span><span><b>2–3</b> Moderate</span>"
                        "<span><b>4–5</b> Strong</span><span><b>6–7</b> Very strong</span><span><b>8–9</b> Extreme</span></div>"
                        "<div class='scale-note'>Choose 2–9 when the first criterion leads, and 1/2–1/9 when the second leads.</div></div>",
                        unsafe_allow_html=True,
                    )
                    with st.container(key="ptiles"):
                        for row_idx in range(2):
                            row_cols = st.columns(5, gap="small")
                            for col_idx in range(5):
                                pair_idx = row_idx * 5 + col_idx
                                i_a, j_b = PAIRS[pair_idx]
                                pair_key = f"pair_{i_a}_{j_b}"
                                cur_val = pair_label_to_num(st.session_state.get(pair_key, "1"))
                                with row_cols[col_idx]:
                                    with st.container(border=True):
                                        st.markdown(pair_tile_head(i_a, j_b, cur_val), unsafe_allow_html=True)
                                        st.selectbox(
                                            f"{CRITERIA_SHORT[i_a]} vs {CRITERIA_SHORT[j_b]}",
                                            SAATY_LABELS,
                                            key=pair_key,
                                            label_visibility="collapsed",
                                        )

        with w_right:
            cr_num = float(crit_cr)
            is_cons = cr_num < 0.10
            order_w = [int(k) for k in np.argsort(display_pcts)[::-1]]
            max_p = max(max(display_pcts), 1)
            pw_rows = ""
            for i_l in order_w:
                p_l = display_pcts[i_l]
                is_top_l = i_l == top_idx
                col_l = ORANGE if is_top_l else CRITERIA_ACCENTS[i_l]
                tag = "<span class='pw-tag'>Top priority</span>" if is_top_l else ""
                pw_rows += (
                    f"<div class='pw-row{' top' if is_top_l else ''}'>"
                    f"<span class='pw-ic' style='background:{col_l}1A;border:1px solid {col_l}40;'>{icon(CRITERIA_ICONS[i_l], color=col_l, size=16)}</span>"
                    f"<div><div class='pw-name'>{esc(CRITERIA[i_l])}{tag}</div>"
                    f"<div class='pw-bar'><i style='width:{p_l / max_p * 100:.1f}%;background:{col_l};'></i></div></div>"
                    f"<span class='pw-pct'>{p_l}%</span></div>"
                )
            with st.container(border=True):
                st.markdown(
                    "<div class='pw-head'><div class='ttl-wrap'><div><div class='sec-title'>Priority weights</div>"
                    "<div class='sec-saved'>What matters most, from your judgments</div></div></div>"
                    f"<span class='pw-total'>Total {sum(display_pcts)}%</span></div>{pw_rows}",
                    unsafe_allow_html=True,
                )

            with st.container(border=True):
                if slider_mode_w:
                    st.markdown(
                        "<div class='card-head-line'><div class='ttl-wrap'><div><div class='sec-title'>Consistency</div>"
                        "<div class='sec-saved'>Only available in pairwise mode</div></div></div></div>"
                        "<div style='background:#F0F9FF;border:1px solid #BAE6FD;border-radius:12px;padding:10px 14px;margin:8px 0 8px 0;"
                        "font-size:12.5px;color:#0C4A6E;line-height:1.45;'>"
                        "<b>Sliders always sum to 100%</b>, so there is nothing to check. To test whether your judgments agree "
                        "with each other, use the <b>Pairwise (AHP)</b> tab above.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    mk_left = min(cr_num / 0.20, 1.0) * 100.0
                    mk_col = "#059669" if is_cons else "#EA580C"
                    head_txt = "Judgments are consistent" if is_cons else "Judgments contradict each other"
                    sub_txt = (
                        "Your weights are reliable. No changes needed."
                        if is_cons else
                        "Adjust pairs until the ratio drops below 0.10."
                    )
                    st.markdown(
                        "<div class='card-head-line'><div class='ttl-wrap'><div><div class='sec-title'>Consistency</div>"
                        "<div class='sec-saved'>Do your judgments agree with each other?</div></div></div></div>"
                        f"<div class='cg'><span class='lim'></span><span class='mk' style='left:{mk_left:.1f}%;color:{mk_col};'>{cr_num:.3f}"
                        f"<em style='background:{mk_col};'></em></span></div>"
                        "<div class='cg-scale'><span>0</span><span>Limit 0.10</span><span>0.20</span></div>"
                        f"<div class='cg-ok{'' if is_cons else ' warn'}'><div class='tick'>{'✓' if is_cons else '!'}</div>"
                        f"<div><b>{head_txt}</b><span>{sub_txt}</span></div></div>",
                        unsafe_allow_html=True,
                    )

    if not slider_mode_w:
        cr_now = float(crit_cr)
        ci_now = float(crit_ci)
        cr_ok_now = cr_now < 0.10
        head_cells = "".join(f"<th>{esc(s_)}</th>" for s_ in CRITERIA_SHORT)
        col_defs = "<col style='width:14%'>" + "".join("<col style='width:17.2%'>" for _ in CRITERIA_SHORT)
        body_rows = ""
        for r_i in range(5):
            tds = ""
            for c_i in range(5):
                v_m = float(crit_matrix[r_i, c_i])
                if r_i == c_i:
                    tds += "<td class='diag'>1</td>"
                elif v_m > 1.0:
                    alpha_m = min(0.34, 0.08 + (v_m - 1.0) * 0.032)
                    tds += f"<td class='fav' style='background:rgba(91,70,246,{alpha_m:.2f});'>{fmt_pair_value(v_m)}</td>"
                else:
                    tds += f"<td>{fmt_pair_value(v_m)}</td>"
            body_rows += f"<tr><th class='row-h'>{esc(CRITERIA_SHORT[r_i])}</th>{tds}</tr>"

        note_txt = (
            "Purple cells mean the row criterion is judged more important than the column criterion."
            if cr_ok_now else
            "CR is above 0.10 — revisit pairs where one criterion is rated much higher than the others."
        )
        with st.expander("Show calculation details", expanded=True):
            pm_l, pm_r = st.columns([1.68, 1.0], gap="medium")
            with pm_l:
                st.markdown(
                    f"<div class='cmp-title'>{title_icon('clock_chart', VIOLET)}Pairwise comparison matrix</div>"
                    "<div class='cmp-sub'>Live preview built from your judgments · each row compared with each column</div>"
                    f"<table class='q-table pm-table'><colgroup>{col_defs}</colgroup>"
                    f"<thead><tr><th></th>{head_cells}</tr></thead>"
                    f"<tbody>{body_rows}</tbody></table>"
                    f"<div class='pm-note'>{esc(note_txt)}</div>",
                    unsafe_allow_html=True,
                )
            with pm_r:
                cr_cls = "ok" if cr_ok_now else "warn"
                st.markdown(
                    f"<div class='cmp-title'>{title_icon('shield', GREEN)}How the ratio is calculated</div>"
                    "<div class='cmp-sub'>CR = CI / RI. Below 0.10 means consistent.</div>"
                    f"<div class='cc-row'><span>λmax</span><b>{esc(crit_steps.get('Lambda_Max', '-'))}</b></div>"
                    f"<div class='cc-row'><span>CI = (λmax − n) / (n − 1)</span><b>{ci_now:.3f}</b></div>"
                    "<div class='cc-row'><span>RI (n = 5)</span><b>1.12</b></div>"
                    f"<div class='cc-row' style='border-bottom:none;'><span>CR = CI / RI</span><b class='{cr_cls}'>{cr_now:.3f}</b></div>"
                    f"<div style='margin-top:6px;'><span class='pm-chip {cr_cls}'>{'Consistent · CR &lt; 0.10' if cr_ok_now else 'Review needed · CR ≥ 0.10'}</span></div>",
                    unsafe_allow_html=True,
                )


# =====================================================================
# VIEW 4: RESULTS & RANKING
# =====================================================================
elif current_page == "results":
    # Hide the style-only blocks under the header: each one is invisible but still adds a row gap,
    # which pushed the content much further down than on the other pages.
    st.markdown(
        "<style>"
        ".st-key-hero ~ [data-testid='stElementContainer']:has(> [data-testid='stMarkdown'] [data-testid='stMarkdownContainer'] > style:only-child),"
        "*:has(> .st-key-hero) ~ [data-testid='stElementContainer']:has(> [data-testid='stMarkdown'] [data-testid='stMarkdownContainer'] > style:only-child){display:none !important;}"
        "html body .stApp .why-card{margin-top:0 !important;}"
        "</style>",
        unsafe_allow_html=True,
    )
    # Why the winner won: a short, styled explanation card
    why_html = ""
    _names_arr = active_df["Company"].astype(str).values
    try:
        _wi = int(np.where(_names_arr == str(winner_company))[0][0])
        _wmat = np.abs(np.asarray(res["topsis_details"]["Weighted_Matrix"], dtype=float))
        _contrib = _wmat[_wi]
        _share = _contrib / max(float(_contrib.sum()), 1e-9) * 100
        _bj = int(np.argmax(_share))
        _tw = int(np.argmax(np.asarray(display_pcts, dtype=float)))
        st.markdown(
            """
            <style>
            .why-card { background: linear-gradient(135deg, #FFFBEB 0%, #F5F3FF 100%);
              border: 1px solid #E9D5FF; border-radius: 18px; padding: 18px 22px; margin: 6px 0 14px 0;
              box-shadow: 0 8px 22px rgba(91,70,246,.08); display: flex; gap: 16px; align-items: center; }
            .why-icon { width: 52px; height: 52px; border-radius: 14px; background: #FEF3C7;
              border: 1px solid #FDE68A; display: flex; align-items: center; justify-content: center; flex-shrink: 0; font-size: 26px; }
            .why-title { font-size: 12px; font-weight: 800; letter-spacing: .06em; text-transform: uppercase; color: #7C3AED; }
            .why-name { font-size: 22px; font-weight: 850; color: #1E1B4B; margin: 2px 0 8px 0; }
            .why-chips { display: flex; flex-wrap: wrap; gap: 8px; }
            .why-chip { font-size: 12.5px; font-weight: 700; padding: 5px 12px; border-radius: 999px; }
            .why-chip.a { background: #EDE9FE; color: #5B21B6; }
            .why-chip.b { background: #FEF3C7; color: #92400E; }
            </style>
            """,
            unsafe_allow_html=True,
        )
        why_html = (
            f"<div class='why-card'><div>"
            f"<div class='why-title'>Why this company wins</div>"
            f"<div class='why-name'>{esc(str(winner_company))}</div>"
            f"<div class='why-chips'>"
            f"<span class='why-chip a'>Strongest: {esc(CRITERIA[_bj])} ({_share[_bj]:.0f}% of its score)</span>"
            f"<span class='why-chip b'>Top weight: {esc(CRITERIA[_tw])} ({float(display_pcts[_tw]):.0f}%)</span>"
            f"</div></div></div>"
        )
    except Exception:
        pass

    ahp_sorted = ranked_df.sort_values(["AHP_Rank", "Company"]).reset_index(drop=True)
    top_sorted = ranked_df.sort_values(["TOPSIS_Rank", "Company"]).reset_index(drop=True)

    runner_up_topsis = float(top_sorted.iloc[1]["TOPSIS_Score"]) if len(top_sorted) > 1 else 0.0
    runner_up_name = str(top_sorted.iloc[1]["Company"]) if len(top_sorted) > 1 else "N/A"
    lead_margin = max(0.0, winner_topsis - runner_up_topsis)
    top_crit_idx = int(np.argmax(display_pcts))
    top_crit_name = CRITERIA[top_crit_idx]
    top_crit_pct = display_pcts[top_crit_idx]

    slider_mode_r = st.session_state["weight_mode"] == "Sliders (100%)"
    cr_note = (
        f"Consistency ratio <b>{float(crit_cr):.2f}</b> (&lt; 0.10, passed)."
        if not slider_mode_r else
        "Weights set directly by sliders (no pairwise consistency check)."
    )
    consensus_line = (
        f"<b>{esc(winner_company)}</b> ranks #1 in both AHP ({winner_ahp:.2f}) and TOPSIS ({winner_topsis:.2f}), "
        f"ahead of {esc(runner_up_name)} by <b>{lead_margin:.2f}</b> points."
        if methods_agreed else
        f"TOPSIS selects <b>{esc(topsis_top1)}</b> ({winner_topsis:.2f}) while AHP favors <b>{esc(ahp_top1)}</b>. "
        f"Top weight: <b>{esc(top_crit_name)}</b> ({top_crit_pct}%)."
    )
    # Recommendation banner on the left (2/3), "why it wins" card on the right (1/3), same height
    st.markdown(
        "<style>"
        "html body .stApp .st-key-winrow .rec-banner,html body .stApp .st-key-winrow .why-card{"
        "min-height:150px !important;margin:0 !important;box-sizing:border-box !important;}"
        "html body .stApp .st-key-winrow .why-card{background:linear-gradient(180deg,#FFFBF2 0%,#FFF0D2 100%) !important;"
        "border:1.5px solid #F2B45A !important;box-shadow:0 10px 24px rgba(245,158,11,.16) !important;}"
        "html body .stApp .st-key-winrow [data-testid='stMarkdownContainer']{margin-bottom:0 !important;}"
        "</style>",
        unsafe_allow_html=True,
    )
    # Bigger text on the left card, identical height for both, and a narrower space between them
    st.markdown(
        "<style>"
        "html body .stApp .st-key-winrow [data-testid='stHorizontalBlock']{gap:12px !important;}"
        "@media (min-width: 900px){"
        "html body .stApp .st-key-winrow .rec-banner,html body .stApp .st-key-winrow .why-card{"
        "height:150px !important;min-height:150px !important;max-height:150px !important;}}"
        "html body .stApp .st-key-winrow .why-card{padding:12px 18px !important;}"
        "html body .stApp .st-key-winrow .why-name{font-size:20px !important;margin:1px 0 6px 0 !important;}"
        "html body .stApp .st-key-winrow .why-chips{gap:6px !important;}"
        "html body .stApp .st-key-winrow .rb-kicker{font-size:13px !important;}"
        "html body .stApp .st-key-winrow .rb-title{font-size:24px !important;margin:3px 0 !important;}"
        "html body .stApp .st-key-winrow .rb-sub{font-size:15px !important;line-height:1.45 !important;}"
        "html body .stApp .st-key-winrow .rb-score{font-size:34px !important;}"
        "html body .stApp .st-key-winrow .rb-score span{font-size:15px !important;}"
        "html body .stApp .st-key-winrow .rb-score + div{font-size:12.5px !important;margin-top:4px;}"
        "</style>",
        unsafe_allow_html=True,
    )
    col_rec, col_why = st.container(key="winrow").columns([2.25, 1], gap="small")
    col_why.markdown(why_html, unsafe_allow_html=True)
    col_rec.markdown(
        f"<div class='rec-banner'>"
        f"<div class='rb-left'><div class='rb-icon'>{icon('winner_cup', color='#FDE68A', size=21)}</div>"
        f"<div><div class='rb-kicker'>Recommended shipping partner</div>"
        f"<div class='rb-title'>{esc(winner_company)}</div>"
        f"<div class='rb-sub'>{consensus_line} {cr_note}</div></div></div>"
        f"<div style='text-align:right;'><div class='rb-score'>{winner_topsis:.2f} <span>/ 1.00</span></div>"
        f"<div style='font-size:10.5px;color:#FDE68A;'>TOPSIS closeness score</div></div></div>",
        unsafe_allow_html=True,
    )

    sens_df, sens_curves, sens_base_winner = cached_sensitivity_sweep(
        active_df,
        tuple(float(x) for x in display_pcts),
        tuple(CRITERIA_TYPES),
    )

    with st.container(border=True):
        st.markdown(
            f"<div class='cmp-title'>{title_icon('clock_chart', VIOLET)}AHP vs TOPSIS ranking comparison</div>"
            "<div class='cmp-sub'>Two independent methods check the decision from different angles</div>",
            unsafe_allow_html=True,
        )
        c_ahp, c_top = st.columns(2, gap="medium")
        with c_ahp:
            ahp_ties = ahp_sorted["AHP_Rank"].value_counts()
            rows_a = "".join(
                f"<tr{(' style=\"background:#FFFBEB;font-weight:700;\"' if int(r['AHP_Rank']) == 1 else '')}>"
                f"<td>#{int(r['AHP_Rank'])}{('<span class=\"tie-tag\">tied</span>' if ahp_ties[r['AHP_Rank']] > 1 else '')}</td><td>{esc(r['Company'])}</td><td style='text-align:right;'>{float(r['AHP_Score']):.2f}</td></tr>"
                for _, r in ahp_sorted.iterrows()
            )
            st.markdown(
                f"<div style='font-size:15px;font-weight:700;color:#4732E3;margin:4px 0 6px 0;'>AHP ranking (priority weights)</div>"
                f"<table class='res-table res-big'><thead><tr><th>Rank</th><th>Company</th><th style='text-align:right;'>Score</th></tr></thead>"
                f"<tbody>{rows_a}</tbody></table>",
                unsafe_allow_html=True,
            )
        with c_top:
            top_ties = top_sorted["TOPSIS_Rank"].value_counts()
            rows_t = "".join(
                f"<tr{(' style=\"background:#ECFDF5;font-weight:700;\"' if int(r['TOPSIS_Rank']) == 1 else '')}>"
                f"<td>#{int(r['TOPSIS_Rank'])}{('<span class=\"tie-tag\">tied</span>' if top_ties[r['TOPSIS_Rank']] > 1 else '')}</td><td>{esc(r['Company'])}</td><td style='text-align:right;'>{float(r['TOPSIS_Score']):.2f}</td></tr>"
                for _, r in top_sorted.iterrows()
            )
            st.markdown(
                f"<div style='font-size:15px;font-weight:700;color:#059669;margin:4px 0 6px 0;'>TOPSIS ranking (closeness to ideal)</div>"
                f"<table class='res-table res-big'><thead><tr><th>Rank</th><th>Company</th><th style='text-align:right;'>Score</th></tr></thead>"
                f"<tbody>{rows_t}</tbody></table>",
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(
            f"<div class='cmp-title'>{title_icon('sparkles', ORANGE)}Sensitivity analysis — how stable is the winner?</div>"
            f"<div class='cmp-sub'>Each criterion's weight is swept from 0% to 100% while the others scale proportionally</div>",
            unsafe_allow_html=True,
        )
        # Compact 5-tile strip: one tile per criterion showing current weight and exact flip point
        tile_cols = st.columns(5, gap="small")
        for idx_t, r_s in sens_df.iterrows():
            robust = r_s["_dist"] is None or bool(pd.isna(r_s["_dist"]))
            fg = "#059669" if robust else ("#C2410C" if r_s["_dist"] <= 15 else "#334155")
            bg = "#ECFDF5" if robust else ("#FFF7ED" if r_s["_dist"] <= 15 else "#F8FAFC")
            bd = "#A7F3D0" if robust else ("#FDBA74" if r_s["_dist"] <= 15 else "#E2E8F0")
            badge_txt = "No flip" if robust else f"Flips at {r_s['_at']:.0f}%"
            sub_txt = "Winner stays #1 across 0–100%" if robust else f"{esc(r_s['_new'])} wins ({'-' if r_s['_at'] < r_s['_base'] else '+'}{r_s['_dist']:.0f} pts)"
            with tile_cols[idx_t]:
                st.markdown(
                    f"<div style='background:{bg};border:1px solid {bd};border-radius:12px;padding:14px 16px;height:100%;'>"
                    f"<div style='font-size:15px;font-weight:700;color:#1E293B;'>{esc(r_s['Criterion'])}</div>"
                    f"<div style='font-size:13.5px;color:#64748B;margin:3px 0 9px 0;'>Now <b>{esc(r_s['Base weight'])}</b></div>"
                    f"<span style='display:inline-block;font-size:13px;font-weight:700;color:{fg};background:#FFFFFF;"
                    f"border:1px solid {bd};border-radius:999px;padding:3px 11px;'>{badge_txt}</span>"
                    f"<div style='font-size:13px;color:#475569;margin-top:9px;line-height:1.45;'>{sub_txt}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        # Pick the most sensitive criterion by default so the chart immediately shows a crossing
        sensitive_rows = sens_df.dropna(subset=["_dist"])
        default_crit = (
            str(sensitive_rows.sort_values("_dist").iloc[0]["Criterion"])
            if not sensitive_rows.empty else CRITERIA[0]
        )
        chosen_crit = st.radio(
            "Select a criterion to inspect its score curve",
            CRITERIA,
            index=CRITERIA.index(default_crit),
            horizontal=True,
            key="sens_crit_radio",
        )
        chosen_row = sens_df[sens_df["Criterion"] == chosen_crit].iloc[0]
        curve_df = sens_curves[chosen_crit]
        companies_list = list(curve_df.columns)
        palette = ["#5B46F6", "#F97316", "#10B981", "#0EA5E9", "#EC4899", "#8B5CF6"]

        # Lightweight responsive SVG chart — renders immediately on radio click without Plotly overhead
        W, H = 760, 225
        pad_l, pad_r, pad_t, pad_b = 44, 18, 22, 32
        pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
        y_min = max(0.0, float(np.floor(curve_df.to_numpy().min() * 10) / 10 - 0.05))
        y_max = min(1.0, float(np.ceil(curve_df.to_numpy().max() * 10) / 10 + 0.05))
        if y_max - y_min < 0.2:
            y_min, y_max = 0.0, 1.0
        sx = lambda w_pct: pad_l + (w_pct / 100.0) * pw
        sy = lambda score: pad_t + (1.0 - (score - y_min) / max(y_max - y_min, 1e-6)) * ph

        grid_svg = []
        for tick in np.linspace(y_min, y_max, 5):
            yy = sy(tick)
            grid_svg.append(f"<line x1='{pad_l}' y1='{yy:.1f}' x2='{W - pad_r}' y2='{yy:.1f}' stroke='#EEF2F6'/>")
            grid_svg.append(f"<text x='{pad_l - 6}' y='{yy + 3:.1f}' text-anchor='end' font-size='10' fill='#64748B'>{tick:.2f}</text>")
        for xp in (0, 25, 50, 75, 100):
            xx = sx(xp)
            grid_svg.append(f"<text x='{xx:.1f}' y='{H - 10}' text-anchor='middle' font-size='10' fill='#64748B'>{xp}%</text>")

        # Base-weight vertical marker
        bx = sx(float(chosen_row["_base"]))
        markers_svg = [
            f"<line x1='{bx:.1f}' y1='{pad_t}' x2='{bx:.1f}' y2='{H - pad_b}' stroke='#475569' stroke-dasharray='4 3' stroke-width='1.5'/>",
            f"<text x='{bx:.1f}' y='{pad_t - 6}' text-anchor='middle' font-size='10' font-weight='700' fill='#334155'>Current {chosen_row['_base']:.0f}%</text>",
        ]
        if chosen_row["_at"] is not None:
            fx = sx(float(chosen_row["_at"]))
            markers_svg.append(f"<line x1='{fx:.1f}' y1='{pad_t}' x2='{fx:.1f}' y2='{H - pad_b}' stroke='#EA580C' stroke-dasharray='3 3' stroke-width='1.5'/>")
            markers_svg.append(f"<text x='{fx:.1f}' y='{H - pad_b - 5}' text-anchor='middle' font-size='10' font-weight='700' fill='#C2410C'>Flip {chosen_row['_at']:.0f}%</text>")

        lines_svg = []
        for idx_c, comp in enumerate(companies_list):
            col = palette[idx_c % len(palette)]
            pts = " ".join(f"{sx(float(g)):.1f},{sy(float(val)):.1f}" for g, val in curve_df[comp].items())
            sw = "3" if comp == sens_base_winner else "2"
            lines_svg.append(f"<polyline fill='none' stroke='{col}' stroke-width='{sw}' stroke-linecap='round' points='{pts}'/>")

        legend_html = "".join(
            f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:14px;font-size:11.5px;color:#334155;'>"
            f"<span style='width:10px;height:10px;border-radius:3px;background:{palette[i % len(palette)]};display:inline-block;'></span>"
            f"{'<b>' + esc(c) + '</b>' if c == sens_base_winner else esc(c)}</span>"
            for i, c in enumerate(companies_list)
        )
        svg_html = (
            f"<div style='margin-top:4px;'>{legend_html}</div>"
            f"<svg viewBox='0 0 {W} {H}' style='width:100%;height:auto;display:block;'>"
            f"{''.join(grid_svg)}{''.join(markers_svg)}{''.join(lines_svg)}</svg>"
        )
        st.markdown(svg_html, unsafe_allow_html=True)

    with st.expander("Detailed calculations (normalized & weighted matrices)"):
        t1, t2 = st.tabs(["TOPSIS normalized & weighted", "AHP local weights & distances"])
        with t1:
            norm_mat = res["topsis_details"]["Normalized_Matrix"]
            w_mat = res["topsis_details"]["Weighted_Matrix"]
            c_left, c_right = st.columns(2)
            with c_left:
                st.caption("Normalized decision matrix")
                st.dataframe(
                    pd.DataFrame(norm_mat, index=active_df["Company"], columns=CRITERIA_SHORT).round(3),
                    use_container_width=True,
                )
            with c_right:
                st.caption("Weighted normalized matrix")
                st.dataframe(
                    pd.DataFrame(w_mat, index=active_df["Company"], columns=CRITERIA_SHORT).round(3),
                    use_container_width=True,
                )
        with t2:
            c_l2, c_r2 = st.columns(2)
            with c_l2:
                st.caption("AHP local priority weights")
                st.dataframe(
                    res["ahp_details"]["Alternative_Weights_Table"].round(3),
                    use_container_width=True,
                )
            with c_r2:
                st.caption("TOPSIS ideal distances (S+ / S−)")
                dist_df = pd.DataFrame({
                    "Company": active_df["Company"],
                    "S+ (to ideal)": np.round(res["topsis_details"]["S_Plus"], 3),
                    "S− (to anti-ideal)": np.round(res["topsis_details"]["S_Minus"], 3),
                })
                st.dataframe(dist_df, use_container_width=True, hide_index=True)



# =====================================================================
# VIEW 5: METHODOLOGY (STEP-BY-STEP EXPLANATION & FORMULAS)
# =====================================================================
elif current_page == "methodology":
    st.markdown(
        "<style>"
        ".st-key-hero ~ [data-testid='stElementContainer']:has(> [data-testid='stMarkdown'] [data-testid='stMarkdownContainer'] > style:only-child),"
        "*:has(> .st-key-hero) ~ [data-testid='stElementContainer']:has(> [data-testid='stMarkdown'] [data-testid='stMarkdownContainer'] > style:only-child){display:none !important;}"
        ".st-key-hero + * .stat-grid, .stat-grid{margin-top:-7px;}""[data-testid='stTabs'] [data-testid='stElementContainer']:last-child [data-testid='stMarkdownContainer']{margin-bottom:0 !important;}"".mt-grid{display:grid;gap:10px;}"
        ".mt-steps{grid-template-columns:repeat(auto-fit,minmax(168px,1fr));margin-top:10px;}"
        ".mt-step{background:#FAFBFD;border:1px solid #EEF2F6;border-radius:14px;padding:12px 13px;}"
        ".mt-num{width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,var(--violet),#7C3AED);color:#fff;font-weight:800;font-size:12.5px;display:flex;align-items:center;justify-content:center;margin-bottom:8px;box-shadow:0 3px 8px rgba(91,70,246,.28);}"
        ".mt-num.or{background:linear-gradient(135deg,#F97316,#EA580C);box-shadow:0 3px 8px rgba(249,115,22,.28);}"
        ".mt-step b{display:block;font-size:13px;color:#0F172A;}"
        ".mt-step span{display:block;font-size:11.5px;color:#64748B;margin-top:3px;line-height:1.45;}"
        ".mt-hier{display:flex;flex-direction:column;align-items:center;gap:0;margin-top:10px;}"
        ".mt-tier{width:100%;border-radius:14px;padding:12px 14px;text-align:center;}"
        ".mt-tier small{display:block;font-size:10.5px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;opacity:.8;margin-bottom:4px;}"
        ".mt-tier b{font-size:14px;}"
        ".mt-top{background:linear-gradient(135deg,#4732E3,#7C3AED);color:#fff;}"
        ".mt-mid{background:#F3EFFF;border:1px solid #E3D9FA;color:#3B2BC4;}"
        ".mt-bot{background:#FFF7ED;border:1px solid #FDBA74;color:#C2410C;}"
        ".mt-conn{display:flex;align-items:center;gap:8px;font-size:10.5px;color:#94A3B8;padding:4px 0;}"
        ".mt-conn i{display:block;width:2px;height:16px;background:#CBD5E1;border-radius:2px;}"
        ".mt-chip{display:inline-block;font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;background:#fff;border:1px solid #E3D9FA;color:#4732E3;margin:3px 3px 0 0;}"
        ".mt-feat{display:flex;gap:11px;align-items:flex-start;background:#FAFBFD;border:1px solid #EEF2F6;border-radius:14px;padding:11px 13px;margin-top:10px;}"
        ".mt-feat b{display:block;font-size:13px;color:#0F172A;}"
        ".mt-feat span{display:block;font-size:11.8px;color:#64748B;margin-top:2px;line-height:1.45;}"
        ".mt-scale{grid-template-columns:repeat(5,1fr);margin-top:10px;}"
        ".mt-sv{border-radius:12px;padding:10px 6px;text-align:center;border:1px solid #E3D9FA;}"
        ".mt-sv b{display:block;font-size:20px;font-weight:800;color:#2E2490;}"
        ".mt-sv span{display:block;font-size:10.5px;color:#475569;margin-top:2px;line-height:1.3;}"
        ".mt-note{font-size:11.5px;color:#64748B;margin:8px 0 6px 0;line-height:1.5;}"".mt-grid{margin-bottom:4px;}"".mt-feat .mt-ctype{display:inline-block;margin:0;}"".mt-pm th,.mt-pm td,.mt-ex th,.mt-ex td{padding:8px 8px !important;}"".mt-ex td.pm-w{min-width:130px;padding-right:12px !important;}"
        ".mt-formula{display:inline-block;background:#F8F7FF;border:1px solid #ECEAFE;border-radius:9px;padding:5px 10px;font-size:12px;font-weight:600;color:#4F46E5;margin-top:6px;}"
        ".mt-ri{grid-template-columns:repeat(10,1fr);gap:4px;margin-top:8px;}"
        ".mt-ri div{background:#F8FAFC;border:1px solid #EEF2F6;border-radius:9px;text-align:center;padding:5px 0;font-size:11px;color:#64748B;}"
        ".mt-ri div b{display:block;font-size:12.5px;color:#0F172A;}"
        ".mt-ri div.on{background:#F3EFFF;border-color:#C9BBF7;}"
        ".mt-ri div.on b{color:#4732E3;}"
        ".mt-tl{position:relative;margin-top:12px;padding-left:4px;}"
        ".mt-tli{display:flex;gap:13px;padding-bottom:14px;position:relative;}"
        ".mt-tli:not(:last-child):before{content:'';position:absolute;left:12px;top:28px;bottom:2px;width:2px;background:#E3D9FA;}"
        ".mt-tli .mt-num{margin:0;flex:none;}"".mt-tlb{display:flex;align-items:center;justify-content:space-between;gap:8px 18px;flex:1;flex-wrap:wrap;min-width:0;}"".mt-tlt{flex:1 1 200px;min-width:0;}"".mt-tlf{flex:0 0 210px;margin:0;font-size:12.5px;padding:7px 12px;text-align:center;}"
        ".mt-tli b{display:block;font-size:13.5px;color:#0F172A;}"
        ".mt-tli span{display:block;font-size:12px;color:#64748B;margin-top:2px;line-height:1.45;}"
        ".mt-pm td.given{background:rgba(91,70,246,.17);color:#3B2BC4;font-weight:700;}"
        ".mt-pm td.mirror{background:rgba(249,115,22,.15);color:#C2410C;font-weight:700;}"
        ".mt-legend{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 6px 0;}"
        ".mt-legend span{font-size:11px;font-weight:600;padding:3px 9px;border-radius:999px;border:1px solid #E2E8F0;color:#475569;background:#fff;}"
        ".mt-legend .g{background:rgba(91,70,246,.17);color:#3B2BC4;border-color:#C9BBF7;}"
        ".mt-legend .m{background:rgba(249,115,22,.15);color:#C2410C;border-color:#FDBA74;}"
        ".mt-legend .d{background:#F1F5F9;color:#64748B;}"
        ".mt-ctype{font-size:11px;font-weight:700;padding:3px 9px;border-radius:999px;white-space:nowrap;}"
        ".mt-ctype.ben{background:#ECFDF5;color:#047857;border:1px solid #A7F3D0;}"
        ".mt-ctype.cost{background:#FFF7ED;color:#C2410C;border:1px solid #FDBA74;}"
        ".mt-wbar{display:flex;align-items:center;gap:8px;min-width:110px;}"
        ".mt-wbar .w-track{flex:1;}"
        ".mt-wbar b{font-size:12px;color:#EA580C;min-width:40px;text-align:right;font-variant-numeric:tabular-nums;}"
        "</style>",
        unsafe_allow_html=True,
    )

    def _mt_head(icon_name, color, title, sub=""):
        return (
            f"<div class='cmp-title' style='font-size:16px;'>{title_icon(icon_name, color)}{title}</div>"
            + (f"<div class='cmp-sub' style='margin:3px 0 0 32px;'>{sub}</div>" if sub else "")
        )

    def _mt_step(num, title, desc, extra="", cls=""):
        return f"<div class='mt-step'><div class='mt-num {cls}'>{num}</div><b>{title}</b><span>{desc}</span>{extra}</div>"

    def _mt_stat(icon_name, color, label, value, sub):
        return (
            f"<div class='stat-box'><div class='stat-icon' style='background:{color}1A;border:1px solid {color}40;'>"
            f"{icon(icon_name, color=color, size=17)}</div>"
            f"<div><div class='stat-lbl'>{label}</div><div class='stat-val'>{value}</div><div class='stat-sub'>{sub}</div></div></div>"
        )

    def _mt_gauge(cr_value, ok, head, sub):
        mk_col = "#059669" if ok else "#EA580C"
        left = max(2.0, min(98.0, cr_value / 0.20 * 100.0))
        return (
            f"<div class='cg'><span class='lim'></span><span class='mk' style='left:{left:.1f}%;color:{mk_col};'>{cr_value:.3f}"
            f"<em style='background:{mk_col};'></em></span></div>"
            "<div class='cg-scale'><span>0</span><span>Limit 0.10</span><span>0.20</span></div>"
            f"<div class='cg-ok{'' if ok else ' warn'}'><div class='tick'>{'✓' if ok else '!'}</div>"
            f"<div><b>{head}</b><span>{sub}</span></div></div>"
        )

    _n_crit = len(CRITERIA)
    _n_pairs = _n_crit * (_n_crit - 1) // 2

    st.markdown(
        "<div class='stat-grid'>"
        + _mt_stat("checklist", VIOLET, "Criteria", f"{_n_crit}", "compared in pairs")
        + _mt_stat("swap", ORANGE, "Comparisons asked", f"{_n_pairs}", f"n(n − 1) / 2 for n = {_n_crit}")
        + _mt_stat("shield_check", GREEN, "Consistency limit", "CR &lt; 0.10", "otherwise revise answers")
        + _mt_stat("winner_cup", GOLD, "Pipeline", "AHP → TOPSIS", "weights, then ranking")
        + "</div>",
        unsafe_allow_html=True,
    )

    tab_ov, tab_ahp, tab_ex, tab_top, tab_crit = st.tabs(
        ["Overview", "AHP: weights", "Worked example", "TOPSIS: ranking", "Criteria"]
    )

    # ---------------------------------------------------------------- Overview
    with tab_ov:
        ov_l, ov_r = st.columns([1.15, 1.0], gap="medium")
        with ov_l:
            with st.container(border=True):
                chips = "".join(f"<span class='mt-chip'>{esc(c)}</span>" for c in CRITERIA)
                st.markdown(
                    _mt_head("checklist", VIOLET, "The hierarchy", "Decomposition: the problem as three levels. Order matters.")
                    + "<div class='mt-hier'>"
                    "<div class='mt-tier mt-top'><small>Top · Goal</small><b>Choose the best shipping company</b></div>"
                    "<div class='mt-conn'><i></i></div>"
                    f"<div class='mt-tier mt-mid'><small>Middle · Criteria</small>{chips}</div>"
                    "<div class='mt-conn'><i></i><span>every criterion connects to every alternative</span><i></i></div>"
                    "<div class='mt-tier mt-bot'><small>Bottom · Alternatives</small><b>The companies on the Data page</b></div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
        with ov_r:
            with st.container(border=True):
                st.markdown(
                    _mt_head("sparkles", ORANGE, "Why AHP, then TOPSIS", "Guessed weights lead to wrong decisions.")
                    + f"<div class='mt-feat'><div class='stat-icon' style='background:{VIOLET}1A;'>{icon('scale', color=VIOLET, size=17)}</div>"
                    "<div><b>AHP finds the weights</b><span>It compares criteria two at a time instead of asking for a percentage directly. It does not choose the best company by itself.</span></div></div>"
                    f"<div class='mt-feat'><div class='stat-icon' style='background:{ORANGE}1A;'>{icon('winner_cup', color=ORANGE, size=17)}</div>"
                    "<div><b>TOPSIS ranks the companies</b><span>It uses the AHP weights to score each company by closeness to the ideal.</span></div></div>"
                    f"<div class='mt-feat'><div class='stat-icon' style='background:{GREEN}1A;'>{icon('shield_check', color=GREEN, size=17)}</div>"
                    "<div><b>Structured and checkable</b><span>Pairwise questions are easier to answer, and the Consistency Ratio flags contradictions.</span></div></div>",
                    unsafe_allow_html=True,
                )

    # ---------------------------------------------------------------- AHP
    with tab_ahp:
        with st.container(border=True):
            st.markdown(
                _mt_head("sparkles", VIOLET, "AHP in five steps", "Four ideas behind it: decomposition, pairwise comparison, synthesis (weights sum to 1) and the consistency ratio.")
                + "<div class='mt-grid mt-steps'>"
                + _mt_step(1, "Hierarchy", "Goal → criteria → alternatives.")
                + _mt_step(2, "Saaty scale", "Turn judgments into numbers from 1 to 9.")
                + _mt_step(3, "Pairwise matrix", "Compare every two criteria. Mirror cells fill themselves.")
                + _mt_step(4, "Synthesis", "Column sum, normalization, row average gives the weights.")
                + _mt_step(5, "Consistency", "Compute CR to check the answers don't contradict.")
                + "</div>",
                unsafe_allow_html=True,
            )

        sc_l, sc_r = st.columns(2, gap="medium")
        with sc_l:
            with st.container(border=True):
                tiles = "".join(
                    f"<div class='mt-sv' style='background:rgba(91,70,246,{a});'><b>{v}</b><span>{t}</span></div>"
                    for v, t, a in [("1", "Equal", 0.04), ("3", "Moderate", 0.10), ("5", "Strong", 0.17),
                                    ("7", "Very strong", 0.25), ("9", "Extreme", 0.34)]
                )
                st.markdown(
                    _mt_head("scale", VIOLET, "Saaty scale", "How much more important is one criterion than another?")
                    + f"<div class='mt-grid mt-scale'>{tiles}</div>"
                    "<div class='mt-note'><b>2, 4, 6, 8</b> are in-between values. Example: a bit more than moderate, less than strong → 4.</div>",
                    unsafe_allow_html=True,
                )
        with sc_r:
            with st.container(border=True):
                st.markdown(
                    _mt_head("swap", ORANGE, "Mirror cells", f"With {_n_crit} criteria you answer {_n_pairs} questions. The rest is automatic.")
                    + "<table class='res-table pm-table mt-pm'><thead><tr><th class='row-h'></th><th>Speed</th><th>Cost</th><th>Quality</th></tr></thead><tbody>"
                    "<tr><th class='row-h'>Speed</th><td class='diag'>1</td><td class='given'>4</td><td class='given'>2</td></tr>"
                    "<tr><th class='row-h'>Cost</th><td class='mirror'>1/4</td><td class='diag'>1</td><td class='mirror'>1/3</td></tr>"
                    "<tr><th class='row-h'>Quality</th><td class='mirror'>1/2</td><td class='given'>3</td><td class='diag'>1</td></tr>"
                    "</tbody></table>"
                    "<div class='mt-legend'><span class='g'>you answer</span><span class='m'>mirror = 1/x</span><span class='d'>diagonal = 1</span></div>",
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            st.markdown(
                _mt_head("db", VIOLET, "Synthesis: from matrix to weights")
                + "<div class='mt-grid mt-steps'>"
                + _mt_step("a", "Column sum", "Add up each column of the matrix.", "<div class='mt-formula'>Σ<sub>i</sub> a<sub>ij</sub></div>")
                + _mt_step("b", "Normalization", "Divide each cell by its column sum. Each column now adds to 1.", "<div class='mt-formula'>r<sub>ij</sub> = a<sub>ij</sub> / Σ<sub>i</sub> a<sub>ij</sub></div>")
                + _mt_step("c", "Weight average", "Average each row. That is the criterion's weight; all weights add to 1.", "<div class='mt-formula'>w<sub>i</sub> = (1/n) Σ<sub>j</sub> r<sub>ij</sub></div>")
                + "</div>",
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            ri_vals = ["0", "0", "0.58", "0.90", "1.12", "1.24", "1.32", "1.41", "1.45", "1.49"]
            ri_cells = "".join(
                f"<div class='{'on' if i + 1 == _n_crit else ''}'>n={i + 1}<b>{v}</b></div>" for i, v in enumerate(ri_vals)
            )
            cl, cr_ = st.columns([1.1, 1.0], gap="medium")
            with cl:
                st.markdown(
                    _mt_head("shield", GREEN, "Consistency Ratio", "Catches contradictions in the manager's answers.")
                    + "<p style='font-size:12.5px;color:#475569;line-height:1.55;margin:8px 0 0 0;'>If Speed is 4× Cost and Cost is 2× Quality, "
                    "Speed should be about 8× Quality. Saying Quality beats Speed is a contradiction.</p>"
                    "<div class='mt-formula'>CI = (λmax − n) / (n − 1) &nbsp;·&nbsp; CR = CI / RI</div>"
                    "<div class='mt-note'>λmax is the average of (A·w)<sub>i</sub> / w<sub>i</sub>. RI is a fixed value that depends on n (your matrix is highlighted).</div>"
                    f"<div class='mt-grid mt-ri'>{ri_cells}</div>",
                    unsafe_allow_html=True,
                )
            with cr_:
                st.markdown(
                    "<div class='cmp-title'>Decision rule</div>"
                    "<div class='cg-ok'><div class='tick'>✓</div><div><b>CR &lt; 0.10</b><span>Consistent. Accept the weights and continue.</span></div></div>"
                    "<div class='cg-ok warn'><div class='tick'>!</div><div><b>CR ≥ 0.10</b><span>Contradictions. Don't rely on these weights; revise the comparisons.</span></div></div>",
                    unsafe_allow_html=True,
                )

    # ---------------------------------------------------------------- Worked example
    with tab_ex:
        _ex_names = ["Fees", "Reputation", "Location"]
        _ex = np.array([[1, 1 / 3, 1 / 5], [3, 1, 2], [5, 1 / 2, 1]], dtype=float)
        _ex_n = _ex.shape[0]
        _ex_cs = _ex.sum(axis=0)
        _ex_norm = _ex / _ex_cs
        _ex_w = _ex_norm.mean(axis=1)
        _ex_lmax = float(np.mean((_ex @ _ex_w) / _ex_w))
        _ex_ci = (_ex_lmax - _ex_n) / (_ex_n - 1)
        _ex_cr = _ex_ci / RI_TABLE[_ex_n]
        _cr_ok = _ex_cr < 0.10
        _frac = {1 / 3: "1/3", 1 / 5: "1/5", 1 / 2: "1/2"}

        def _ex_td(i, j, v):
            if i == j:
                return "<td class='diag'>1</td>"
            if v > 1.0:
                return f"<td class='fav' style='background:rgba(91,70,246,{min(0.34, 0.08 + (v - 1.0) * 0.032):.2f});'>{v:g}</td>"
            return f"<td>{_frac.get(v, f'{v:g}')}</td>"

        with st.container(border=True):
            st.markdown(
                _mt_head("scale", ORANGE, "Choosing a university", "Student compares Fees, Reputation and Location. Answers: Reputation vs Fees = 3, Location vs Fees = 5, Reputation vs Location = 2."),
                unsafe_allow_html=True,
            )
            ex_l, ex_r = st.columns([1.35, 1.0], gap="medium")
            with ex_l:
                head = "".join(f"<th>{n_}</th>" for n_ in _ex_names)
                rows1 = "".join(
                    f"<tr><th class='row-h'>{_ex_names[i]}</th>" + "".join(_ex_td(i, j, _ex[i, j]) for j in range(_ex_n)) + "</tr>"
                    for i in range(_ex_n)
                )
                sums = "".join(f"<td><b>{v:.3f}</b></td>" for v in _ex_cs)
                st.markdown(
                    "<div class='cmp-title'>1 · Pairwise matrix and column sums</div>"
                    f"<table class='res-table pm-table mt-ex'><thead><tr><th class='row-h'></th>{head}</tr></thead><tbody>{rows1}"
                    f"<tr><th class='row-h'>Column sum</th>{sums}</tr></tbody></table>",
                    unsafe_allow_html=True,
                )
                rows2 = "".join(
                    f"<tr><th class='row-h'>{_ex_names[i]}</th>" + "".join(f"<td>{v:.3f}</td>" for v in _ex_norm[i])
                    + f"<td class='pm-w'><span class='mt-wbar'><span class='w-track'><span class='w-fill' style='display:block;width:{_ex_w[i] * 100:.1f}%;background:linear-gradient(90deg,var(--violet),var(--orange));'></span></span><b>{_ex_w[i] * 100:.1f}%</b></span></td></tr>"
                    for i in range(_ex_n)
                )
                st.markdown(
                    "<div class='cmp-title' style='margin-top:14px;'>2 · Normalization and weight average</div>"
                    f"<table class='res-table pm-table mt-ex'><thead><tr><th class='row-h'></th>{head}<th>Weight</th></tr></thead><tbody>{rows2}</tbody></table>"
                    f"<div class='mt-note'>Reputation matters most ({_ex_w[1] * 100:.1f}%), then Location ({_ex_w[2] * 100:.1f}%), then Fees ({_ex_w[0] * 100:.1f}%).</div>",
                    unsafe_allow_html=True,
                )
            with ex_r:
                st.markdown(
                    "<div class='cmp-title'>3 · Consistency check</div>"
                    f"<div class='cc-row'><span>λmax</span><b>{_ex_lmax:.3f}</b></div>"
                    f"<div class='cc-row'><span>CI = (λmax − 3) / 2</span><b>{_ex_ci:.3f}</b></div>"
                    "<div class='cc-row'><span>RI (n = 3)</span><b>0.58</b></div>"
                    f"<div class='cc-row' style='border-bottom:none;'><span>CR = CI / RI</span><b class='{'ok' if _cr_ok else 'warn'}'>{_ex_cr:.3f}</b></div>"
                    + _mt_gauge(
                        _ex_cr, _cr_ok,
                        "Judgments are consistent" if _cr_ok else "CR is above 0.10",
                        "Weights can be used." if _cr_ok else "These comparisons should be revised before using the weights.",
                    )
                    + "<div class='mt-note'>The lecture notes stop before computing CR. Also, they mention both 7 and 2 for Reputation vs Location; this example uses 2, as in the lecture's table.</div>",
                    unsafe_allow_html=True,
                )

    # ---------------------------------------------------------------- TOPSIS
    with tab_top:
        tp_l, tp_r = st.columns([1.5, 1.0], gap="medium")
        with tp_l:
            with st.container(border=True):
                steps_t = [
                    ("Normalize", "Make criteria with different units comparable.", "r<sub>ij</sub> = x<sub>ij</sub> / √(Σ<sub>i</sub> x<sub>ij</sub>²)"),
                    ("Apply AHP weights", "Multiply each normalized value by its criterion weight.", "v<sub>ij</sub> = w<sub>j</sub> · r<sub>ij</sub>"),
                    ("Find the ideal solutions", "A⁺ is the best value per criterion and A⁻ the worst.", "A⁺ = {v<sub>j</sub><sup>+</sup>} &nbsp;·&nbsp; A⁻ = {v<sub>j</sub><sup>−</sup>}"),
                    ("Measure distances", "How far is each company from A⁺ and from A⁻?", "S<sub>i</sub><sup>±</sup> = √Σ(v<sub>ij</sub> − v<sub>j</sub><sup>±</sup>)²"),
                    ("Closeness to the ideal", "Relative closeness; higher is better.", "C<sub>i</sub> = S<sub>i</sub><sup>−</sup> / (S<sub>i</sub><sup>+</sup> + S<sub>i</sub><sup>−</sup>)"),
                    ("Rank", "Sort companies by C<sub>i</sub>. The highest is rank 1.", ""),
                ]
                tl = "".join(
                    f"<div class='mt-tli'><div class='mt-num or'>{i + 1}</div><div class='mt-tlb'><div class='mt-tlt'><b>{t}</b><span>{d}</span></div>"
                    + (f"<div class='mt-formula mt-tlf'>{f}</div>" if f else "")
                    + "</div></div>"
                    for i, (t, d, f) in enumerate(steps_t)
                )
                st.markdown(
                    _mt_head("winner_cup", ORANGE, "TOPSIS in six steps", "Ranks the companies by distance to the ideal and the worst case.")
                    + f"<div class='mt-tl'>{tl}</div>",
                    unsafe_allow_html=True,
                )
        with tp_r:
            with st.container(border=True):
                st.markdown(
                    _mt_head("zap", VIOLET, "Benefit vs cost criteria", "Decides what counts as ideal.")
                    + "<div class='mt-feat'><div><span class='mt-ctype ben'>Benefit ↑</span><span style='margin-top:8px;'>Higher is better.<br><b style='display:inline;'>A⁺ = maximum</b>, <b style='display:inline;'>A⁻ = minimum</b>.</span></div></div>"
                    "<div class='mt-feat'><div><span class='mt-ctype cost'>Cost ↓</span><span style='margin-top:8px;'>Lower is better.<br><b style='display:inline;'>A⁺ = minimum</b>, <b style='display:inline;'>A⁻ = maximum</b>.</span></div></div>"
                    "<div class='mt-note'>The weights from AHP only scale each criterion. TOPSIS does the choosing.</div>",
                    unsafe_allow_html=True,
                )

    # ---------------------------------------------------------------- Criteria
    with tab_crit:
        with st.container(border=True):
            crit_rows = ""
            for k in range(5):
                is_ben = CRITERIA_TYPES[k] == "Benefit"
                try:
                    pct_v = float(display_pcts[k])
                except (TypeError, ValueError):
                    pct_v = 0.0
                crit_rows += (
                    f"<tr><td><b>{esc(CRITERIA[k])}</b></td>"
                    f"<td><span class='mt-ctype {'ben' if is_ben else 'cost'}'>{'Benefit ↑ higher is better' if is_ben else 'Cost ↓ lower is better'}</span></td>"
                    f"<td>{esc(CRITERIA_UNITS[k])}</td>"
                    f"<td><span class='mt-wbar'><span class='w-track'><span class='w-fill' style='display:block;width:{min(100.0, pct_v):.1f}%;background:linear-gradient(90deg,var(--violet),var(--orange));'></span></span><b>{display_pcts[k]}%</b></span></td></tr>"
                )
            st.markdown(
                _mt_head("check", GREEN, "Decision criteria reference", "How each criterion is optimized, measured and weighted right now.")
                + "<table class='res-table' style='margin-top:10px;'><thead><tr><th>Criterion</th><th>Optimization</th><th>Measurement</th><th>Active weight</th></tr></thead>"
                f"<tbody>{crit_rows}</tbody></table>",
                unsafe_allow_html=True,
            )

# White hero text (same dark-purple fade as "Decision overview") on the remaining pages;
# their sizes and spacing stay as they were.
if current_page in ("data", "weights", "results", "methodology"):
    st.markdown(
        """
        <style>
        .stApp .st-key-hero{position:relative !important;overflow:hidden !important;}
        .stApp .st-key-hero::before{
          content:"";position:absolute;inset:0;z-index:0;pointer-events:none;
          background:linear-gradient(90deg,rgba(64,36,120,.92) 0%,rgba(64,36,120,.78) 42%,rgba(64,36,120,0) 72%);
        }
        .stApp .st-key-hero .page-head{position:relative !important;z-index:1 !important;}
        .stApp .st-key-hero .page-title,.stApp .st-key-hero .page-sub{color:#FFFFFF !important;}
        .stApp .st-key-hero .page-kicker{color:#FFFFFF !important;border:1px solid rgba(255,255,255,.7) !important;background:rgba(255,255,255,.14) !important;}
        </style>
        """,
        unsafe_allow_html=True,
    )

# =====================================================================
# ALL OTHER PAGES: use the same top spacing as "Decision overview" (the dashboard
# keeps its own rule above). Applies on wide screens only.
# =====================================================================
if current_page in ("data", "weights", "results", "methodology"):
    st.markdown(
        """
        <style>
        .block-container {
          padding-top: 0.15rem !important;
          margin-top: -1.45rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =====================================================================
# DASHBOARD KPI CARDS: one clean, consistent design (accent colour per card)
# Kept at the end of the script so it replaces the older stacked tweaks.
# =====================================================================
if current_page == "dashboard":
    st.markdown(
        """
        <style>
        __P__:nth-child(1){--acc:#7C3AED;--acc-d:#5B21B6;--acc-bg:#F4EEFF;--acc-line:#E2D5FB;--acc-rgb:124,58,237;}
        __P__:nth-child(2){--acc:#2563EB;--acc-d:#1E40AF;--acc-bg:#EAF2FF;--acc-line:#CFE0FB;--acc-rgb:37,99,235;}
        __P__:nth-child(3){--acc:#10B981;--acc-d:#047857;--acc-bg:#E8F8F1;--acc-line:#C3EADA;--acc-rgb:16,185,129;}
        __P__:nth-child(4){--acc:#F97316;--acc-d:#C2410C;--acc-bg:#FFF2E6;--acc-line:#FBD9B8;--acc-rgb:249,115,22;}
        __P__.warn:nth-child(3){--acc:#F97316;--acc-d:#C2410C;--acc-bg:#FFF2E6;--acc-line:#FBD9B8;--acc-rgb:249,115,22;}
        __P__.warn:nth-child(4){--acc:#EF4444;--acc-d:#B91C1C;--acc-bg:#FEEEEE;--acc-line:#F8CDCD;--acc-rgb:239,68,68;}
        __P__.quiet:nth-child(3){--acc:#94A3B8;--acc-d:#64748B;--acc-bg:#F3F5F9;--acc-line:#E2E8F0;--acc-rgb:148,163,184;}

        __P__:nth-child(n){
          position:relative !important;overflow:hidden !important;display:flex !important;align-items:center !important;
          gap:18px !important;min-height:128px !important;padding:18px 22px 18px 28px !important;
          background:linear-gradient(135deg,var(--acc-bg) 0%,#FFFFFF 64%) !important;
          border:1px solid var(--acc-line) !important;border-bottom:1px solid var(--acc-line) !important;
          border-radius:20px !important;
          box-shadow:0 10px 24px rgba(var(--acc-rgb),.10),0 1px 2px rgba(30,27,75,.04) !important;
        }
        __P__:nth-child(n)::before{
          content:"";position:absolute;left:0;top:20px;bottom:20px;width:5px;border-radius:0 6px 6px 0;
          background:linear-gradient(180deg,var(--acc),var(--acc-d));z-index:2;
        }
        __P__:nth-child(n)::after{
          content:"";position:absolute;left:auto;bottom:auto;right:-34px;top:-34px;width:130px;height:130px;
          border-radius:50%;background:radial-gradient(circle,rgba(var(--acc-rgb),.16) 0%,rgba(var(--acc-rgb),0) 70%) !important;
          pointer-events:none;z-index:0;
        }
        __P__:nth-child(n) > *{position:relative;z-index:1;}
        __P__:nth-child(n) .stat-icon{
          flex:0 0 auto;width:66px !important;height:66px !important;border-radius:18px !important;
          background:linear-gradient(145deg,#FFFFFF 0%,var(--acc-bg) 100%) !important;
          border:1px solid var(--acc-line) !important;
          box-shadow:0 8px 16px rgba(var(--acc-rgb),.18),inset 0 1px 0 #fff !important;
          display:flex !important;align-items:center;justify-content:center;
        }
        __P__:nth-child(n) .stat-icon svg{width:34px !important;height:34px !important;}
        __P__:nth-child(n) > div:last-child{
          position:static !important;display:flex !important;flex-direction:column !important;min-width:0;gap:0 !important;
          transform:none !important;top:auto !important;margin:0 !important;
        }
        __P__:nth-child(n) .stat-lbl{
          order:0 !important;position:static !important;margin:0 0 2px 0 !important;
          font-size:12px !important;font-weight:800 !important;letter-spacing:.09em !important;text-transform:uppercase !important;
          color:var(--acc-d) !important;
        }
        __P__:nth-child(n) .stat-val,__P__:nth-child(n) .stat-val.good{
          order:1 !important;position:static !important;margin:0 !important;
          font-size:44px !important;line-height:1.05 !important;font-weight:800 !important;letter-spacing:-.02em !important;
          color:#1E1B4B !important;font-variant-numeric:tabular-nums;
        }
        __P__:nth-child(n) .stat-sub{
          order:2 !important;position:static !important;top:auto !important;margin:5px 0 0 0 !important;
          font-size:13px !important;font-weight:500 !important;line-height:1.35 !important;color:#6B6785 !important;white-space:normal !important;
        }
        __P__:nth-child(n) .kpi-badge{display:none !important;}

        /* Criteria weights | Final ranking | Recommended supplier: one height, one top, equal gaps */
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row1 [data-testid="stHorizontalBlock"]{gap:16px !important;align-items:stretch !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row1 .dc-card.dc-card.dc-card{
          height:300px !important;min-height:300px !important;max-height:300px !important;
          width:100% !important;margin:0 !important;box-sizing:border-box !important;
        }

        /* Even vertical rhythm on the dashboard: header | KPI cards | row 1 | row 2, 16px between each
           (same 16px as the gaps between cards side by side). Style-only helper blocks under the header
           are hidden so they can not add random extra gaps; the header itself is untouched. */
        html body .stApp .block-container > [data-testid="stVerticalBlock"]{gap:16px !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-hero ~ [data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] [data-testid="stMarkdownContainer"] > style:only-child),
        html body .stApp:has(.st-key-dc_row1) *:has(> .st-key-hero) ~ [data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] [data-testid="stMarkdownContainer"] > style:only-child){display:none !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-hero{margin-bottom:0 !important;}
        html body .stApp:has(.st-key-dc_row1) .status-strip{margin:0 !important;top:0 !important;position:relative !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row1,
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2{margin-top:0 !important;margin-bottom:0 !important;}
        /* Card spacing: the same 20px between cards, side by side and top to bottom.
           Streamlit gives markdown blocks a -16px bottom margin, which cancelled the row gap
           and made the rows touch, so it is reset for the dashboard cards. */
        html body .stApp:has(.st-key-dc_row1) [data-testid="stMarkdownContainer"]:has(.dc-card),
        html body .stApp:has(.st-key-dc_row1) [data-testid="stMarkdownContainer"]:has(.status-strip){margin-bottom:0 !important;}
        html body .stApp:has(.st-key-dc_row1) .block-container > [data-testid="stVerticalBlock"]{gap:20px !important;}
        html body .stApp:has(.st-key-dc_row1) .status-strip.status-strip{gap:20px !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row1 [data-testid="stHorizontalBlock"],
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 [data-testid="stHorizontalBlock"]{gap:20px !important;}
        /* "View details" / "View analysis" sit beside the switch icon instead of under it */
        html body .stApp .st-key-dc_wts .st-key-dash_edit_weights,
        html body .stApp .st-key-dc_rank .st-key-dash_full_analysis{right:54px !important;}
        /* Key insights: each line on a soft white panel so it reads clearly over the picture */
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins{
          background:rgba(255,255,255,0.90) !important;border:1px solid #E6E0F5 !important;border-radius:12px !important;
          box-shadow:0 3px 10px rgba(30,27,75,.08) !important;padding:9px 12px !important;margin-top:9px !important;
          align-items:center !important;font-size:14px !important;font-weight:700 !important;
        }
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins span{
          color:#14112E !important;text-shadow:none !important;
        }
        /* Key insights: one accent colour per line, tinted glass so the picture shows through */
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins:nth-of-type(2){background:linear-gradient(90deg,rgba(237,233,254,.96),rgba(255,255,255,.78)) !important;
          border:1px solid rgba(255,255,255,.9) !important;border-left:5px solid #7C3AED !important;box-shadow:0 6px 16px #7C3AED33 !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins:nth-of-type(2) i{background:linear-gradient(135deg,#7C3AED,#A78BFA) !important;color:#fff !important;box-shadow:0 3px 8px #7C3AED66 !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins:nth-of-type(3){background:linear-gradient(90deg,rgba(255,237,213,.96),rgba(255,255,255,.78)) !important;
          border:1px solid rgba(255,255,255,.9) !important;border-left:5px solid #EA580C !important;box-shadow:0 6px 16px #EA580C33 !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins:nth-of-type(3) i{background:linear-gradient(135deg,#EA580C,#FBBF24) !important;color:#fff !important;box-shadow:0 3px 8px #EA580C66 !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins:nth-of-type(4){background:linear-gradient(90deg,rgba(209,250,229,.96),rgba(255,255,255,.78)) !important;
          border:1px solid rgba(255,255,255,.9) !important;border-left:5px solid #0D9488 !important;box-shadow:0 6px 16px #0D948833 !important;}
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins .dc-ins:nth-of-type(4) i{background:linear-gradient(135deg,#0D9488,#34D399) !important;color:#fff !important;box-shadow:0 3px 8px #0D948866 !important;}
        /* Key insights: same soft border as Criteria weights and Final ranking */
        html body .stApp:has(.st-key-dc_row1) .st-key-dc_row2 .dc-card.keyins{
          border:1px solid #EEEAF5 !important;border-radius:16px !important;
          box-shadow:0 5px 18px rgba(60,40,140,.06) !important;
        }
        </style>
        """.replace("__P__", "html body .stApp:has(.st-key-dc_row1) .status-strip .status-cell"),
        unsafe_allow_html=True,
    )

# =====================================================================
# SAME TOP SPACING ON EVERY SECTION (matches the dashboard, sidebar open or closed)
# =====================================================================
st.markdown(
    """
    <style>
    html body .stApp .block-container {
      padding-top: 0 !important;
      margin-top: -2rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# FILL THE WINDOW ON EVERY PAGE
# =====================================================================
# Below 1600px wide the whole app is scaled to 85% (see the .stApp zoom rule above). The matching "make the
# scroll area taller by 1/0.85" rule only existed inside the dashboard block, so on every other page the
# scroll area stopped at ~85% of the window height: an empty band at the bottom and content cut off mid-page.
st.markdown(
    """
    <style>
    @media (min-width: 1100px) and (max-width: 1599px) {
      [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        height: calc(100vh / 0.85) !important; max-height: calc(100vh / 0.85) !important;
        overflow-y: auto !important; overflow-x: hidden !important;
      }
      [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
        min-height: calc(100vh / 0.85) !important; height: auto !important;
      }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# FIT EVERY PAGE TO THE WINDOW (no scrolling)
# =====================================================================
# One small script measures how tall the page content is against the window and scales only the content
# area (.block-container) so it "just fits":
#   - Decision dashboard: zoom OUT only (never enlarged).
#   - Company data / Weights & comparisons / Results & ranking / Methodology: zoom IN only, when the page is
#     shorter than the window (up to MAX_ZOOM_IN). They are never shrunk.
# It re-checks on window / sidebar resize and whenever the page content changes. Below 1100px wide it does nothing.
components.html(
    '''
    <script>
    (function() {
      const win = window.parent, doc = win.document;
      if (win.__dashFit) { try { win.__dashFit.stop(); } catch (e) {} }
      const MIN_ZOOM = 0.5;       // dashboard only: never shrink below this; the page scrolls instead
      const MAX_ZOOM_IN = 1.3;    // how far the non-dashboard pages may be enlarged
      let timer = null, ro = null, mo = null, watched = null;

      function mainEl() {
        return doc.querySelector('[data-testid="stMain"]') || doc.querySelector('section.main');
      }
      function clear(bc) {
        bc.style.removeProperty('zoom');
        bc.style.removeProperty('max-width');
        bc.style.removeProperty('box-sizing');
      }
      function apply(bc, z) {
        if (Math.abs(z - 1) < 0.001) { clear(bc); return; }
        bc.style.setProperty('zoom', z.toFixed(4), 'important');
        bc.style.setProperty('max-width', 'none', 'important');
        bc.style.setProperty('box-sizing', 'border-box', 'important');
      }
      function fits(main, bc, z) {
        apply(bc, z);
        return main.scrollHeight <= main.clientHeight + 1;
      }
      function fit() {
        const main = mainEl();
        if (!main) return;
        const bc = main.querySelector('.block-container');
        if (!bc) return;
        if (watched !== main && ro) { ro.disconnect(); ro.observe(main); watched = main; }
        clear(bc);                                    // always measure from the natural size
        if (win.innerWidth < 1100) return;
        const isDash = !!main.querySelector('.st-key-dc_row1');
        const maxZ = isDash ? 1 : MAX_ZOOM_IN;        // dashboard: zoom out only
        let lo, hi;
        if (fits(main, bc, 1)) {
          if (maxZ <= 1) { clear(bc); return; }      // already fits, nothing to enlarge
          if (fits(main, bc, maxZ)) return;           // fits even at the maximum zoom-in: keep it
          lo = 1; hi = maxZ;                          // lo fits, hi does not
        } else {
          clear(bc);                                  // taller than the window: leave it at normal size
          if (!isDash) return;                        // the other pages are only ever zoomed IN
          if (!fits(main, bc, MIN_ZOOM)) { apply(bc, MIN_ZOOM); return; }   // dashboard: too tall even at the minimum
          lo = MIN_ZOOM; hi = 1;
        }
        for (let i = 0; i < 9; i++) {                 // find the largest zoom that still fits
          const mid = (lo + hi) / 2;
          if (fits(main, bc, mid)) lo = mid; else hi = mid;
        }
        let z = lo * 0.997;                           // tiny margin so rounding never shows a scrollbar
        if (!fits(main, bc, z)) z = lo * 0.99;
        apply(bc, z);
      }
      function schedule() {
        clearTimeout(timer);
        timer = setTimeout(function () {
          fit();
          setTimeout(fit, 350);                       // once more after fonts / charts settle
        }, 60);
      }
      function stop() {
        clearTimeout(timer);
        if (ro) ro.disconnect();
        if (mo) mo.disconnect();
        win.removeEventListener('resize', schedule);
        const main = mainEl(), bc = main && main.querySelector('.block-container');
        if (bc) clear(bc);
      }

      win.addEventListener('resize', schedule);
      if (win.ResizeObserver) { ro = new win.ResizeObserver(schedule); }
      mo = new win.MutationObserver(schedule);       // childList only, so our own style changes never re-trigger it
      mo.observe(doc.body, { childList: true, subtree: true });
      win.__dashFit = { stop: stop };
      schedule();
    })();
    </script>
    ''',
    height=0,
    width=0,
)
# the helper iframe is 0px tall but would still take a row gap (and add to the page height): take it out of the layout flow
st.markdown(
    "<style>[data-testid='stElementContainer']:has(iframe[height='0']),"
    ".element-container:has(iframe[height='0']){position:absolute !important;width:0 !important;height:0 !important;overflow:hidden !important;margin:0 !important;}</style>",
    unsafe_allow_html=True,
)
