import html
import re
from datetime import datetime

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
                     # structured copies of the same result, so the UI doesn't have to parse strings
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


def run_pipeline(df: pd.DataFrame, crit_matrix: np.ndarray, crit_types: list[str]):
    if HAS_SRC_ALGORITHMS:
        return run_full_dss_pipeline(df, crit_matrix, crit_types, company_col="Company")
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
  width: 318px !important;
  min-width: 318px !important;
  max-width: 318px !important;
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

/* Active filled progress bar (BaseWeb sets inline background: linear-gradient(... rgb(255, 75, 75) / rgb(255, 43, 43) ...)) */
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

/* Active radio tab pill */
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
  background: #FFFFFF !important;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08) !important;
}

/* Outer radio circle */
div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
  border: 2px solid #CBD5E1 !important;
  background-color: #FFFFFF !important;
  width: 16px !important;
  height: 16px !important;
}

/* Selected outer radio circle (overrides BaseWeb inline rgb(255, 75, 75) / rgb(255, 43, 43)) */
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child,
div[data-testid="stRadio"] [style*="255, 75, 75"],
div[data-testid="stRadio"] [style*="255, 43, 43"],
div[data-testid="stRadio"] [style*="#ff4b4b" i] {
  border-color: #F97316 !important;
  background-color: #F97316 !important;
  background: #F97316 !important;
}

/* Selected inner dot */
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child > div {
  background-color: #FFFFFF !important;
  background: #FFFFFF !important;
  width: 6px !important;
  height: 6px !important;
}

/* Radio label text */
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

/* Attach the Streamlit slider cleanly to the bottom of the header card */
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
  width: 318px !important;
  min-width: 318px !important;
  max-width: 318px !important;
  flex: 0 0 318px !important;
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
    # best value per column: lowest for Cost criteria, highest for Benefit criteria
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
res = run_pipeline(active_df, crit_matrix, CRITERIA_TYPES)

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
# NEXUS VISUAL REFRESH — inspired by the supplied reference
# Keeps the existing AHP/TOPSIS calculations, controls and navigation.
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
  width:300px !important;min-width:300px !important;max-width:300px !important;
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
/* soft, warm project header */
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
/* KPI strip: crisp white panels with restrained accents */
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
/* recommendation becomes the visual focal point */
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
/* white ranking, weight and analytics cards */
.q-card,.rank-card,[data-testid="stVerticalBlockBorderWrapper"]{
  border-color:#EAE6EF !important;border-radius:16px !important;
  box-shadow:0 5px 18px rgba(40,30,60,.045) !important;
}
.cmp-title{color:#29223A !important;}
.cmp-sub{color:#82798D !important;}
.st-key-wcard .q-card{box-shadow:0 5px 18px rgba(40,30,60,.045) !important;}
/* controls and data tables */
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
    radial-gradient(ellipse 140% 13% at 25% 104%,#F59E0B 0%,#EA580C 48%,rgba(234,88,12,0) 72%),
    linear-gradient(180deg,#3B1C5F 0%,#2D1553 55%,#26124A 100%) !important;
  border:0 !important;border-radius:0 !important;margin:0 !important;box-shadow:none !important;
  width:300px !important;min-width:300px !important;max-width:300px !important;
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
        # the hidden marker spans would otherwise each take a full row gap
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
        # only worth showing when something is off
        st.caption("Engine: built-in fallback (src.algorithms not found)")


# =====================================================================
# MAIN PAGE HEADER
# =====================================================================
current_page = st.session_state["active_page"]
PAGE_HEADINGS = {
    "dashboard": ("Decision overview", "Multi-criteria decision system • AHP + TOPSIS"),
    "data": ("Shipping company data", "Workspace · Alternatives & performance data"),
    "weights": ("Criteria & weighting", "Analysis · AHP pairwise comparisons"),
    "results": ("Results & final ranking", "Decision output · AHP + TOPSIS"),
    "methodology": ("How the decision is made", "Guide · Decision methodology"),
}
page_title, page_kicker = PAGE_HEADINGS.get(current_page, PAGE_HEADINGS["dashboard"])

is_dash = current_page == "dashboard"
with st.container(key="hero"):
    h_left, h_right = st.columns([3.1, 1.15], vertical_alignment="center")
    with h_left:
        chip = ""
        # compact hero + attached status strip (dashboard and data pages)
        compact_css = (
            "<style>"
            ".st-key-hero{padding:16px 26px 18px 26px !important;}"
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
        ) if current_page in ("dashboard", "data") else ""
        # other inner pages: compact, rounded, free-standing hero
        inner_css = ""
        if current_page not in ("dashboard", "data"):
            inner_css = (
                "<style>.st-key-hero{padding:16px 26px 20px 26px !important;border-radius:20px !important;margin-bottom:12px;}"
                ".st-key-hero .page-title{font-size:28px !important;}</style>"
            )
        if current_page in ("weights", "methodology", "results"):
            # one shared compact hero for the three analysis pages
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
            f"{compact_css}{inner_css}{dash_css}<div class='page-head'><div>"
            f"<div class='page-kicker'>{page_kicker}</div>"
            f"<div class='hero-title-row'><h1 class='page-title'>{page_title}</h1>{chip}</div>"
            f"<p class='page-sub'>{PAGE_SUBTITLES.get(current_page, PAGE_SUBTITLES['dashboard'])}</p>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
    with h_right:
        with st.container(key="calc"):
            if st.button("▶  Calculate results", key="btn_calc_now", use_container_width=True):
                st.session_state["last_calc_label"] = now_label()
                st.session_state["saved_status"] = "Results recalculated"
                st.toast(f"Updated! Top partner: {winner_company}", icon="🏆")
        st.markdown(
            f"<div class='last-run'>Last run {esc(st.session_state['last_calc_label'])}</div>",
            unsafe_allow_html=True,
        )

if excluded_companies:
    st.warning("Excluded from the calculation (missing or negative values): " + ", ".join(excluded_companies))

# =====================================================================
# VIEW 1: DECISION DASHBOARD
# =====================================================================
if current_page == "dashboard":
    # Dashboard-only compact canvas: fit the full decision view on one desktop screen.
    st.markdown(
        """
        <style>
        /* Tighten the dashboard canvas without changing the other pages. */
        @media (min-width: 1100px) {
          .block-container {
            padding-top: .35rem !important;
            padding-bottom: .25rem !important;
          }
          .st-key-hero {
            padding: 11px 22px !important;
            margin-bottom: 7px !important;
          }
          .st-key-hero .page-title { font-size: 25px !important; }
          .st-key-hero .page-sub { font-size: 11.5px !important; }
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
          .st-key-hero { padding: 8px 18px !important; }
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
        f"Both rank {esc(winner_company)} first" if methods_agreed
        else f"AHP: {esc(ahp_top1)} · TOPSIS: {esc(topsis_top1)}"
    )
    qbg, qbd, qcol = ("#F1F5F9", "#E2E8F0", "#94A3B8") if slider_mode else ("#ECFDF5", "#A7F3D0", "#059669")
    st.markdown(
        f"<div class='status-strip'>"
        f"<div class='status-cell'><div class='stat-icon' style='background:#EEF2FF;border:1px solid #C7D2FE;'>{icon('db', color='#4F46E5', size=20)}</div>"
        f"<div><div class='stat-lbl'>Alternatives</div><div class='stat-val'>{len(active_df)}</div>"
        f"<div class='stat-sub'>shipping companies</div></div></div>"
        f"<div class='status-cell'><div class='stat-icon' style='background:#F0F9FF;border:1px solid #BAE6FD;'>{icon('swap', color='#0284C7', size=20)}</div>"
        f"<div><div class='stat-lbl'>Criteria</div><div class='stat-val'>{len(CRITERIA)}</div>"
        f"<div class='stat-sub'>{n_cost} cost · {n_benefit} benefit</div></div></div>"
        f"<div class='{cr_cell_cls}'><div class='stat-icon' style='background:{qbg};border:1px solid {qbd};'>{icon('check', color=qcol, size=20)}</div>"
        f"<div><div class='stat-lbl'>Consistency ratio</div><div class='stat-val'>{cr_val_html}</div>"
        f"<div class='stat-sub'>{esc(cr_note)}</div></div></div>"
        f"<div class='status-cell{'' if methods_agreed else ' warn'}'><div class='stat-icon' style='background:#FFFBEB;border:1px solid #FDE68A;'>{icon('shield', color='#D97706', size=20)}</div>"
        f"<div><div class='stat-lbl'>AHP and TOPSIS</div><div class='{agree_cls}'>{agree_txt}</div>"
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
            f"<span class='stab' title='Smallest weight shift that would change the recommended supplier' "
            f"style='display:inline-block;font-size:11.5px;font-weight:800;color:{st_fg};"
            f"background:{st_bg};border:1px solid {st_bd};border-radius:999px;padding:3px 12px;'>{st_lbl}</span>"
        )
    _ru_name = str(ranked_df.iloc[1]["Company"]) if len(ranked_df) > 1 else ""
    _lead_pts = max(0.0, winner_topsis - float(ranked_df.iloc[1]["TOPSIS_Score"])) if len(ranked_df) > 1 else 0.0

    # ---------------- Compact one-screen dashboard grid (mockup match) ----------------
    st.markdown(
        """
        <style>
        /* hero */
        .st-key-hero{background:linear-gradient(110deg,#EEE9FB 0%,#F6F2FC 55%,#FBF6F4 100%) !important;border:0 !important;
          border-radius:18px !important;box-shadow:0 4px 18px rgba(80,60,160,.06) !important;
          padding:14px 26px 14px 26px !important;margin-bottom:12px !important;overflow:visible !important;height:auto !important;min-height:0 !important;}
        .st-key-hero .page-head{min-height:0 !important;}
        .st-key-hero .page-kicker{background:rgba(255,255,255,.7) !important;color:#2B2160 !important;border:1px solid #E4DDF5 !important;
          font-size:11px !important;font-weight:800 !important;letter-spacing:.1em !important;padding:5px 12px !important;border-radius:999px !important;}
        .st-key-hero .page-title{font-size:34px !important;color:#1E1B4B !important;font-family:'Plus Jakarta Sans',sans-serif !important;}
        .st-key-hero .page-sub{font-size:13.5px !important;color:#5B5675 !important;white-space:normal !important;padding-bottom:2px !important;}
        .st-key-hero .last-run{display:none !important;}
        .st-key-calc .stButton>button{min-height:46px !important;background:linear-gradient(90deg,#FB923C,#F97316) !important;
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
        .stApp .status-cell.warn:nth-child(n) .stat-sub{color:#C2410C !important;}
        .stApp [data-testid="stMain"] [data-testid="stVerticalBlock"]{gap:.7rem !important;}
        /* cards */
        .dc-card{background:#fff;border:1px solid #EEEAF5;border-radius:16px;padding:16px 20px;
          box-shadow:0 5px 18px rgba(60,40,140,.06);box-sizing:border-box;font-family:'Plus Jakarta Sans','Inter',sans-serif;}
        .dc-title{font-size:17px;font-weight:800;color:#1E1B4B;display:flex;align-items:center;gap:9px;}
        .dc-sub{font-size:12.5px;color:#7A7690;margin:2px 0 8px 0;}
        .st-key-dc_row1 [data-testid="stHorizontalBlock"],
        .st-key-dc_row2 [data-testid="stHorizontalBlock"]{gap:16px !important;align-items:flex-start !important;}
        .st-key-dc_row1 .dc-card{height:276px;overflow:hidden;}
        .st-key-dc_row2 .dc-card{height:226px;overflow:hidden;}
        .st-key-dc_row1,.st-key-dc_row2{margin:0 !important;}
        .st-key-dc_wts,.st-key-dc_rank{position:relative;}
        .st-key-dc_wts .st-key-dash_edit_weights,.st-key-dc_rank .st-key-dash_full_analysis{
          position:absolute;top:14px;right:18px;width:128px;z-index:3;}
        .st-key-dc_wts .st-key-dash_edit_weights button,.st-key-dc_rank .st-key-dash_full_analysis button{
          height:30px !important;min-height:30px !important;padding:0 12px !important;border-radius:999px !important;
          border:0 !important;background:#EEEAFE !important;box-shadow:none !important;}
        .st-key-dc_wts .st-key-dash_edit_weights button p,.st-key-dc_rank .st-key-dash_full_analysis button p{
          font-size:12.5px !important;font-weight:700 !important;color:#4C3BCF !important;margin:0 !important;line-height:1 !important;}
        /* donut */
        .dc-donut-wrap{display:flex;align-items:center;gap:22px;padding:2px 0 0 4px;}
        .dc-donut{width:158px;height:158px;border-radius:50%;flex-shrink:0;position:relative;}
        .dc-donut-c{position:absolute;inset:30px;background:#fff;border-radius:50%;display:flex;flex-direction:column;
          align-items:center;justify-content:center;text-align:center;box-shadow:inset 0 0 0 1px #F1EFF6;}
        .dc-donut-c b{font-size:26px;line-height:1;font-weight:800;color:#1E1B4B;font-variant-numeric:tabular-nums;}
        .dc-donut-c small{font-size:11.5px;color:#7A7690;font-weight:600;margin-top:4px;line-height:1.1;}
        .dc-legend{flex:1;min-width:0;display:flex;flex-direction:column;gap:9px;padding-right:2px;}
        .dc-leg-row{display:grid;grid-template-columns:12px 76px minmax(0,1fr) 38px;align-items:center;gap:9px;font-size:14px;color:#1E1B4B;}
        .dc-dot{width:12px;height:12px;border-radius:50%;flex-shrink:0;}
        .dc-leg-row .n{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:600;}
        .dc-leg-row .v{font-weight:800;font-variant-numeric:tabular-nums;text-align:right;}
        .dc-leg-bar{height:6px;border-radius:999px;background:#F1EFF6;overflow:hidden;}
        .dc-leg-bar i{display:block;height:100%;border-radius:999px;}
        /* ranking */
        .dc-rk-list{max-height:184px;overflow-y:auto;margin-top:4px;scrollbar-width:thin;}
        .dc-rk{display:grid;grid-template-columns:30px minmax(0,1fr) 62px;align-items:center;gap:12px;padding:6px 8px;
          border-top:1px solid #F1EFF6;}
        .dc-rk:first-child{border-top:0;}
        .dc-rk.first{background:linear-gradient(90deg,#FFF6E3 0%,rgba(255,246,227,0) 100%);border-radius:12px;border-top:0;}
        .dc-rk.first + .dc-rk{border-top:0;}
        .dc-rk .num{width:30px;height:30px;border-radius:50%;background:#EEF0FD;color:#4F46E5;font-size:13px;font-weight:800;
          display:flex;align-items:center;justify-content:center;}
        .dc-rk .num.t1{background:#FCE7A8;color:#B45309;}
        .dc-rk .nm{font-size:15.5px;font-weight:800;color:#1E1B4B;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
        .dc-rk .bar{height:5px;border-radius:999px;background:#F1EFF6;margin-top:5px;overflow:hidden;}
        .dc-rk .bar i{display:block;height:100%;border-radius:999px;background:#C7CDF5;}
        .dc-rk.first .bar i{background:linear-gradient(90deg,#FBBF24,#F97316);}
        .dc-rk .sc{font-size:14.5px;font-weight:800;text-align:center;border-radius:10px;padding:5px 0;
          background:#E8EEFF;color:#3B4FD0;font-variant-numeric:tabular-nums;}
        .dc-rk.first .sc{background:#DDF7EA;color:#059669;}
        /* winner */
        .dc-win{background:linear-gradient(180deg,#FFF7EC 0%,#FFF1DF 100%) !important;border:1.5px solid #F6B766 !important;text-align:center;
          display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;}
        .dc-win .rib{font-size:14px;font-weight:800;color:#6B3F00;background:#FBC93D;padding:4px 18px;border-radius:5px;}
        .dc-win .nm{font-size:26px;font-weight:800;color:#fff;background:linear-gradient(90deg,#5B2FD4,#6D3BE0);
          padding:7px 20px;border-radius:14px;max-width:100%;box-sizing:border-box;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
        .dc-win .sc{font-size:16px;font-weight:800;color:#1E1B4B;}
        .dc-win .sc b{color:#F97316;font-size:21px;}
        .dc-win .meta{font-size:12px;color:#7A7690;}
        .dc-win .stab{max-width:100%;line-height:1.3;}
        /* comparison chart */
        .dc-lg{display:flex;gap:16px;font-size:12.5px;color:#1E1B4B;margin:0 0 4px 2px;}
        .dc-lg i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px;}
        .dc-plotwrap{position:relative;margin:8px 0 0 38px;height:112px;}
        .dc-grid{position:absolute;left:0;right:0;height:0;border-top:1px solid #EEEAF5;}
        .dc-grid span{position:absolute;left:-38px;top:-8px;width:30px;text-align:right;font-size:11.5px;color:#4B4766;}
        .dc-grid.base{border-top:1px solid #CFCADB;}
        .dc-bars{position:absolute;inset:0;display:flex;align-items:flex-end;justify-content:space-around;}
        .dc-grp{flex:1;display:flex;justify-content:center;align-items:flex-end;height:100%;}
        .dc-pair{display:flex;align-items:flex-end;justify-content:center;gap:4px;height:100%;width:100%;max-width:124px;}
        .dc-b{flex:0 1 54px;min-width:12px;border-radius:7px 7px 0 0;position:relative;}
        .dc-b span{position:absolute;top:-17px;left:50%;transform:translateX(-50%);font-size:12.5px;font-weight:700;color:#1E1B4B;}
        .dc-b.a{background:linear-gradient(180deg,#9F86F7,#7C5CF2);}
        .dc-b.t{background:linear-gradient(180deg,#FDBA4D,#F97316);}
        .dc-xl{display:flex;margin:6px 0 0 38px;}
        .dc-xl div{flex:1;text-align:center;font-size:13px;font-weight:700;color:#1E1B4B;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
        .dc-xl div.w{color:#C2410C;}
        .dc-xl div.w::before{content:"\2605 ";color:#F59E0B;}
        /* insights */
        .dc-ins-head{border-bottom:1px solid #F1EFF6;padding-bottom:10px;margin-bottom:6px;}
        .dc-ins{display:flex;gap:12px;align-items:flex-start;font-size:13px;color:#1E1B4B;line-height:1.35;margin-top:14px;}
        .dc-ins i{flex-shrink:0;width:22px;height:22px;border-radius:50%;background:#10B981;color:#fff;font-size:12px;
          font-style:normal;font-weight:800;display:flex;align-items:center;justify-content:center;}
        .dc-ins i.warn{background:#F59E0B;}
        .dc-ins i.info{background:#6366F1;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    _pal = CRITERIA_ACCENTS + ["#A78BFA", "#64748B"]  # same colours as the Weights page
    _pcts = [float(v) for v in display_pcts]
    _tot = max(sum(_pcts), 1e-9)
    _acc, _stops = 0.0, []
    for _i, _p in enumerate(_pcts):
        _a0, _a1 = _acc / _tot * 100, (_acc + _p) / _tot * 100
        _stops.append(f"{_pal[_i % len(_pal)]} {_a0:.2f}% {_a1:.2f}%")
        _acc += _p
    donut_css = f"conic-gradient({', '.join(_stops)})"
    _pmax = max(_pcts) if _pcts else 1.0
    legend_html = "".join(
        f"<div class='dc-leg-row'><span class='dc-dot' style='background:{_pal[i % len(_pal)]};'></span>"
        f"<span class='n'>{esc(CRITERIA_SHORT[i])}</span>"
        f"<span class='dc-leg-bar'><i style='width:{_pcts[i] / max(_pmax, 1e-9) * 100:.0f}%;background:{_pal[i % len(_pal)]};'></i></span>"
        f"<span class='v'>{_pcts[i]:.0f}%</span></div>"
        for i in range(len(CRITERIA))
    )
    _top_i = max(range(len(_pcts)), key=lambda k: _pcts[k])
    donut_center = f"<div class='dc-donut-c'><b>{_pcts[_top_i] / _tot * 100:.0f}%</b><small>{esc(CRITERIA_SHORT[_top_i])}<br>weighs most</small></div>"

    rank_rows = []
    _top_sc = max(float(ranked_df["TOPSIS_Score"].max()), 1e-9)
    for _, r_row in ranked_df.iterrows():
        rk = int(r_row["Display_Rank"])
        cls_first = " first" if rk == 1 else ""
        _sc = float(r_row["TOPSIS_Score"])
        rank_rows.append(
            f"<div class='dc-rk{cls_first}'><div class='num{' t1' if rk == 1 else ''}'>{rk}</div>"
            f"<div><div class='nm' title='{esc(str(r_row['Company']))}'>{esc(str(r_row['Company']))}</div>"
            f"<div class='bar'><i style='width:{max(_sc, 0.0) / _top_sc * 100:.0f}%;'></i></div></div>"
            f"<div class='sc'>{_sc:.2f}</div></div>"
        )

    _mx = max(float(ranked_df["AHP_Score"].max()), float(ranked_df["TOPSIS_Score"].max()), 1e-9)
    _ymax = max(0.2, float(np.ceil(_mx * 1.08 / 0.2 - 1e-9) * 0.2))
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
        _is_w = str(r_row["Company"]) == str(winner_company)
        bar_labels.append(
            f"<div class='{'w' if _is_w else ''}' title='{esc(str(r_row['Company']))}'>{esc(str(r_row['Company']))}</div>"
        )

    _top2 = sorted(range(len(_pcts)), key=lambda k: -_pcts[k])[:2]
    _top2_sum = sum(_pcts[k] for k in _top2) / _tot * 100
    _ru_name = str(ranked_df.iloc[1]["Company"]) if len(ranked_df) > 1 else ""
    _lead_pts = max(0.0, winner_topsis - float(ranked_df.iloc[1]["TOPSIS_Score"])) if len(ranked_df) > 1 else 0.0
    # each insight is (icon kind, text): ok = green check, warn = amber "!", info = indigo "i"
    _insights = [
        ("ok", f"{esc(winner_company)} ranks first in both AHP and TOPSIS.")
        if methods_agreed else
        ("warn", f"AHP favours {esc(ahp_top1)} while TOPSIS favours {esc(topsis_top1)}.")
    ]
    if st.session_state["weight_mode"] != "Sliders (100%)" and float(crit_cr) >= 0.10:
        _insights.append(("warn", f"Pairwise comparisons are inconsistent (CR {float(crit_cr):.2f}). Review them before relying on the weights."))
    _insights.append((
        "info",
        f"Main criteria: {esc(CRITERIA_SHORT[_top2[0]])} and {esc(CRITERIA_SHORT[_top2[1]])} "
        f"({_top2_sum:.1f}% combined).",
    ))
    if _ru_name:
        _insights.append(("ok", f"{esc(winner_company)} leads {esc(_ru_name)} by {_lead_pts:.2f} closeness points."))
    _glyph = {"ok": "✓", "warn": "!", "info": "i"}
    ins_html = "".join(
        f"<div class='dc-ins'><i class='{k_}'>{_glyph[k_]}</i><span>{t_}</span></div>" for k_, t_ in _insights[:3]
    )

    _ic_bars = ("<svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='#F97316' stroke-width='2.6' stroke-linecap='round'>"
                "<path d='M5 20V13M12 20V5M19 20v-9'/></svg>")
    _ic_scale = ("<svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='#6D4AE0' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
                 "<path d='M12 3v18M6 21h12M5 7h14M5 7l-3 7a3 3 0 0 0 6 0L5 7zM19 7l-3 7a3 3 0 0 0 6 0l-3-7z'/></svg>")
    _ic_bulb = ("<svg width='22' height='22' viewBox='0 0 24 24' fill='#FDE68A' stroke='#F59E0B' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
                "<path d='M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.8.8 1 1.5 1 2.5h6c0-1 .2-1.7 1-2.5A6 6 0 0 0 12 3z'/></svg>")

    row1 = st.container(key="dc_row1")
    c_w, c_r, c_win = row1.columns([1.45, 1.45, 1.0])
    with c_w, st.container(key="dc_wts"):
        st.markdown(
            f"<div class='dc-card'><div class='dc-title'>{_ic_bars}Criteria weights (from AHP)</div>"
            "<div class='dc-sub'>Relative importance of each criterion</div>"
            f"<div class='dc-donut-wrap'><div class='dc-donut' style='background:{donut_css};'>{donut_center}</div>"
            f"<div class='dc-legend'>{legend_html}</div></div></div>",
            unsafe_allow_html=True,
        )
        if st.button("Edit weights →", key="dash_edit_weights", use_container_width=True):
            st.session_state["active_page"] = "weights"
            st.rerun()
    with c_r, st.container(key="dc_rank"):
        st.markdown(
            f"<div class='dc-card'><div class='dc-title'>{icon('winner_cup', color='#F59E0B', size=22)}Final ranking (from TOPSIS)</div>"
            "<div class='dc-sub'>Ordered by closeness score</div>" + f"<div class='dc-rk-list'>{''.join(rank_rows)}</div></div>",
            unsafe_allow_html=True,
        )
        if st.button("Full analysis →", key="dash_full_analysis", use_container_width=True):
            st.session_state["active_page"] = "results"
            st.rerun()
    with c_win:
        st.markdown(
            "<div class='dc-card dc-win'>"
            f"<div>{SVGS['winner_trophy_laurel'].format(size=96)}</div>"
            "<div class='rib'>Recommended supplier</div>"
            f"<div class='nm' title='{esc(winner_company)}'>{esc(winner_company)}</div>"
            f"<div class='sc'>Closeness score <b>{winner_topsis:.2f}</b></div>"
            f"<div class='meta'>Runner-up: {esc(_ru_name) or '–'} · AHP rank #{ahp_rank_of_winner}</div>"
            f"{stab_html}"
            "</div>",
            unsafe_allow_html=True,
        )

    row2 = st.container(key="dc_row2")
    c_cmp, c_ins = row2.columns([2.5, 1.0])
    with c_cmp:
        st.markdown(
            f"<div class='dc-card'><div class='dc-title'>{_ic_scale}Comparison analysis</div>"
            "<div class='dc-lg'><span><i style='background:#7C5CF2;'></i>AHP scores</span>"
            "<span><i style='background:#F97316;'></i>TOPSIS scores</span></div>"
            f"<div class='dc-plotwrap'>{grid_html}<div class='dc-bars'>{''.join(bar_groups)}</div></div>"
            f"<div class='dc-xl'>{''.join(bar_labels)}</div></div>",
            unsafe_allow_html=True,
        )
    with c_ins:
        st.markdown(
            f"<div class='dc-card'><div class='dc-title dc-ins-head'>{_ic_bulb}Key insights</div>"
            + ins_html
            + "</div>",
            unsafe_allow_html=True,
        )

# =====================================================================
# VIEW 2: COMPANY DATA (SINGLE TABLE WITH EDIT ICON + CSV & EXCEL IMPORT)
# =====================================================================
elif current_page == "data":
    st.markdown(
        "<div class='status-strip cols3'>"
        f"<div class='status-cell'><div class='stat-icon' style='background:#EEF2FF;border:1px solid #C7D2FE;'>{icon('db', color='#4F46E5', size=20)}</div>"
        f"<div><div class='stat-lbl'>Alternatives</div><div class='stat-val'>{len(active_df)}</div></div></div>"
        f"<div class='status-cell'><div class='stat-icon' style='background:#F0F9FF;border:1px solid #BAE6FD;'>{icon('swap', color='#0284C7', size=20)}</div>"
        f"<div><div class='stat-lbl'>Decision criteria</div><div class='stat-val'>{len(CRITERIA)}</div></div></div>"
        f"<div class='status-cell lead'><div class='stat-icon' style='background:#FFFBEB;border:1px solid #FDE68A;'>{icon('winner_cup', color='#D97706', size=20)}</div>"
        f"<div><div class='stat-lbl'>Current leader</div><div class='stat-val'>{esc(winner_company)}</div></div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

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
        hc_title, hc_imp, hc_reset, hc_edit = st.columns([4.4, 1.35, 1.05, 1.15], vertical_alignment="center")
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
        "[data-testid='stElementContainer']:has(> [data-testid='stMarkdown'] [data-testid='stMarkdownContainer'] > style:only-child){display:none !important;}"
        ".st-key-hero{padding:14px 24px 18px 24px !important;margin-bottom:10px !important;overflow:visible !important;}"
        ".st-key-hero .page-kicker{display:inline-block !important;margin-bottom:2px !important;}"
        ".st-key-hero .page-title{font-size:24px !important;}"
        ".st-key-hero .page-sub{font-size:12.5px !important;margin:4px 0 0 0 !important;padding-bottom:2px !important;line-height:1.4 !important;}"
        ".st-key-ptiles [data-testid='stVerticalBlockBorderWrapper']{padding:0.18rem 0.35rem !important;border-radius:9px !important;}"
        ".st-key-ptiles [data-testid='stVerticalBlock']{gap:0.22rem !important;}"
        ".st-key-ptiles [data-testid='stHorizontalBlock']{gap:0.35rem !important;}"
        ".st-key-ptiles [data-baseweb='select'] > div{min-height:28px !important;height:28px !important;border-radius:7px !important;font-size:11px !important;}"
        ".st-key-ptiles [data-baseweb='select'] [data-testid='stSelectboxVirtualDropdown']{font-size:11px !important;}"
        ".st-key-ptiles .pt-names{font-size:10px !important;gap:2px;line-height:1.1;white-space:nowrap;}"
        ".st-key-ptiles .pt-names .w,.st-key-ptiles .pt-names .l{font-size:10px !important;overflow:hidden;text-overflow:ellipsis;min-width:0;}"
        ".st-key-ptiles .pt-names .x{font-size:8px !important;padding:1px 3px !important;flex:0 0 auto;}"
        ".st-key-ptiles .pt-track{height:3px !important;margin:3px 0 4px 0 !important;}"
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
        "</style>",
        unsafe_allow_html=True,
    )
    w_left, w_right = st.columns([1.68, 1.0], gap="medium")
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
        compact_names = ["Cost", "Deliv", "Return", "Geo", "COD"]
        return (
            f"<div class='pt-names'><span class='w'>{esc(compact_names[lead])}</span>{badge}"
            f"<span class='l'>{esc(compact_names[other])}</span></div>"
            f"<div class='pt-track'><i style='width:{share:.0f}%'></i></div>"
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
                    # Compact 5-column grid: all ten AHP pair comparisons fit in two rows.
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
        with st.expander("Show calculation details"):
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
    ahp_sorted = ranked_df.sort_values(["AHP_Rank", "Company"]).reset_index(drop=True)
    top_sorted = ranked_df.sort_values(["TOPSIS_Rank", "Company"]).reset_index(drop=True)

    runner_up_topsis = float(top_sorted.iloc[1]["TOPSIS_Score"]) if len(top_sorted) > 1 else winner_topsis
    runner_up_name = str(top_sorted.iloc[1]["Company"]) if len(top_sorted) > 1 else "N/A"
    margin_pts = max(0.0, winner_topsis - runner_up_topsis)

    sens_df, sens_curves, sens_base_winner = cached_sensitivity_sweep(
        active_df, tuple(float(x) for x in display_pcts), tuple(CRITERIA_TYPES)
    )

    # --- one shared reading of the sweep, used by the banner, the cards and the chart ---
    def _sens_level(dist):
        """(label, fg, bg, border) for a distance-to-flip in weight points (None = never flips)."""
        if dist is None or dist >= 15:
            return "safe", "#047857", "#ECFDF5", "#A7F3D0"
        if dist >= 8:
            return "watch", "#B45309", "#FFFBEB", "#FCD34D"
        return "fragile", "#B91C1C", "#FEF2F2", "#FCA5A5"

    sens_rows = [
        {
            "crit": str(r["Criterion"]),
            "base": float(r["_base"]),
            "dist": None if pd.isna(r["_dist"]) else float(r["_dist"]),
            "at": None if pd.isna(r["_at"]) else float(r["_at"]),
            "new": None if r["_new"] is None or (isinstance(r["_new"], float) and pd.isna(r["_new"])) else str(r["_new"]),
        }
        for _, r in sens_df.iterrows()
    ]
    flippable = [r for r in sens_rows if r["dist"] is not None]
    weakest = min(flippable, key=lambda r: r["dist"]) if flippable else None
    min_flip_pts = weakest["dist"] if weakest else None

    TIE_EPS = 0.01
    stable = (min_flip_pts is None) or (min_flip_pts >= 15 and margin_pts >= 0.05)
    fragile = (min_flip_pts is not None and min_flip_pts < 8) or margin_pts < 0.02
    if methods_agreed and stable:
        verdict_txt = "Both methods agree and the result is stable."
    elif methods_agreed and fragile:
        verdict_txt = "Both methods agree, but the lead is narrow."
    elif methods_agreed:
        verdict_txt = "Both methods agree, with a moderate lead."
    else:
        verdict_txt = f"AHP and TOPSIS disagree on #1 (AHP picks {ahp_top1}): review before deciding."

    # ---------------- Recommendation banner ----------------
    def _chip(inner: str, dot: str | None = None) -> str:
        dot_html = (f"<span style='width:7px;height:7px;border-radius:50%;background:{dot};"
                    f"box-shadow:0 0 0 2px rgba(255,255,255,0.35);'></span>") if dot else ""
        return ("<span style='display:inline-flex;align-items:center;gap:6px;font-size:11.5px;font-weight:700;"
                "color:#FFFFFF;background:rgba(255,255,255,0.13);border:1px solid rgba(255,255,255,0.26);"
                f"border-radius:999px;padding:3px 11px;white-space:nowrap;'>{dot_html}{inner}</span>")

    chips = []
    if len(top_sorted) > 1:
        if margin_pts < 0.005:
            chips.append(_chip(f"Virtually tied with {esc(runner_up_name)}", dot="#FBBF24"))
        else:
            chips.append(_chip(f"+{margin_pts:.3f} ahead of {esc(runner_up_name)}", dot="#34D399"))
    chips.append(_chip("AHP &amp; TOPSIS agree", dot="#34D399") if methods_agreed
                 else _chip(f"AHP prefers {esc(ahp_top1)}", dot="#F87171"))
    if weakest is not None:
        _lvl_dot = {"safe": "#34D399", "watch": "#FBBF24", "fragile": "#F87171"}[_sens_level(weakest["dist"])[0]]
        _dir = "rises" if weakest["at"] > weakest["base"] else "drops"
        chips.append(_chip(
            f"Flips if {esc(weakest['crit'].lower())} weight {_dir} {weakest['dist']:.0f} pts", dot=_lvl_dot))
    else:
        chips.append(_chip("No single weight change flips #1", dot="#34D399"))

    st.markdown(
        f"<div class='rec-banner' style='padding:16px 22px;'>"
        f"<div class='rb-left' style='gap:14px;'><div class='rb-icon' style='width:46px;height:46px;border-radius:12px;'>"
        f"{icon('winner_cup', color='#FBBF24', size=24)}</div>"
        f"<div><div class='rb-kicker' style='text-transform:uppercase;letter-spacing:0.08em;'>Recommended supplier</div>"
        f"<div class='rb-title' style='font-size:22px;margin:2px 0 3px 0;'>{esc(winner_company)}</div>"
        f"<div class='rb-sub' style='font-size:12.5px;'>{esc(verdict_txt)}</div>"
        f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin-top:9px;'>{''.join(chips)}</div></div></div>"
        f"<div class='rb-score' style='text-align:right;font-size:34px;'>{winner_topsis:.3f}"
        f"<div style='font-size:10.5px;font-weight:700;letter-spacing:0.08em;color:#FDE68A;margin-top:5px;'>TOPSIS CLOSENESS</div>"
        f"<div style='font-size:10.5px;font-weight:500;color:#E9D5FF;margin-top:2px;'>1.000 = matches the ideal partner</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ---------------- Final ranking ----------------
    def _tie_tag(sorted_df, pos, col):
        """Mark a row whose score is within TIE_EPS of the row above/below it."""
        v = float(sorted_df.iloc[pos][col])
        near_prev = pos > 0 and abs(float(sorted_df.iloc[pos - 1][col]) - v) < TIE_EPS
        near_next = pos < len(sorted_df) - 1 and abs(float(sorted_df.iloc[pos + 1][col]) - v) < TIE_EPS
        return "<span class='tie-tag'>≈ tie</span>" if (near_prev or near_next) else ""

    ahp_best_r = max(float(ranked_df["AHP_Score"].max()), 1e-12)
    ahp_by_comp = ranked_df.set_index("Company")[["AHP_Score", "AHP_Rank"]]
    GRID_COLS = "28px minmax(120px,170px) 1.3fr 1fr 110px"

    rank_rows = []
    for pos_r, (_, row_r) in enumerate(top_sorted.iterrows()):
        c_r = str(row_r["Company"])
        t_rk, t_sc = int(row_r["TOPSIS_Rank"]), float(row_r["TOPSIS_Score"])
        a_rk, a_sc = int(ahp_by_comp.loc[c_r, "AHP_Rank"]), float(ahp_by_comp.loc[c_r, "AHP_Score"])
        is_top_r = t_rk == 1
        cup_r = f" {icon('winner_cup', color='#D97706', size=14)}" if is_top_r else ""
        tie_r = _tie_tag(top_sorted, pos_r, "TOPSIS_Score")
        gap_r = ("<span style='font-size:10.5px;font-weight:700;color:#C2410C;'>leader</span>" if is_top_r
                 else f"<span style='font-size:10.5px;font-weight:600;color:#94A3B8;'>−{winner_topsis - t_sc:.3f}</span>")
        if a_rk == t_rk:
            mv_html = ("<span title='AHP gives this partner the same rank' style='font-size:11px;font-weight:700;color:#047857;"
                       "background:#ECFDF5;border:1px solid #A7F3D0;border-radius:999px;padding:2px 9px;'>Same rank</span>")
        else:
            mv_html = (f"<span title='TOPSIS ranks this partner #{t_rk}, AHP ranks it #{a_rk}' style='font-size:11px;font-weight:700;"
                       "color:#C2410C;background:#FFF7ED;border:1px solid #FDBA74;border-radius:999px;padding:2px 9px;'>"
                       f"AHP ranks #{a_rk}</span>")
        row_bg = "background:linear-gradient(90deg,#FFF7ED 0%,rgba(255,247,237,0) 70%);" if is_top_r else ""
        rank_rows.append(
            f"<div style='display:grid;grid-template-columns:{GRID_COLS};align-items:center;gap:14px;padding:9px 8px;"
            f"border-top:1px solid #F1F5F9;border-radius:8px;{row_bg}'>"
            f"<div class='rk-num {'top1' if is_top_r else ''}' style='width:24px;height:24px;font-size:11.5px;'>{t_rk}</div>"
            f"<div style='display:flex;align-items:center;gap:5px;white-space:nowrap;overflow:hidden;font-size:13.5px;font-weight:700;color:#0F172A;'>"
            f"<span style='overflow:hidden;text-overflow:ellipsis;'>{esc(c_r)}</span>{cup_r}{tie_r}</div>"
            # TOPSIS: bar on the true 0–1 scale, so bar lengths are honest
            f"<div style='display:flex;align-items:center;gap:10px;'><div style='flex:1;height:10px;background:#EEF2F6;border-radius:999px;overflow:hidden;'>"
            f"<div class='bar-grow' style='width:{min(100.0, max(0.0, t_sc) * 100.0):.1f}%;height:100%;background:{ORANGE if is_top_r else GREEN};border-radius:999px;'></div></div>"
            f"<div style='width:54px;text-align:right;line-height:1.1;'><div style='font-size:13px;font-weight:800;color:#0F172A;font-variant-numeric:tabular-nums;'>{t_sc:.3f}</div>{gap_r}</div></div>"
            f"<div style='display:flex;align-items:center;gap:10px;'><div style='flex:1;height:6px;background:#EEF2F6;border-radius:999px;overflow:hidden;'>"
            f"<div class='bar-grow' style='width:{min(100.0, a_sc / ahp_best_r * 100.0):.1f}%;height:100%;background:{VIOLET};opacity:0.75;border-radius:999px;'></div></div>"
            f"<span style='width:42px;text-align:right;font-size:12px;font-weight:600;color:#475569;font-variant-numeric:tabular-nums;'>{a_sc:.3f}</span></div>"
            f"<div style='text-align:right;'>{mv_html}</div></div>"
        )
    st.markdown(
        "<div class='q-card' style='padding:14px 18px 10px 18px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:6px;'>"
        "<div class='cmp-title' style='font-size:15px;'>Final ranking</div>"
        "<div class='cmp-sub' style='font-size:11.5px;margin:0;'>Ranked by TOPSIS · AHP shown as a cross-check</div></div>"
        f"<div style='display:grid;grid-template-columns:{GRID_COLS};gap:14px;margin:10px 8px 2px 8px;font-size:10.5px;font-weight:800;letter-spacing:0.05em;color:#64748B;'>"
        "<span>#</span><span>PARTNER</span>"
        f"<span style='color:{ORANGE_DARK};'>TOPSIS CLOSENESS <span style='font-weight:600;color:#94A3B8;letter-spacing:0;'>(0–1, gap to #1)</span></span>"
        f"<span style='color:{VIOLET};'>AHP SCORE <span style='font-weight:600;color:#94A3B8;letter-spacing:0;'>(bar vs best)</span></span>"
        "<span style='text-align:right;'>AHP AGREES?</span></div>"
        + "".join(rank_rows) + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    tab_sens, tab_score = st.tabs(["🎯 Sensitivity", "🏅 Scorecard"])

    # ---------------- Sensitivity tab ----------------
    with tab_sens:
        if sens_base_winner != winner_company:
            st.caption(f"Note: the sweep's baseline winner ({sens_base_winner}) differs slightly from the engine result because it uses the built-in scoring.")
        if min_flip_pts is None:
            v_lbl = "Stable · winner never changes"
        else:
            v_lbl = {"safe": f"Stable · {min_flip_pts:.0f} pts to flip",
                     "watch": f"Moderately sensitive · {min_flip_pts:.0f} pts to flip",
                     "fragile": f"Fragile · only {min_flip_pts:.0f} pts to flip"}[_sens_level(min_flip_pts)[0]]
        _, v_fg, v_bg, v_bd = _sens_level(min_flip_pts)
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin:-4px 0 10px 0;'>"
            f"<div class='cmp-sub' style='font-size:12px;margin:0;'>How far must one criterion's weight move before {esc(sens_base_winner)} loses #1? "
            f"Other weights are rescaled proportionally. Most sensitive first.</div>"
            f"<span style='white-space:nowrap;font-size:12px;font-weight:800;color:{v_fg};background:{v_bg};border:1px solid {v_bd};border-radius:999px;padding:4px 12px;'>{v_lbl}</span></div>",
            unsafe_allow_html=True,
        )

        heat_cards = []
        for r in sorted(sens_rows, key=lambda r: (r["dist"] is None, r["dist"] or 0)):
            lvl, fg_h, bg_h, bd_h = _sens_level(r["dist"])
            base_x = max(0.0, min(100.0, r["base"]))
            if r["dist"] is None:
                big_h = "Robust"
                dir_h = ""
                foot_h = "No weight from 0–100% changes #1"
                seg_h = f"<div style='position:absolute;left:0;width:100%;top:0;bottom:0;background:{fg_h};opacity:0.22;border-radius:999px;'></div>"
                flip_dot = ""
            else:
                up = r["at"] > r["base"]
                big_h = f"{r['dist']:.0f} pts"
                dir_h = f"<span style='font-size:11px;font-weight:700;color:{fg_h};'>{'▲ if raised' if up else '▼ if lowered'}</span>"
                foot_h = f"{esc(r['new'])} takes #1 at {r['at']:.0f}%"
                at_x = max(0.0, min(100.0, r["at"]))
                lo_x, hi_x = min(base_x, at_x), max(base_x, at_x)
                seg_h = (f"<div style='position:absolute;left:{lo_x:.1f}%;width:{hi_x - lo_x:.1f}%;top:0;bottom:0;"
                         f"background:{fg_h};opacity:0.30;'></div>")
                flip_dot = (f"<div title='Flip point {r['at']:.0f}%' style='position:absolute;left:{at_x:.1f}%;top:50%;width:10px;height:10px;"
                            f"margin:-5px 0 0 -5px;border-radius:50%;background:{fg_h};border:2px solid #FFFFFF;box-shadow:0 0 0 1px {fg_h};'></div>")
            track = (
                "<div style='position:relative;height:6px;background:#E2E8F0;border-radius:999px;margin:9px 0 3px 0;'>"
                f"{seg_h}"
                f"<div title='Current weight {r['base']:.0f}%' style='position:absolute;left:{base_x:.1f}%;top:-4px;bottom:-4px;width:2px;margin-left:-1px;background:#0F172A;border-radius:2px;'></div>"
                f"{flip_dot}</div>"
                "<div style='display:flex;justify-content:space-between;font-size:9.5px;color:#94A3B8;'><span>0%</span><span>100%</span></div>"
            )
            heat_cards.append(
                f"<div style='background:{bg_h};border:1px solid {bd_h};border-radius:14px;padding:11px 13px;'>"
                f"<div style='display:flex;justify-content:space-between;gap:6px;font-size:11px;color:#475569;font-weight:700;'>"
                f"<span>{esc(r['crit'])}</span><span style='color:#64748B;font-weight:600;'>now {r['base']:.0f}%</span></div>"
                f"<div style='display:flex;align-items:baseline;gap:7px;margin:3px 0 0 0;'>"
                f"<span style='font-size:22px;font-weight:800;color:{fg_h};'>{big_h}</span>{dir_h}</div>"
                f"{track}"
                f"<div style='font-size:10.5px;color:#475569;line-height:1.3;margin-top:3px;'>{foot_h}</div></div>"
            )
        st.markdown(
            "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px;margin:4px 0 6px 0;'>"
            + "".join(heat_cards) + "</div>"
            "<div style='font-size:11px;color:#64748B;margin-bottom:14px;'>"
            "▮ current weight · ● flip point · "
            "<b style='color:#047857;'>green</b> 15+ pts away (safe) · "
            "<b style='color:#B45309;'>amber</b> 8–15 pts · "
            "<b style='color:#B91C1C;'>red</b> under 8 pts (fragile)</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div style='font-size:12.5px;font-weight:700;color:#334155;margin-bottom:2px;'>Explore one criterion: TOPSIS score as its weight changes</div>", unsafe_allow_html=True)
        default_crit = weakest["crit"] if weakest else CRITERIA[0]
        sel_crit = st.radio("Criterion", CRITERIA, index=CRITERIA.index(default_crit),
                            key="sens_crit_select", horizontal=True, label_visibility="collapsed")
        curve_sel = sens_curves[sel_crit]
        base_w_sel = float(display_pcts[CRITERIA.index(sel_crit)])

        # Where does the current winner stay #1 along this sweep?
        grid_sel = [float(g) for g in curve_sel.index]
        win_sel = curve_sel.idxmax(axis=1).tolist()
        i_base = int(np.argmin([abs(g - base_w_sel) for g in grid_sel]))
        i_lo = i_hi = i_base
        if win_sel[i_base] == sens_base_winner:
            while i_lo > 0 and win_sel[i_lo - 1] == sens_base_winner:
                i_lo -= 1
            while i_hi < len(grid_sel) - 1 and win_sel[i_hi + 1] == sens_base_winner:
                i_hi += 1
        zone_lo, zone_hi = grid_sel[i_lo], grid_sel[i_hi]
        flip_pts_sel = []  # (weight, new winner, its score)
        if i_lo > 0:
            g_ = grid_sel[i_lo - 1]
            flip_pts_sel.append((g_, win_sel[i_lo - 1], float(curve_sel.iloc[i_lo - 1][win_sel[i_lo - 1]])))
        if i_hi < len(grid_sel) - 1:
            g_ = grid_sel[i_hi + 1]
            flip_pts_sel.append((g_, win_sel[i_hi + 1], float(curve_sel.iloc[i_hi + 1][win_sel[i_hi + 1]])))

        # Winner orange, runner-up violet, everyone else in quiet greys: the eye goes to the race that matters.
        rank_order = [c for c in top_sorted["Company"].astype(str) if c in curve_sel.columns]
        rank_order += [c for c in curve_sel.columns.astype(str) if c not in rank_order]
        greys = ["#64748B", "#94A3B8", "#CBD5E1", "#475569", "#A8B3C4"]
        color_range = [ORANGE, VIOLET] + [greys[k % len(greys)] for k in range(max(0, len(rank_order) - 2))]
        width_range = [3.5, 2.5] + [1.8] * max(0, len(rank_order) - 2)

        try:
            import altair as alt
            long_df = curve_sel.copy()
            long_df.columns = [str(c) for c in long_df.columns]
            long_df.index = [float(i) for i in long_df.index]
            long_df.index.name = "weight"
            long_df = long_df.reset_index().melt("weight", var_name="Partner", value_name="score")

            x_enc = alt.X("weight:Q", title=f"{sel_crit} weight (%)", scale=alt.Scale(domain=[0, 100], nice=False),
                          axis=alt.Axis(values=list(range(0, 101, 10)), grid=False))
            y_enc = alt.Y("score:Q", title="TOPSIS closeness", scale=alt.Scale(domain=[0, 1]),
                          axis=alt.Axis(values=[0, 0.2, 0.4, 0.6, 0.8, 1.0], format=".1f"))
            tip = [alt.Tooltip("Partner:N"), alt.Tooltip("weight:Q", title="Weight (%)"),
                   alt.Tooltip("score:Q", title="TOPSIS", format=".3f")]

            band = alt.Chart(pd.DataFrame({"lo": [zone_lo], "hi": [zone_hi]})).mark_rect(
                color=ORANGE, opacity=0.08
            ).encode(x=alt.X("lo:Q", title=f"{sel_crit} weight (%)", scale=alt.Scale(domain=[0, 100], nice=False)), x2="hi")
            lines = alt.Chart(long_df).mark_line(interpolate="monotone").encode(
                x=x_enc, y=y_enc,
                color=alt.Color("Partner:N", sort=rank_order,
                                scale=alt.Scale(domain=rank_order, range=color_range),
                                legend=alt.Legend(orient="top", title=None, labelFontSize=12, symbolStrokeWidth=4)),
                size=alt.Size("Partner:N", scale=alt.Scale(domain=rank_order, range=width_range), legend=None),
                tooltip=tip,
            )
            hover_pts = alt.Chart(long_df).mark_circle(size=90, opacity=0).encode(x=x_enc, y=y_enc, tooltip=tip)
            now_df = pd.DataFrame({"weight": [base_w_sel], "label": [f"Now {base_w_sel:.0f}%"]})
            now_rule = alt.Chart(now_df).mark_rule(strokeDash=[5, 4], color="#0F172A", strokeWidth=1.5).encode(x=x_enc)
            now_txt = alt.Chart(now_df).mark_text(
                align="left" if base_w_sel < 85 else "right", dx=5 if base_w_sel < 85 else -5, baseline="top",
                fontSize=11, fontWeight="bold", color="#0F172A",
            ).encode(x=x_enc, y=alt.value(4), text="label:N")
            layers = [band, lines, hover_pts, now_rule, now_txt]
            if flip_pts_sel:
                flip_df = pd.DataFrame({
                    "weight": [f[0] for f in flip_pts_sel],
                    "score": [f[2] for f in flip_pts_sel],
                    "label": [f"{f[1]} takes #1 at {f[0]:.0f}%" for f in flip_pts_sel],
                })
                flip_dots = alt.Chart(flip_df).mark_point(
                    filled=True, size=110, color="#0F172A", stroke="#FFFFFF", strokeWidth=2, opacity=1
                ).encode(x=x_enc, y=y_enc, tooltip=[alt.Tooltip("label:N", title="Flip")])
                for _, fr in flip_df.iterrows():
                    right_side = fr["weight"] > 70
                    layers.append(alt.Chart(pd.DataFrame([fr])).mark_text(
                        align="right" if right_side else "left", dx=-9 if right_side else 9, dy=-12,
                        fontSize=11.5, fontWeight="bold", color="#0F172A",
                    ).encode(x=x_enc, y=y_enc, text="label:N"))
                layers.append(flip_dots)
            chart = alt.layer(*layers).properties(height=320).configure_view(strokeWidth=0)
            st.altair_chart(chart, use_container_width=True)
        except Exception:
            st.line_chart(curve_sel, x_label=f"{sel_crit} weight (%)", y_label="TOPSIS closeness")

        if zone_lo <= 0 and zone_hi >= 100:
            zone_txt = f"{esc(sens_base_winner)} stays #1 at <b>any</b> {esc(sel_crit.lower())} weight."
        else:
            zone_txt = (f"Shaded band: {esc(sens_base_winner)} stays #1 while {esc(sel_crit.lower())} weight is between "
                        f"<b>{zone_lo:.0f}%</b> and <b>{zone_hi:.0f}%</b>.")
        st.markdown(
            f"<div style='font-size:12px;color:#475569;margin-top:-4px;'>{zone_txt} "
            f"Dashed line = your current weight ({base_w_sel:.0f}%). Where the orange line is overtaken, #1 changes.</div>",
            unsafe_allow_html=True,
        )

    # ---------------- Scorecard tab ----------------
    sum_rows_html = []
    for _, s_row in ranked_df.iterrows():
        s_comp = str(s_row["Company"])
        s_disp_rk = int(s_row["Display_Rank"])
        s_ahp_rk = int(s_row["AHP_Rank"])
        s_top_rk = int(s_row["TOPSIS_Rank"])
        s_ahp_sc = float(s_row["AHP_Score"])
        s_top_sc = float(s_row["TOPSIS_Score"])
        is_lead_s = s_comp == winner_company
        pill_cls = "rank-badge-pill leader" if is_lead_s else "rank-badge-pill"
        align_lbl = "Aligned" if s_ahp_rk == s_top_rk else f"AHP #{s_ahp_rk} / TOPSIS #{s_top_rk}"
        if s_ahp_rk != s_top_rk and abs(s_ahp_sc - float(ahp_sorted.loc[ahp_sorted["AHP_Rank"] == s_top_rk, "AHP_Score"].iloc[0])) < TIE_EPS:
            align_lbl += " (≈ tied)"
        sum_rows_html.append(
            f"<tr>"
            f"<td><span class='{pill_cls}'>#{s_disp_rk}</span></td>"
            f"<td><b>{esc(s_comp)}</b></td>"
            f"<td>{s_ahp_sc:.3f} (#{s_ahp_rk})</td>"
            f"<td>{s_top_sc:.3f} (#{s_top_rk})</td>"
            f"<td><span class='{pill_cls}'>{esc(align_lbl)}</span></td>"
            f"</tr>"
        )

    with tab_score:
        podium_df = ranked_df.sort_values(["Display_Rank", "Company"]).head(3)
        medals = [("🥇", "#F59E0B", "#FFF8E6"), ("🥈", "#94A3B8", "#F8FAFC"), ("🥉", "#C2762B", "#FFF5EC")]
        pod_cards = []
        for k_p, (_, p_row) in enumerate(podium_df.iterrows()):
            md_, col_p, bg_p = medals[k_p]
            a_rk, t_rk = int(p_row["AHP_Rank"]), int(p_row["TOPSIS_Rank"])
            agree_p = "Methods agree" if a_rk == t_rk else f"AHP #{a_rk} · TOPSIS #{t_rk}"
            pod_cards.append(
                f"<div style='background:{bg_p};border:1px solid #E2E8F0;border-top:4px solid {col_p};border-radius:14px;padding:12px 14px;'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
                f"<span style='font-size:22px;'>{md_}</span>"
                f"<span style='font-size:10.5px;font-weight:700;color:#475569;background:#FFFFFF;border:1px solid #E2E8F0;border-radius:999px;padding:2px 9px;'>{esc(agree_p)}</span></div>"
                f"<div style='font-size:15px;font-weight:800;color:#0F172A;margin:6px 0 4px 0;'>{esc(str(p_row['Company']))}</div>"
                f"<div style='display:flex;gap:18px;'>"
                f"<div><div style='font-size:10px;color:#64748B;font-weight:700;'>TOPSIS</div><div style='font-size:20px;font-weight:800;color:{col_p};font-variant-numeric:tabular-nums;'>{float(p_row['TOPSIS_Score']):.3f}</div></div>"
                f"<div><div style='font-size:10px;color:#64748B;font-weight:700;'>AHP</div><div style='font-size:20px;font-weight:800;color:#0F172A;font-variant-numeric:tabular-nums;'>{float(p_row['AHP_Score']):.3f}</div></div>"
                f"</div></div>"
            )
        st.markdown(
            f"<div style='display:grid;grid-template-columns:repeat({max(1, len(pod_cards))},1fr);gap:10px;margin:4px 0 10px 0;'>"
            + "".join(pod_cards) + "</div>",
            unsafe_allow_html=True,
        )
        with st.expander("See all partners"):
            st.markdown(
                f"<table class='res-table'><thead><tr>"
                f"<th>Rank</th><th>Partner</th><th>AHP</th><th>TOPSIS</th><th>Agreement</th>"
                f"</tr></thead><tbody>{''.join(sum_rows_html)}</tbody></table>",
                unsafe_allow_html=True,
            )


# =====================================================================
# VIEW 5: METHODOLOGY
# =====================================================================
elif current_page == "methodology":
    # ---- worked example from the user's own data ----
    _dm = active_df[CRITERIA].to_numpy(dtype=float)
    _wv = (_dm / np.sqrt((_dm ** 2).sum(axis=0))) * np.asarray(crit_w, dtype=float)
    _ben = np.array([str(t).lower().startswith("ben") for t in CRITERIA_TYPES])
    _ideal = np.where(_ben, _wv.max(axis=0), _wv.min(axis=0))
    _worst = np.where(_ben, _wv.min(axis=0), _wv.max(axis=0))
    _sp = np.sqrt(((_wv - _ideal) ** 2).sum(axis=1))
    _sm = np.sqrt(((_wv - _worst) ** 2).sum(axis=1))
    _comp_list = active_df["Company"].astype(str).tolist()
    _wi = _comp_list.index(winner_company) if winner_company in _comp_list else 0
    s_plus, s_minus = float(_sp[_wi]), float(_sm[_wi])
    c_manual = s_minus / max(s_plus + s_minus, 1e-12)
    top_w_idx = int(np.argmax(crit_w))
    cr_val = float(crit_cr)
    cr_good = cr_val < 0.10

    # 1) flow strip
    flow_steps = [
        ("1", "Company data", f"{len(active_df)} partners × {len(CRITERIA)} criteria"),
        ("2", "AHP weights", f"Consistency {cr_val:.3f} {'✓' if cr_good else '⚠'}"),
        ("3", "TOPSIS scoring", f"Winner closeness {c_manual:.2f}"),
        ("4", "Ranking", f"#1 {winner_company}"),
    ]
    flow_colors = [("#0EA5E9", "#F0F9FF", "#BAE6FD"), ("#5B46F6", "#F3F0FF", "#C9BEFF"),
                   ("#10B981", "#ECFDF5", "#A7F3D0"), ("#F97316", "#FFF7ED", "#FDBA74")]
    flow_html = []
    for k_f, (n_f, t_f, d_f) in enumerate(flow_steps):
        c_f, bg_f, bd_f = flow_colors[k_f]
        flow_html.append(
            f"<div style='background:{bg_f};border:1px solid {bd_f};border-left:5px solid {c_f};border-radius:12px;padding:6px 12px;display:flex;align-items:center;gap:10px;'>"
            f"<span style='width:26px;height:26px;border-radius:50%;background:{c_f};color:#fff;font-size:12px;font-weight:800;display:flex;align-items:center;justify-content:center;flex:none;'>{n_f}</span>"
            f"<div><div style='font-size:13px;font-weight:700;color:#0F172A;'>{esc(t_f)}</div>"
            f"<div style='font-size:11px;color:#475569;'>{esc(d_f)}</div></div></div>"
        )
        if k_f < len(flow_steps) - 1:
            flow_html.append("<div style='color:#94A3B8;font-size:18px;font-weight:700;'>→</div>")
    st.markdown(
        "<div style='display:grid;grid-template-columns:1fr auto 1fr auto 1fr auto 1fr;gap:8px;align-items:center;margin:0 0 8px 0;'>"
        + "".join(flow_html) + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<style>"
        ".mt-ahp .formula-box{background:#F3F0FF;border-color:#C9BEFF;color:#4732E3;}"
        ".mt-ahp .cmp-title{color:#2E2380;}"
        ".mt-top .formula-box{background:#ECFDF5;border-color:#A7F3D0;color:#047857;}"
        ".mt-top .cmp-title{color:#064E3B;}"
        "</style>",
        unsafe_allow_html=True,
    )
    # 2) AHP and TOPSIS cards in one grid so both are always the same height
    def _own_data(html_inner: str, bg: str, bd: str, fg: str, accent: str) -> str:
        return (
            f"<div style='margin-top:10px;background:{bg};border:1px solid {bd};border-radius:12px;padding:9px 12px;"
            f"font-size:12px;color:{fg};line-height:1.5;'>"
            f"<b style='font-size:10.5px;letter-spacing:0.04em;color:{accent};'>WITH YOUR DATA</b><br>" + html_inner + "</div>"
        )

    ahp_own = _own_data(
        f"Largest weight: <b>{esc(CRITERIA[top_w_idx])}</b> = {float(crit_w[top_w_idx]):.3f}<br>"
        f"CR = {cr_val:.3f} &lt; 0.10 {'✓ consistent' if cr_good else '⚠ revisit your judgments'}",
        "#F3F0FF", "#C9BEFF", "#2E2380", "#5B46F6",
    )
    top_own = _own_data(
        f"<b>{esc(winner_company)}</b>: S<sup>+</sup> = {s_plus:.3f}, S<sup>-</sup> = {s_minus:.3f}<br>"
        f"C = {s_minus:.3f} / ({s_plus:.3f} + {s_minus:.3f}) = <b>{c_manual:.3f}</b>",
        "#ECFDF5", "#A7F3D0", "#064E3B", "#059669",
    )
    def _fx_block(label: str, formula: str) -> str:
        return (
            f"<div><div style='font-size:11px;font-weight:700;color:#334155;margin-bottom:3px;'>{label}</div>"
            f"<div class='formula-box' style='margin:0;padding:8px 10px;font-size:12.5px;'>{formula}</div></div>"
        )

    def _mt_card(cls, color, tag, title, desc, fx1, fx2, own):
        return (
            f"<div class='q-card {cls}' style='margin:0;padding:10px 16px 12px 16px;border-top:5px solid {color};'>"
            f"<div style='display:flex;align-items:center;gap:10px;'>"
            f"<span style='font-size:11px;font-weight:800;color:#FFFFFF;background:{color};border-radius:999px;padding:2px 10px;white-space:nowrap;'>{tag}</span>"
            f"<div class='cmp-title'>{title}</div></div>"
            f"<div class='cmp-sub' style='margin:2px 0 8px 0;'>{desc}</div>"
            f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;'>{fx1}{fx2}</div>"
            f"{own}</div>"
        )

    st.markdown(
        "<div style='display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:stretch;'>"
        + _mt_card(
            "mt-ahp", "#5B46F6", "01 · AHP", "AHP — Analytic Hierarchy Process",
            "Divide each value by its column total, then average each row to get the priority vector.",
            _fx_block("Priority weights", "W<sub>i</sub> = (1 / n) Σ (a<sub>ij</sub> / Σ a<sub>kj</sub>)"),
            _fx_block("Consistency check", "CR = CI / RI &lt; 0.10"),
            ahp_own.replace("margin-top:10px", "margin-top:8px").replace("padding:9px 12px", "padding:6px 12px"),
        )
        + _mt_card(
            "mt-top", "#10B981", "02 · TOPSIS", "TOPSIS — Ideal solution",
            "Normalize the matrix, apply AHP weights, then measure distance from the ideal and worst solutions.",
            _fx_block("Normalization", "r<sub>ij</sub> = x<sub>ij</sub> / √Σ x<sup>2</sup><sub>ij</sub>"),
            _fx_block("Closeness score", "C<sub>i</sub> = S<sup>-</sup> / (S<sup>+</sup> + S<sup>-</sup>)"),
            top_own.replace("margin-top:10px", "margin-top:8px").replace("padding:9px 12px", "padding:6px 12px"),
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    # 3) validation: independent manual re-computation vs. the application
    _A = np.asarray(crit_matrix, dtype=float)
    _n = _A.shape[0]
    _w_man = (_A / _A.sum(axis=0)).mean(axis=1)
    _lam = float(np.mean((_A @ _w_man) / _w_man))
    _ci_man = (_lam - _n) / max(_n - 1, 1)
    _ri = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}.get(_n, 1.12)
    _cr_man = _ci_man / _ri if _ri else 0.0
    _ci_all = _sm / np.maximum(_sp + _sm, 1e-12)
    _app_top = ranked_df.set_index("Company")["TOPSIS_Score"].to_dict()
    _man_winner = _comp_list[int(np.argmax(_ci_all))]

    # (group, measure, manual, application, tolerance, is_text)
    checks = []
    for j_v, c_v in enumerate(CRITERIA):
        checks.append(("AHP weights", f"{c_v} weight", float(_w_man[j_v]), float(crit_w[j_v]), 0.001, False))
    checks.append(("Consistency", "Consistency index CI", float(_ci_man), float(crit_ci), 0.001, False))
    checks.append(("Consistency", "Consistency ratio CR", float(_cr_man), float(crit_cr), 0.001, False))
    for k_v, comp_v in enumerate(_comp_list):
        if comp_v in _app_top:
            checks.append(("TOPSIS scores", f"{comp_v} closeness", float(_ci_all[k_v]), float(_app_top[comp_v]), 0.005, False))
    checks.append(("Final decision", "Best alternative", _man_winner, winner_company, None, True))

    def _ok(c_):
        return (c_[2] == c_[3]) if c_[5] else abs(c_[2] - c_[3]) <= c_[4]
    n_ok = sum(1 for c_ in checks if _ok(c_))
    n_tot = len(checks)
    all_ok = n_ok == n_tot
    num_checks = [c_ for c_ in checks if not c_[5]]
    max_dev = max((abs(c_[2] - c_[3]) for c_ in num_checks), default=0.0)
    pct_ok = n_ok / max(n_tot, 1) * 100.0
    ring_col = "#10B981" if all_ok else "#F97316"

    group_meta = [
        ("AHP weights", "#5B46F6", "#F3F0FF", "#C9BEFF", "Weights re-derived from your comparison matrix"),
        ("Consistency", "#0EA5E9", "#F0F9FF", "#BAE6FD", "CI and CR recomputed with the RI table"),
        ("TOPSIS scores", "#10B981", "#ECFDF5", "#A7F3D0", "Closeness re-derived for every partner"),
        ("Final decision", "#F97316", "#FFF7ED", "#FDBA74", "Does the manual winner match the app?"),
    ]
    chips = []
    for g_name, g_col, g_bg, g_bd, g_desc in group_meta:
        g_items = [c_ for c_ in checks if c_[0] == g_name]
        if not g_items:
            continue
        g_ok = sum(1 for c_ in g_items if _ok(c_))
        g_good = g_ok == len(g_items)
        chips.append(
            f"<div style='background:{g_bg};border:1px solid {g_bd};border-left:5px solid {g_col};border-radius:12px;padding:9px 12px;'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
            f"<span style='font-size:12.5px;font-weight:800;color:#0F172A;'>{esc(g_name)}</span>"
            f"<span style='font-size:11px;font-weight:800;color:{'#047857' if g_good else '#C2410C'};'>{'✓' if g_good else '!'} {g_ok}/{len(g_items)}</span></div>"
            f"<div style='font-size:10.5px;color:#475569;margin-top:2px;line-height:1.35;'>{esc(g_desc)}</div></div>"
        )
    badge_bg, badge_fg = ("#ECFDF5", "#059669") if all_ok else ("#FFF7ED", "#EA580C")
    st.markdown(
        "<div class='q-card' style='margin:10px 0 6px 0;padding:0;overflow:hidden;box-shadow:0 10px 28px rgba(60,40,180,0.10);'>"
        "<div style='background:linear-gradient(120deg,#F3F0FF 0%,#FFF7ED 100%);border-bottom:1px solid #E3E6F0;padding:12px 18px;"
        "display:flex;justify-content:space-between;align-items:center;'>"
        "<div><div class='cmp-title'>Manual validation</div>"
        "<div class='cmp-sub' style='margin:0;'>Manual calculations compared with the application, re-computed independently from your inputs</div></div>"
        f"<span style='background:{badge_bg};color:{badge_fg};font-size:11px;font-weight:700;padding:4px 10px;border-radius:999px;white-space:nowrap;'>"
        f"{'✓' if all_ok else '!'} {n_ok}/{n_tot} checks matched</span></div>"
        "<div style='display:grid;grid-template-columns:auto 1fr;gap:18px;align-items:center;padding:14px 18px;'>"
        f"<div style='display:flex;align-items:center;gap:14px;'>"
        f"<div style='width:84px;height:84px;border-radius:50%;background:conic-gradient({ring_col} {pct_ok:.1f}%, #E2E8F0 0);display:flex;align-items:center;justify-content:center;'>"
        f"<div style='width:62px;height:62px;border-radius:50%;background:#FFFFFF;display:flex;flex-direction:column;align-items:center;justify-content:center;'>"
        f"<span style='font-size:17px;font-weight:800;color:#0F172A;line-height:1;'>{pct_ok:.0f}%</span>"
        f"<span style='font-size:9px;color:#64748B;font-weight:700;'>MATCH</span></div></div>"
        f"<div><div style='font-size:10.5px;color:#64748B;font-weight:700;'>LARGEST DIFFERENCE</div>"
        f"<div style='font-size:20px;font-weight:800;color:#0F172A;font-variant-numeric:tabular-nums;'>{max_dev:.4f}</div>"
        f"<div style='font-size:10.5px;color:#64748B;'>within rounding tolerance</div></div></div>"
        f"<div style='display:grid;grid-template-columns:repeat(2,1fr);gap:8px;'>{''.join(chips)}</div></div></div>",
        unsafe_allow_html=True,
    )

    v_trs = []
    for g_v, m_v, man_v, app_v, tol_v, txt_v in checks:
        ok_v = _ok((g_v, m_v, man_v, app_v, tol_v, txt_v))
        g_col_v = next((gm[1] for gm in group_meta if gm[0] == g_v), "#64748B")
        man_s = esc(man_v) if txt_v else f"{man_v:.4f}"
        app_s = esc(app_v) if txt_v else f"{app_v:.4f}"
        diff_s = "–" if txt_v else f"{abs(man_v - app_v):.4f}"
        tol_s = "exact" if txt_v else f"± {tol_v:g}"
        v_trs.append(
            f"<tr><td><span style='display:inline-block;width:8px;height:8px;border-radius:50%;background:{g_col_v};margin-right:8px;'></span>{esc(m_v)}</td>"
            f"<td>{man_s}</td><td>{app_s}</td><td>{diff_s}</td><td style='color:#64748B;'>{tol_s}</td>"
            f"<td style='color:{'#059669' if ok_v else '#EA580C'};font-weight:700;'>{'✓ Matched' if ok_v else '! Check'}</td></tr>"
        )
    with st.expander("Show full comparison table"):
        st.markdown(
            "<table class='q-table'><thead><tr><th>Measure</th><th>Manual recalculation</th><th>Application</th>"
            "<th>Difference</th><th>Tolerance</th><th>Status</th></tr></thead>"
            f"<tbody>{''.join(v_trs)}</tbody></table>",
            unsafe_allow_html=True,
        )

# Snapshot + CSV export footer: a quiet secondary action, shown only on the Results page
# (that's where the ranking it exports lives).
if current_page == "results":
    exp_l, exp_r = st.columns([5.0, 1.0], vertical_alignment="center")
    with exp_l:
        st.caption(
            f"Decision snapshot for **{esc(st.session_state['org_name'])}** · "
            f"Weights: {', '.join(f'{s} {p}%' for s, p in zip(CRITERIA_SHORT, display_pcts))}"
        )
    with exp_r:
        _export_df = ranked_df[["Display_Rank", "Company", "AHP_Score", "AHP_Rank", "TOPSIS_Score", "TOPSIS_Rank"]].copy()
        st.download_button(
            "Export CSV",
            icon=":material/download:",
            data=_export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"shipping_ranking_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True,
            key="btn_download_ranking_csv",
        )


# Ensure any BaseWeb inline red styles (rgb(255, 75, 75) / rgb(255, 43, 43)) are rewritten to #F97316 in the browser
components.html(
    '''
    <script>
    (function() {
      const doc = window.parent.document;
      function recolor() {
        doc.querySelectorAll('[data-testid="stSlider"] *, [data-testid="stRadio"] *').forEach(el => {
          const s = el.getAttribute('style') || '';
          if (s.includes('255, 75, 75') || s.includes('255, 43, 43') || s.toLowerCase().includes('#ff4b4b')) {
            el.setAttribute('style', s
              .replace(/rgb\(255,\s*75,\s*75\)/gi, 'rgb(249, 115, 22)')
              .replace(/rgb\(255,\s*43,\s*43\)/gi, 'rgb(249, 115, 22)')
              .replace(/#ff4b4b/gi, '#F97316')
            );
          }
        });
      }
      recolor();
      const obs = new MutationObserver(recolor);
      obs.observe(doc.body, { attributes: true, subtree: true, attributeFilter: ['style', 'class'] });
    })();
    </script>
    ''',
    height=0,
    width=0,
)
# the helper iframe is 0px tall but would still get a row gap: take it out of the layout flow
st.markdown(
    "<style>[data-testid='stElementContainer']:has(iframe[height='0']),"
    ".element-container:has(iframe[height='0']){position:absolute !important;width:0 !important;height:0 !important;overflow:hidden !important;margin:0 !important;}</style>",
    unsafe_allow_html=True,
)
