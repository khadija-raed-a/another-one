import numpy as np
import pandas as pd

# جدول مؤشر الاتساق العشوائي (Random Index - RI) لمقياس Saaty حتى 15 بديل
RI_TABLE = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
    11: 1.51,
    12: 1.48,
    13: 1.56,
    14: 1.57,
    15: 1.59
}


class InconsistentJudgmentsError(ValueError):
    """Raised when a comparison matrix has CR >= 0.10 (lecture rule: revise the comparisons)."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


def matrix_from_upper_triangle(upper_values, n):
    """Build an n x n pairwise matrix from the upper-triangle values, row by row.
    Example for n=3: values are [a12, a13, a23]. Mirror cells are filled automatically."""
    upper_values = list(upper_values)
    expected = n * (n - 1) // 2
    if len(upper_values) != expected:
        raise ValueError(f"Expected {expected} comparison values for {n} alternatives, got {len(upper_values)}.")
    mat = np.ones((n, n), dtype=float)
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            mat[i, j] = float(upper_values[idx])
            idx += 1
    return enforce_mirror_cells(mat)


def enforce_mirror_cells(matrix):
    """
    Automatically complete Mirror Cells (a_ji = 1 / a_ij) from the upper triangle
    and enforce 1.0 on the main diagonal, matching AHP pairwise comparison rules.
    """
    mat = np.array(matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("Matrix must be square (NxN) to enforce mirror cells.")

    n = mat.shape[0]
    np.fill_diagonal(mat, 1.0)
    for i in range(n):
        for j in range(i + 1, n):
            if mat[i, j] <= 0 or np.isnan(mat[i, j]):
                raise ValueError("Upper triangle values must be strictly positive (> 0).")
            mat[j, i] = 1.0 / mat[i, j]
    return mat


def validate_pairwise_matrix(matrix, matrix_name="Matrix"):
    """
    Validate that a pairwise comparison matrix is square, contains no NaN/null values,
    has strictly positive numbers (> 0), has 1.0 on the diagonal, and satisfies
    reciprocal Mirror Cells (a_ji = 1 / a_ij) to prevent website crashes or invalid inputs.
    """
    mat = np.array(matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"{matrix_name} must be a square matrix (NxN).")
    if np.isnan(mat).any() or np.isinf(mat).any():
        raise ValueError(f"{matrix_name} contains empty or invalid (NaN/Inf) values.")
    if np.any(mat <= 0):
        raise ValueError(f"{matrix_name} must contain strictly positive values (> 0).")

    # التحقق من أن القطر الرئيسي يساوي 1 دائماً
    if not np.allclose(np.diag(mat), 1.0, atol=1e-2):
        raise ValueError(f"{matrix_name} main diagonal elements must all equal 1.0.")

    # التحقق من الخلايا المعكوسة (Mirror Cells: a_ji = 1 / a_ij) مع سماحية للتقريب العشري
    n = mat.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            expected_reciprocal = 1.0 / mat[i, j]
            if not np.isclose(mat[j, i], expected_reciprocal, rtol=0.05, atol=1e-2):
                raise ValueError(
                    f"{matrix_name} mirror cell mismatch at ({j+1},{i+1}): "
                    f"expected ~{expected_reciprocal:.4f} (1 / {mat[i, j]}), got {mat[j, i]}."
                )

    return mat


def auto_generate_pairwise_matrix(values, criterion_type="Cost"):
    """
    Automatically generate a consistent Saaty scale (1-9) pairwise comparison matrix
    from raw numerical data (runs automatically on CSV/Excel upload or live table edits).
    """
    vals = np.array(values, dtype=float)
    n = len(vals)
    if n < 2:
        raise ValueError("At least 2 alternatives are required for pairwise comparison.")
    if np.isnan(vals).any() or np.any(vals <= 0):
        raise ValueError("Values must be strictly positive numbers (> 0) to auto-generate pairwise matrices.")

    c_type = str(criterion_type).strip().lower()
    if c_type == "benefit":
        scores = vals
    elif c_type == "cost":
        scores = 1.0 / vals
    else:
        raise ValueError(f"Unknown criterion type: {criterion_type}. Must be 'Cost' or 'Benefit'.")

    # النسبة بين كل بديلين، محصورة في مقياس Saaty (1 إلى 9)، مستقلة عن باقي البيانات
    # بحيث إضافة أو حذف شركة ما تغيرش المقارنات اللي بين الشركات الباقية
    ratios = scores[:, None] / scores[None, :]

    pairwise = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            r = ratios[i, j]
            if r >= 1.0:
                val = min(9.0, max(1.0, float(r)))
                pairwise[i, j] = round(val, 4)
                pairwise[j, i] = round(1.0 / val, 4)
            else:
                val = min(9.0, max(1.0, float(1.0 / r)))
                pairwise[j, i] = round(val, 4)
                pairwise[i, j] = round(1.0 / val, 4)

    return pairwise


def calculate_ahp_weights_and_cr(matrix, matrix_name="Matrix"):
    """
    Calculate relative weights and Consistency Ratio (CR) using the Normalized Column Mean
    method only, ensuring 100% alignment with manual Excel calculations.
    Proceeds only if CR < 0.10 (Revise if CR >= 0.10).
    """
    mat = validate_pairwise_matrix(matrix, matrix_name)
    n = mat.shape[0]

    # حساب عدد المقارنات المطلوبة بالقانون n(n-1)/2
    num_comparisons = int(n * (n - 1) // 2)

    # 1. حساب مجموع كل عمود
    col_sums = np.sum(mat, axis=0)

    # 2. تطبيع المصفوفة (قسمة كل عنصر على مجموع عموده)
    normalized_matrix = mat / col_sums

    # 3. حساب الأوزان (متوسط كل صف)
    weights = np.mean(normalized_matrix, axis=1)

    # 4. حساب الاتساق (Consistency Check)
    if n <= 2:
        lambda_max = float(n)
        ci = 0.0
        cr = 0.0
    else:
        weighted_sum = np.dot(mat, weights)
        lambda_max = float(np.mean(weighted_sum / weights))
        ci = (lambda_max - n) / (n - 1)
        ri = RI_TABLE.get(n, 1.59)
        cr = ci / ri if ri != 0 else 0.0

    # شرط الاتساق حسب المحاضرة: يقبل إذا كان CR < 0.10 ويراجع إذا كان CR >= 0.10
    is_consistent = bool(cr < 0.10)
    step_details = {
        "Matrix_Size": n,
        "Num_Comparisons": num_comparisons,
        "Column_Sums": np.round(col_sums, 4),
        "Normalized_Matrix": np.round(normalized_matrix, 4),
        "Weights": np.round(weights, 4),
        "Lambda_Max": round(lambda_max, 4),
        "CI": round(float(ci), 4),
        "CR": round(float(cr), 4),
        "Is_Consistent": is_consistent,
        "Status": "Proceed (Consistent)" if is_consistent else "Revise Comparisons (Inconsistent)"
    }
    return weights, float(ci), float(cr), is_consistent, step_details


def run_ahp(criteria_matrix, alternative_matrices, company_names, criteria_names=None):
    """
    Execute the Full Analytical Hierarchy Process (AHP):
    - Criteria pairwise comparison matrix (NxN)
    - Alternative pairwise comparison matrices (MxM) for each criterion
    - Returns a standardized DataFrame (Company, Score, Rank), weights, consistency report, and full step details.
    """
    clean_companies = [str(c).strip() for c in company_names]
    if not clean_companies or len(clean_companies) < 2:
        raise ValueError("At least 2 companies/alternatives are required.")

    # حساب أوزان المعايير
    criteria_weights, crit_ci, crit_cr, crit_consistent, crit_steps = calculate_ahp_weights_and_cr(
        criteria_matrix, "Criteria Matrix"
    )

    num_companies = len(clean_companies)
    num_criteria = len(criteria_weights)

    if len(alternative_matrices) != num_criteria:
        raise ValueError(
            f"Expected {num_criteria} alternative matrices (one per criterion), but got {len(alternative_matrices)}."
        )

    if criteria_names is None:
        criteria_names = [f"Criterion {i+1}" for i in range(num_criteria)]

    # مصفوفة لتجميع أوزان الشركات تحت كل معيار
    alt_weights_matrix = np.zeros((num_companies, num_criteria))
    alt_cr_details = {}
    alt_step_details = {}

    for j in range(num_criteria):
        c_name = criteria_names[j]
        w, ci, cr, consistent, steps = calculate_ahp_weights_and_cr(
            alternative_matrices[j], f"Alternative Matrix ({c_name})"
        )
        if len(w) != num_companies:
            raise ValueError(
                f"Alternative matrix for '{c_name}' has size {len(w)}, expected {num_companies} companies."
            )
        alt_weights_matrix[:, j] = w
        alt_cr_details[c_name] = {
            "CI": round(ci, 4),
            "CR": round(cr, 4),
            "Is_Consistent": consistent
        }
        alt_step_details[c_name] = steps

    # حساب الدرجة النهائية لكل شركة (ضرب أوزان البدائل في أوزان المعايير)
    final_scores = np.dot(alt_weights_matrix, criteria_weights)

    # بناء الجدول الموحد للمخرجات
    results_df = pd.DataFrame({
        "Company": clean_companies,
        "Score": np.round(final_scores, 4)
    })
    results_df["Rank"] = results_df["Score"].rank(ascending=False, method="min").astype(int)
    results_df = results_df.sort_values(by=["Rank", "Score"], ascending=[True, False]).reset_index(drop=True)

    consistency_report = {
        "Note": (
            "With 2 alternatives CR is not defined (RI = 0), so it is treated as consistent."
            if num_companies == 2 else ""
        ),
        "Criteria_CR": round(crit_cr, 4),
        "Criteria_CI": round(crit_ci, 4),
        "Criteria_Consistent": crit_consistent,
        "Alternatives_CR": alt_cr_details,
        "All_Consistent": crit_consistent and all(v["Is_Consistent"] for v in alt_cr_details.values())
    }

    ahp_details = {
        "Criteria_Steps": crit_steps,
        "Alternative_Weights_Table": pd.DataFrame(
            np.round(alt_weights_matrix, 4), index=clean_companies, columns=criteria_names
        ),
        "Alternative_Steps": alt_step_details
    }

    return results_df, criteria_weights, consistency_report, ahp_details


def run_topsis(decision_matrix, criteria_weights, criteria_types, company_names):
    """
    Execute the TOPSIS method:
    - Input validation for dynamic data
    - Vector normalization of the decision matrix
    - Weighting using AHP criteria weights
    - Determining Ideal Best (A+) and Ideal Worst (A-) based on criterion type (Cost / Benefit)
    - Calculating Closeness Score and returning the standardized DataFrame + full step details.
    """
    clean_companies = [str(c).strip() for c in company_names]
    mat = np.array(decision_matrix, dtype=float)
    weights = np.array(criteria_weights, dtype=float)

    if mat.ndim != 2:
        raise ValueError("Decision matrix must be a 2D table (Alternatives x Criteria).")
    if np.isnan(mat).any() or np.isinf(mat).any():
        raise ValueError("Decision matrix contains empty or invalid (NaN/Inf) values.")
    if mat.shape[0] != len(clean_companies):
        raise ValueError(f"Row count ({mat.shape[0]}) does not match number of companies ({len(clean_companies)}).")
    if mat.shape[1] != len(weights) or mat.shape[1] != len(criteria_types):
        raise ValueError("Column count in decision matrix must match criteria weights and types.")

    # 1. التطبيع (قسمة كل عنصر على الجذر التربيعي لمجموع مربعات عموده)
    norm_denominators = np.sqrt(np.sum(mat ** 2, axis=0))
    # تجنب القسمة على صفر
    norm_denominators = np.where(norm_denominators == 0, 1, norm_denominators)
    normalized_mat = mat / norm_denominators

    # 2. المصفوفة الموزونة
    weighted_mat = normalized_mat * weights

    # 3. تحديد الحل المثالي (A+) والحل الأسوأ (A-)
    ideal_best = np.zeros(mat.shape[1])
    ideal_worst = np.zeros(mat.shape[1])

    for j, c_type in enumerate(criteria_types):
        c_type_clean = str(c_type).strip().lower()
        if c_type_clean == "benefit":
            ideal_best[j] = np.max(weighted_mat[:, j])
            ideal_worst[j] = np.min(weighted_mat[:, j])
        elif c_type_clean == "cost":
            ideal_best[j] = np.min(weighted_mat[:, j])
            ideal_worst[j] = np.max(weighted_mat[:, j])
        else:
            raise ValueError(f"Unknown criterion type: {c_type}. Must be 'Cost' or 'Benefit'.")

    # 4. حساب المسافة الإقليدية عن الحل المثالي (S+) والحل الأسوأ (S-)
    s_plus = np.sqrt(np.sum((weighted_mat - ideal_best) ** 2, axis=1))
    s_minus = np.sqrt(np.sum((weighted_mat - ideal_worst) ** 2, axis=1))

    # 5. حساب درجة القرب النسبي (Closeness Score)
    denom = s_plus + s_minus
    closeness_scores = np.where(denom == 0, 0.0, s_minus / denom)

    # بناء الجدول الموحد للمخرجات
    results_df = pd.DataFrame({
        "Company": clean_companies,
        "Score": np.round(closeness_scores, 4)
    })
    results_df["Rank"] = results_df["Score"].rank(ascending=False, method="min").astype(int)
    results_df = results_df.sort_values(by=["Rank", "Score"], ascending=[True, False]).reset_index(drop=True)

    details = {
        "Normalized_Matrix": np.round(normalized_mat, 4),
        "Weighted_Matrix": np.round(weighted_mat, 4),
        "Ideal_Best": np.round(ideal_best, 4),
        "Ideal_Worst": np.round(ideal_worst, 4),
        "S_Plus": np.round(s_plus, 4),
        "S_Minus": np.round(s_minus, 4)
    }

    return results_df, details


def compare_methods_table(ahp_df, topsis_df):
    """
    Merge AHP and TOPSIS result tables side-by-side into a single unified comparison DataFrame
    with automatic whitespace cleaning to guarantee no company row is ever dropped.
    """
    ahp_clean = ahp_df.copy()
    topsis_clean = topsis_df.copy()

    ahp_clean["Company"] = ahp_clean["Company"].astype(str).str.strip()
    topsis_clean["Company"] = topsis_clean["Company"].astype(str).str.strip()

    ahp_renamed = ahp_clean.rename(columns={"Score": "AHP_Score", "Rank": "AHP_Rank"})
    topsis_renamed = topsis_clean.rename(columns={"Score": "TOPSIS_Score", "Rank": "TOPSIS_Rank"})

    merged_df = pd.merge(ahp_renamed, topsis_renamed, on="Company", how="outer")
    merged_df["Rank_Difference"] = (merged_df["AHP_Rank"] - merged_df["TOPSIS_Rank"]).abs()
    merged_df = merged_df.sort_values(by=["AHP_Rank", "TOPSIS_Rank"]).reset_index(drop=True)

    return merged_df


def generate_smart_explanation(ahp_df, topsis_df):
    """
    Smart Automatic Explanation Logic:
    Compares the rankings from AHP and TOPSIS and explains the reason for winning
    or the mathematical cause behind any ranking discrepancy.
    """
    ahp_winner = ahp_df.loc[ahp_df["Rank"] == 1, "Company"].values[0]
    ahp_score = ahp_df.loc[ahp_df["Rank"] == 1, "Score"].values[0]

    topsis_winner = topsis_df.loc[topsis_df["Rank"] == 1, "Company"].values[0]
    topsis_score = topsis_df.loc[topsis_df["Rank"] == 1, "Score"].values[0]

    if ahp_winner == topsis_winner:
        explanation = (
            f"✅ **Decision Agreement & Strong Recommendation:** Both AHP and TOPSIS methods agreed on recommending "
            f"**({ahp_winner})** as the best shipping company for the annual contract "
            f"(Score: {ahp_score:.4f} in AHP, Closeness Score: {topsis_score:.4f} in TOPSIS).\n\n"
            f"**Scientific Interpretation:** This agreement proves that the winning company achieves a strong balance across "
            f"high-weight criteria, combining superior linear priority aggregation with geometric closeness to the Ideal Best (A+) "
            f"and distance from the Ideal Worst (A-)."
        )
        is_match = True
    else:
        explanation = (
            f"⚠️ **Ranking Discrepancy Between Methods:** **AHP** recommended **({ahp_winner})** (Score: {ahp_score:.4f}), "
            f"whereas **TOPSIS** recommended **({topsis_winner})** (Closeness Score: {topsis_score:.4f}).\n\n"
            f"**Mathematical Explanation for the Difference:**\n"
            f"1. **AHP Method (Linear Aggregation & Compensation):** Relies on linear weighted summation, allowing "
            f"({ahp_winner}) to rank higher if exceptional performance in a heavily weighted criterion compensates for weaknesses in others.\n"
            f"2. **TOPSIS Method (Geometric Distance & Penalty):** Measures Euclidean distance from the Ideal Best (A+) and Ideal Worst (A-); "
            f"thus, it penalizes alternatives that deviate significantly from the ideal solution in any critical criterion, favoring the more "
            f"balanced option ({topsis_winner}) across all criteria."
        )
        is_match = False

    return {
        "is_match": is_match,
        "ahp_winner": ahp_winner,
        "topsis_winner": topsis_winner,
        "explanation_text": explanation
    }


def run_full_dss_pipeline(
    decision_df,
    criteria_matrix,
    criteria_types,
    company_col="Company",
    alternative_matrices=None,
    enforce_cr=True,
):
    """
    Master Automatic Pipeline for the Streamlit Dashboard:
    Accepts an uploaded CSV/Excel DataFrame (or live-edited table) and runs the entire
    DSS workflow automatically in one single call:
    1. Extracts company names & criteria columns dynamically.
    2. Auto-generates pairwise comparison matrices if not manually provided.
    3. Executes Full AHP & checks Consistency Ratio (CR < 0.10).
    4. Executes TOPSIS using AHP criteria weights.
    5. Builds the unified comparison table & smart explanation.
    """
    if not isinstance(decision_df, pd.DataFrame):
        raise ValueError("decision_df must be a valid pandas DataFrame.")

    if company_col not in decision_df.columns:
        company_col = decision_df.columns[0]

    clean_df = decision_df.dropna(how="all").copy()
    company_names = clean_df[company_col].astype(str).str.strip().tolist()
    criteria_names = [col for col in clean_df.columns if col != company_col]

    if len(criteria_names) != len(criteria_types):
        raise ValueError(
            f"Number of criteria columns ({len(criteria_names)}) must match criteria_types ({len(criteria_types)})."
        )

    decision_matrix = clean_df[criteria_names].apply(pd.to_numeric, errors="raise").values

    # إذا لم تُمرر مصفوفات بدائل يدوية، يتم توليدها تلقائياً من البيانات المرفوعة أو المعدلة
    if alternative_matrices is None:
        alternative_matrices = [
            auto_generate_pairwise_matrix(decision_matrix[:, j], criteria_types[j])
            for j in range(len(criteria_names))
        ]

    crit_arr = np.asarray(criteria_matrix, dtype=float)
    if crit_arr.shape != (len(criteria_names), len(criteria_names)):
        raise ValueError(
            f"Criteria comparison matrix must be {len(criteria_names)}x{len(criteria_names)} "
            f"(one row per criterion), but it is {crit_arr.shape[0]}x{crit_arr.shape[1]}."
        )

    # 1. تشغيل AHP
    ahp_df, criteria_weights, consistency_report, ahp_details = run_ahp(
        criteria_matrix, alternative_matrices, company_names, criteria_names
    )

    # قاعدة المحاضرة: لو CR >= 0.10 لازم نراجع المقارنات ومنعتمدش الأوزان
    if enforce_cr and not consistency_report["All_Consistent"]:
        bad = []
        if not consistency_report["Criteria_Consistent"]:
            bad.append(f"Criteria (CR={consistency_report['Criteria_CR']:.3f})")
        for alt_name, info in consistency_report["Alternatives_CR"].items():
            if not info["Is_Consistent"]:
                bad.append(f"{alt_name} (CR={info['CR']:.3f})")
        raise InconsistentJudgmentsError(
            "Comparisons are inconsistent (CR >= 0.10). Revise these: " + ", ".join(bad),
            consistency_report,
        )

    # 2. تشغيل TOPSIS
    topsis_df, topsis_details = run_topsis(
        decision_matrix, criteria_weights, criteria_types, company_names
    )

    # 3. دمج النتائج وبناء التفسير الذكي
    comparison_df = compare_methods_table(ahp_df, topsis_df)
    explanation = generate_smart_explanation(ahp_df, topsis_df)

    weights_df = pd.DataFrame({
        "Criterion": criteria_names,
        "Type": criteria_types,
        "Weight": np.round(criteria_weights, 4),
        "Weight_Pct": np.round(criteria_weights * 100, 2)
    })

    return {
        "ahp_results": ahp_df,
        "topsis_results": topsis_df,
        "comparison_table": comparison_df,
        "weights_table": weights_df,
        "consistency_report": consistency_report,
        "explanation": explanation,
        "ahp_details": ahp_details,
        "topsis_details": topsis_details,
        "generated_alt_matrices": alternative_matrices
    }
