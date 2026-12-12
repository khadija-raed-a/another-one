def render_methodology_page(has_src_algorithms: bool = False):
    st.markdown(
        r"""
        <style>
        .meth-banner {
          position: relative;
          overflow: hidden;
          border-radius: 18px;
          padding: 24px 28px;
          background: linear-gradient(115deg, #24156B 0%, #4628B8 48%, #7C3AED 78%, #EA580C 118%);
          color: #FFFFFF;
          box-shadow: 0 12px 28px rgba(36, 21, 107, 0.18);
          margin-bottom: 16px;
        }
        .meth-pill {
          display: inline-block;
          font-size: 11px;
          font-weight: 700;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          padding: 4px 10px;
          border-radius: 999px;
          background: rgba(255, 255, 255, 0.16);
          border: 1px solid rgba(255, 255, 255, 0.24);
          margin-bottom: 10px;
        }
        .meth-title {
          font-family: 'Plus Jakarta Sans', sans-serif !important;
          font-size: 30px !important;
          font-weight: 800 !important;
          color: #FFFFFF !important;
          margin: 0 0 6px 0 !important;
          line-height: 1.15;
        }
        .meth-sub {
          font-size: 14px;
          color: rgba(255, 255, 255, 0.88);
          max-width: 680px;
          margin: 0;
        }
        .meth-section-card {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 16px;
          padding: 18px 20px;
          box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
          margin-bottom: 14px;
        }
        .meth-step-head {
          display: flex;
          align-items: center;
          gap: 10px;
          margin-bottom: 10px;
        }
        .meth-badge {
          width: 28px;
          height: 28px;
          border-radius: 8px;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          font-weight: 800;
          font-size: 13px;
          color: #FFFFFF;
          background: linear-gradient(135deg, #5B46F6 0%, #F97316 100%);
          flex: 0 0 auto;
        }
        .meth-goal-box {
          background: #EEF2FF;
          border-left: 4px solid #5B46F6;
          border-radius: 10px;
          padding: 11px 14px;
          font-size: 13.5px;
          color: #1E293B;
          margin: 8px 0 14px 0;
        }
        .meth-level-box {
          background: #F8FAFC;
          border: 1px solid #E2E8F0;
          border-radius: 12px;
          padding: 12px 14px;
          height: 100%;
        }
        .meth-level-tag {
          font-size: 11px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          color: #5B46F6;
          margin-bottom: 4px;
        }
        .meth-formula-box {
          background: linear-gradient(90deg, #F5F3FF 0%, #FFF7ED 100%);
          border: 1px solid #DDD6FE;
          border-radius: 12px;
          padding: 12px 16px;
          text-align: center;
          font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
          font-size: 14px;
          font-weight: 700;
          color: #312E81;
          margin: 12px 0;
        }
        .meth-topsis-step {
          display: flex;
          gap: 12px;
          align-items: flex-start;
          padding: 10px 12px;
          border-radius: 12px;
          background: #F8FAFC;
          border: 1px solid #E2E8F0;
          margin-bottom: 8px;
        }
        .meth-step-num {
          min-width: 24px;
          height: 24px;
          border-radius: 999px;
          background: #FFF7ED;
          border: 1px solid #FDBA74;
          color: #EA580C;
          font-size: 12px;
          font-weight: 800;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          margin-top: 1px;
        }
        </style>

        <div class="meth-banner">
          <div class="meth-pill">Guide · Decision Methodology</div>
          <h1 class="meth-title">How the decision is made</h1>
          <p class="meth-sub">How AHP and TOPSIS turn pairwise priorities and carrier metrics into a clear shipping partner recommendation.</p>
        </div>

        <h3 style="margin: 6px 0 4px 0;">How the decision model works</h3>
        <p style="color:#64748B;font-size:13.5px;margin-bottom:14px;">
          This decision-support system pairs <b>AHP</b> to derive criterion weights with <b>TOPSIS</b> to rank shipping companies against ideal-best and ideal-worst profiles.
        </p>

        <div class="meth-section-card">
          <div class="meth-step-head">
            <span class="meth-badge">1</span>
            <span style="font-weight:700;font-size:16px;color:#0F172A;">Decision problem and hierarchy</span>
          </div>
          <div style="font-weight:700;font-size:13.5px;color:#0F172A;">Goal</div>
          <div class="meth-goal-box">
            Identify the most suitable shipping company based on operational cost, speed, reliability, reach, and COD settlement performance.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    l1, l2, l3 = st.columns(3)
    with l1:
        st.markdown(
            '<div class="meth-level-box"><div class="meth-level-tag">Level 1 · Goal</div>'
            '<div style="font-size:13px;color:#334155;">Select the best-performing shipping partner for your fulfillment needs.</div></div>',
            unsafe_allow_html=True,
        )
    with l2:
        st.markdown(
            '<div class="meth-level-box"><div class="meth-level-tag">Level 2 · Criteria</div>'
            '<div style="font-size:13px;color:#334155;">Five criteria: shipping cost, delivery time, returns &amp; damage, geographic coverage, and COD settlement.</div></div>',
            unsafe_allow_html=True,
        )
    with l3:
        st.markdown(
            '<div class="meth-level-box"><div class="meth-level-tag">Level 3 · Alternatives</div>'
            '<div style="font-size:13px;color:#334155;">All shipping companies currently active in your comparison dataset.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    saaty_df = pd.DataFrame({
        "Saaty Scale": ["1", "3", "5", "7", "9", "2, 4, 6, 8", "1/2 to 1/9"],
        "Interpretation": [
            "Equal importance",
            "Moderate importance",
            "Strong importance",
            "Very strong importance",
            "Extreme importance",
            "Intermediate compromise values",
            "Reciprocal (less important criterion)",
        ],
    })

    engine_note = (
        "Active engine: using <code>src.algorithms</code> for weight synthesis and scoring."
        if has_src_algorithms
        else "Active engine: using built-in AHP &amp; TOPSIS calculation routines."
    )

    st.markdown(
        f"""
        <div class="meth-section-card">
          <div class="meth-step-head">
            <span class="meth-badge">2</span>
            <span style="font-weight:700;font-size:16px;color:#0F172A;">AHP — Determining criterion weights</span>
          </div>
          <p style="font-size:13.5px;color:#334155;margin-bottom:10px;">
            Analytic Hierarchy Process (AHP) converts pairwise judgments on the Saaty scale into normalized criterion weights (summing to <b>100%</b>) and checks logical consistency.
          </p>
          <div class="meth-formula-box">
            CI = (&lambda;<sub>max</sub> &minus; n) / (n &minus; 1) &nbsp;&nbsp;&bull;&nbsp;&nbsp; CR = CI / RI
          </div>
          <p style="font-size:13px;color:#64748B;margin:6px 0 0 0;">
            A Consistency Ratio (<b>CR &lt; 0.10</b>) indicates coherent pairwise comparisons relative to the Random Index (RI). {engine_note}
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.dataframe(saaty_df, use_container_width=True, hide_index=True)

    st.markdown(
        r"""
        <div class="meth-section-card" style="margin-top:12px;">
          <div class="meth-step-head">
            <span class="meth-badge">3</span>
            <span style="font-weight:700;font-size:16px;color:#0F172A;">TOPSIS — Ranking the companies</span>
          </div>
          <p style="font-size:13.5px;color:#334155;margin-bottom:10px;">
            TOPSIS ranks alternatives by how close they are to an <b>ideal best</b> profile and how far they sit from an <b>ideal worst</b> profile:
          </p>
          <div class="meth-topsis-step">
            <span class="meth-step-num">1</span>
            <div style="font-size:13px;color:#334155;"><b>Build the decision matrix:</b> Rows represent shipping companies and columns represent the five criteria.</div>
          </div>
          <div class="meth-topsis-step">
            <span class="meth-step-num">2</span>
            <div style="font-size:13px;color:#334155;"><b>Normalize &amp; weight values:</b> Scale each criterion column and apply the AHP priority weights, accounting for cost vs. benefit direction.</div>
          </div>
          <div class="meth-topsis-step">
            <span class="meth-step-num">3</span>
            <div style="font-size:13px;color:#334155;"><b>Compute closeness score:</b> Measure Euclidean distance to ideal best and worst solutions; higher closeness scores rank #1.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
