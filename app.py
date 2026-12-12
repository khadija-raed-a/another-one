def render_methodology_page(has_src_algorithms: bool = False):
    engine_label = (
        "Active engine: using <code>src.algorithms</code> for weight synthesis and scoring."
        if has_src_algorithms
        else "Active engine: using built-in AHP &amp; TOPSIS calculation routines."
    )

    st.markdown(
        """
        <div style="
          border-radius:18px;
          padding:24px 28px;
          background:linear-gradient(115deg,#24156B 0%,#4628B8 48%,#7C3AED 78%,#EA580C 118%);
          color:#FFFFFF;
          box-shadow:0 12px 28px rgba(36,21,107,0.18);
          margin-bottom:16px;
        ">
          <div style="
            display:inline-block;font-size:11px;font-weight:700;letter-spacing:0.08em;
            text-transform:uppercase;padding:4px 10px;border-radius:999px;
            background:rgba(255,255,255,0.16);border:1px solid rgba(255,255,255,0.24);
            margin-bottom:10px;
          ">Guide · Decision Methodology</div>
          <div style="
            font-family:'Plus Jakarta Sans',sans-serif;font-size:30px;font-weight:800;
            color:#FFFFFF;margin:0 0 6px 0;line-height:1.15;
          ">How the decision is made</div>
          <div style="font-size:14px;color:rgba(255,255,255,0.9);max-width:680px;">
            How AHP and TOPSIS turn pairwise priorities and carrier metrics into a clear shipping partner recommendation.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="
          background:#FFFFFF;border:1px solid #E2E8F0;border-radius:16px;
          padding:18px 20px;box-shadow:0 4px 16px rgba(15,23,42,0.04);margin-bottom:14px;
        ">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
            <span style="
              width:28px;height:28px;border-radius:8px;display:inline-flex;align-items:center;
              justify-content:center;font-weight:800;font-size:13px;color:#FFFFFF;
              background:linear-gradient(135deg,#5B46F6 0%,#F97316 100%);
            ">1</span>
            <span style="font-weight:700;font-size:16px;color:#0F172A;">Decision problem and hierarchy</span>
          </div>
          <div style="font-weight:700;font-size:13.5px;color:#0F172A;margin-bottom:6px;">Goal</div>
          <div style="
            background:#EEF2FF;border-left:4px solid #5B46F6;border-radius:10px;
            padding:11px 14px;font-size:13.5px;color:#1E293B;margin-bottom:12px;
          ">
            Identify the most suitable shipping company based on operational cost, speed, reliability, reach, and COD settlement performance.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    l1, l2, l3 = st.columns(3)
    for col, tag, desc in [
        (l1, "Level 1 · Goal", "Select the best-performing shipping partner for your fulfillment needs."),
        (l2, "Level 2 · Criteria", "Five criteria: shipping cost, delivery time, returns & damage, geographic coverage, and COD settlement."),
        (l3, "Level 3 · Alternatives", "All shipping companies currently active in your comparison dataset."),
    ]:
        with col:
            st.markdown(
                f"""
                <div style="
                  background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;
                  padding:12px 14px;box-shadow:0 2px 10px rgba(15,23,42,0.03);
                ">
                  <div style="
                    font-size:11px;font-weight:700;text-transform:uppercase;
                    letter-spacing:0.05em;color:#5B46F6;margin-bottom:4px;
                  ">{tag}</div>
                  <div style="font-size:13px;color:#334155;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div style="
          background:#FFFFFF;border:1px solid #E2E8F0;border-radius:16px;
          padding:18px 20px;box-shadow:0 4px 16px rgba(15,23,42,0.04);margin-bottom:14px;
        ">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
            <span style="
              width:28px;height:28px;border-radius:8px;display:inline-flex;align-items:center;
              justify-content:center;font-weight:800;font-size:13px;color:#FFFFFF;
              background:linear-gradient(135deg,#5B46F6 0%,#F97316 100%);
            ">2</span>
            <span style="font-weight:700;font-size:16px;color:#0F172A;">AHP — Determining criterion weights</span>
          </div>
          <div style="font-size:13.5px;color:#334155;margin-bottom:10px;">
            Analytic Hierarchy Process (AHP) converts pairwise judgments on the Saaty scale into normalized criterion weights (summing to <b>100%</b>) and checks logical consistency.
          </div>
          <div style="
            background:linear-gradient(90deg,#F5F3FF 0%,#FFF7ED 100%);
            border:1px solid #DDD6FE;border-radius:12px;padding:12px 16px;
            text-align:center;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
            font-size:14px;font-weight:700;color:#312E81;margin-bottom:10px;
          ">
            CI = (&lambda;<sub>max</sub> &minus; n) / (n &minus; 1) &nbsp;&bull;&nbsp; CR = CI / RI
          </div>
          <div style="font-size:13px;color:#64748B;">
            A Consistency Ratio (<b>CR &lt; 0.10</b>) indicates coherent pairwise comparisons relative to the Random Index (RI). {engine_label}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
    st.dataframe(saaty_df, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    topsis_steps = [
        ("1", "Build the decision matrix:", "Rows represent shipping companies and columns represent the five criteria."),
        ("2", "Normalize & weight values:", "Scale each criterion column and apply the AHP priority weights, accounting for cost vs. benefit direction."),
        ("3", "Compute closeness score:", "Measure Euclidean distance to ideal best and worst solutions; higher closeness scores rank #1."),
    ]
    steps_html = "".join(
        f"""
        <div style="
          display:flex;gap:12px;align-items:flex-start;padding:10px 12px;
          border-radius:12px;background:#F8FAFC;border:1px solid #E2E8F0;margin-bottom:8px;
        ">
          <span style="
            min-width:24px;height:24px;border-radius:999px;background:#FFF7ED;
            border:1px solid #FDBA74;color:#EA580C;font-size:12px;font-weight:800;
            display:inline-flex;align-items:center;justify-content:center;
          ">{num}</span>
          <div style="font-size:13px;color:#334155;"><b>{title}</b> {body}</div>
        </div>
        """
        for num, title, body in topsis_steps
    )

    st.markdown(
        f"""
        <div style="
          background:#FFFFFF;border:1px solid #E2E8F0;border-radius:16px;
          padding:18px 20px;box-shadow:0 4px 16px rgba(15,23,42,0.04);margin-bottom:14px;
        ">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
            <span style="
              width:28px;height:28px;border-radius:8px;display:inline-flex;align-items:center;
              justify-content:center;font-weight:800;font-size:13px;color:#FFFFFF;
              background:linear-gradient(135deg,#5B46F6 0%,#F97316 100%);
            ">3</span>
            <span style="font-weight:700;font-size:16px;color:#0F172A;">TOPSIS — Ranking the companies</span>
          </div>
          <div style="font-size:13.5px;color:#334155;margin-bottom:10px;">
            TOPSIS ranks alternatives by how close they are to an <b>ideal best</b> profile and how far they sit from an <b>ideal worst</b> profile:
          </div>
          {steps_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
