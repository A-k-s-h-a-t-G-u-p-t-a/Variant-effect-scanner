"""Antimicrobial resistance case study view for the Streamlit app.

This page presents a NEGATIVE result: it documents where the scanner fails and why.
It is evidence about the model, not a resistance lookup or design tool, and the page
says so wherever a reader might mistake one for the other.
"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.amr import AMBLER_MAX, AMBLER_MIN, AMBLER_SKIPS, LANDMARKS, TEM1_DMS_ID, ambler_to_seq, \
    seq_to_ambler, tem1_sequence
from src.evaluate import RESULTS, cached_logprobs
from src.score import entropy_from_logprobs

AMR_OUT = RESULTS / "amr"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
CRITICAL, MUTED, GRID = "#d03b3b", "#52514e", "#dddcd8"
MATURE_START = 24
SUPPRESSOR_SCORE = 2.0

CLASS_LABELS = {"esbl": "Extended spectrum", "irt": "Inhibitor resistant",
                "esbl_irt": "Both", "narrow_spectrum": "Narrow spectrum",
                "unknown": "Uncharacterised"}
CLASS_COLORS = {"esbl": ORANGE, "irt": AQUA, "esbl_irt": VIOLET,
                "narrow_spectrum": BLUE, "unknown": MUTED}


@st.cache_data
def load_amr():
    """Every table the page needs. Returns None if the pipeline has not been run."""
    needed = ["dms_labels.csv", "mutations.csv", "variants.csv", "auc_results.json",
              "label_thresholds.json", "control_dms.json", "gap_tests.json",
              "stratification.json", "passenger_check.json", "suppressors.json"]
    if not all((AMR_OUT / f).exists() for f in needed):
        return None
    d = {
        "dms": pd.read_csv(AMR_OUT / "dms_labels.csv").rename(columns={"DMS_score": "dms_score"}),
        "muts": pd.read_csv(AMR_OUT / "mutations.csv", keep_default_na=False),
        "variants": pd.read_csv(AMR_OUT / "variants.csv", keep_default_na=False),
    }
    for key in ["auc_results", "label_thresholds", "control_dms", "gap_tests",
                "stratification", "passenger_check", "suppressors"]:
        d[key] = json.loads((AMR_OUT / f"{key}.json").read_text())
    # The corrected analysis. Optional so the page still opens on an older results
    # directory, in which case the blind-spot tab says what to run.
    for key in ["phase2c", "phase2e", "phase4_shv", "phase4_synthesis",
                "ctxm_numbering_case_study"]:
        f = AMR_OUT / f"{key}.json"
        d["ctxm_numbering" if key.startswith("ctxm") else key] = (
            json.loads(f.read_text()) if f.exists() else None)
    d["seq"] = tem1_sequence()
    d["entropy"] = entropy_from_logprobs(cached_logprobs(None, None, TEM1_DMS_ID, d["seq"]))
    return d


# Predictors that assign ONE value per residue, which every substitution there inherits.
# For these the by-substitution figure is invalid rather than merely a different question.
PER_POSITION = {"ESMC-300M entropy", "ESMC-600M entropy", "ESM-2 650M entropy",
                "Pfam entropy", "Position in sequence", "Active-site proximity",
                "Semantic change (L1)"}


def _tem_rows(d):
    """TEM's paired table, normalised to the shape the SHV table already uses."""
    return [{"predictor": r["predictor"],
             "per_position": r["predictor"] in PER_POSITION,
             "position": r["position"]["auc"], "position_lo": r["position"]["lo"],
             "position_hi": r["position"]["hi"], "substitution": r["substitution"],
             "shift": r["inflation"]}
            for r in d["phase2e"]["resistance_by_position"]]


def _shv_rows(d):
    return [dict(r) for r in d["phase4_shv"]["table"]]


def paired_table(rows):
    return pd.DataFrame([{
        "Predictor": ("• " if r["per_position"] else "") + r["predictor"],
        "By residue": r["position"],
        "95% CI": f"[{r['position_lo']:.3f}, {r['position_hi']:.3f}]",
        "By substitution": r["substitution"],
        "Shift": r["shift"],
    } for r in sorted(rows, key=lambda r: -r["position"])])


def tab_replication(d):
    syn, shv, ctxm = d.get("phase4_synthesis"), d.get("phase4_shv"), d.get("ctxm_numbering")
    if not syn:
        st.info("Run `scripts/amr/phase4_synthesis.py` to populate this tab.")
        return

    st.markdown(
        "The TEM result could have been a property of TEM. So the whole analysis was repeated "
        "in a second family, with the predictions **committed to version control before any "
        "number from that family existed**. What was being tested is the *artefact*, not the "
        "biological conclusion — which is why the replication does not need a deep mutational "
        "scan, and could run in a family that has none."
    )

    st.markdown("#### The mechanism replicates, and more strongly")
    t, s = syn["per_family"]["TEM"], syn["per_family"]["SHV"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Displacement vs value · TEM", f"r = {t['corr_shift_vs_substitution']['r']:+.3f}")
    c1.caption(f"p = {t['corr_shift_vs_substitution']['p']:.1g}")
    c2.metric("Displacement vs value · SHV", f"r = {s['corr_shift_vs_substitution']['r']:+.3f}")
    c2.caption(f"p = {s['corr_shift_vs_substitution']['p']:.1g}")
    c3.metric("Spread amplification", f"{t['variance_ratio']:.2f}× / {s['variance_ratio']:.2f}×")
    c3.caption("TEM / SHV, by substitution ÷ by residue")

    st.success(
        "**A constant offset is ruled out twice.** SHV's six model readouts split by sign: "
        "all three entropies are pushed **above** chance by the by-substitution analysis and "
        "all three log-ratios **below** it, starting from by-residue values that are "
        "statistically indistinguishable. The artefact moves a predictor away from chance in "
        "whichever direction it already leans, manufacturing apparent anti-skill as readily "
        "as apparent skill. This is the finding that replicated — the *structure* of the "
        "distortion, not its size."
    )
    st.warning(
        f"**What did not replicate: the size.** The mean displacement across per-residue "
        f"predictors is {t['shift_per_position']['mean']:+.3f} in TEM and only "
        f"{s['shift_per_position']['mean']:+.3f} in SHV — about six times smaller, though "
        f"still positive in {s['shift_per_position']['n_positive']} of "
        f"{s['n_per_position']} predictors. The magnitude is family-specific on top of being "
        "predictor-specific, so it can never be published as a correction factor."
    )

    st.markdown("#### The pre-registered verdicts")
    v = syn["verdicts"]
    st.dataframe(pd.DataFrame([
        {"": k, "Prediction": v[k]["statement"], "Verdict": v[k]["verdict"]}
        for k in ("P1", "P2", "P3", "P4")]), hide_index=True, width="stretch")
    with st.expander("P3 was falsified — the condition, and the caveat that does not rescue it"):
        st.markdown(
            "P3 predicted that *the shift is larger where more substitutions share a "
            "position*, with the falsification condition written down in advance: "
            "*falsified if the family with the more extreme imbalance shows the smaller "
            "mean absolute shift*.\n\n"
            f"SHV has the more extreme imbalance (R = {syn['substitutions_per_position']['SHV']['R']:.3f} "
            f"against TEM's {syn['substitutions_per_position']['TEM']['R']:.3f}) and the "
            "smaller mean shift. That is exactly the recorded condition, so P3 is "
            "**falsified**.\n\n"
            "The caveat belongs beside that verdict, not in front of it: the two families' "
            "negative sets are defined differently — TEM's are substitutions the assay "
            "labelled neutral, SHV's are every possible substitution at a non-resistance "
            "residue — so R does not measure the same quantity in both. With two families "
            "the comparison was never inferential, which the pre-registration said when it "
            "assigned P3 low confidence. It is recorded as failed, not rescued."
        )

    st.error(
        f"**Power got worse, not better.** We predicted a second family would tighten the "
        f"detectable floor. It did not: SHV carries only {shv['n_resistance_positions']} "
        f"residues with catalogued resistance substitutions against TEM's 39, because its "
        f"catalogue concentrates on a few sites (G238S and E240K dominate). SHV's minimum "
        f"detectable area under the curve is **{shv['minimum_detectable_auc']:.3f}** against "
        "roughly 0.64 for TEM. Both nulls are therefore **no evidence of discrimination, "
        "not evidence of none** — effects below about 0.65 can be neither ruled in nor out."
    )

    st.caption(
        f"Scope: replicated in **one** independent family. A third, CTX-M, was excluded — see "
        f"the numbering tab. Predictor sets differ ({len(_shv_rows(d))} for SHV against "
        f"{len(_tem_rows(d))} for TEM; semantic change needs roughly four hours of forward "
        f"passes and displaced least of any TEM predictor). TEM on the matched 16-predictor "
        f"set gives r = {syn['per_family']['TEM_matched']['corr_shift_vs_substitution']['r']:+.3f} "
        f"and {syn['per_family']['TEM_matched']['variance_ratio']:.2f}× — stronger than the "
        "unmatched figures, so nothing is lost by insisting on the matched comparison."
    )

    if ctxm:
        st.markdown("#### CTX-M: a gate that passed every internal check and was still wrong")
        st.markdown(
            "CTX-M was meant to be a second replication. It produced neither a replication "
            "nor a null, and is kept for a different reason.\n\n"
            "**It has no resistance contrast.** Every phenotyped CTX-M entry in the snapshot "
            "is `2be` — 168 of 168. The family *is* the extended-spectrum phenotype, so "
            "there is no narrow-spectrum baseline to contrast against, unlike TEM-1 and "
            "SHV-1.\n\n"
            "**And its structure is numbered against its own literature.** Deriving the "
            "mapping from 4HBT gave a structure 98.1% identical to CTX-M-1, a clean offset, "
            "and **all eight class A landmarks on the correct residue** — and it was still "
            "wrong. CTX-M-15's defining substitution came out as D239G where the literature "
            "says D240G. 4HBT is deposited with *continuous* numbering, while the Ambler "
            "convention omits 239 and 253. **The error passes every landmark check because "
            "all eight landmarks sit at or below residue 236.**"
        )
        conc = ctxm["concordance"]
        st.dataframe(pd.DataFrame([
            {"Numbering hypothesis": k,
             "Agreement with TEM-1": conc[k]["vs_TEM"]["concordance"],
             "Agreement with SHV-1": conc[k]["vs_SHV"]["concordance"]}
            for k in conc]), hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.1f%%")
                           for c in ["Agreement with TEM-1", "Agreement with SHV-1"]})
        st.caption(
            f"Detecting it without trusting any variant name: the Ambler scheme exists so "
            f"equivalent residues across class A enzymes share a number, which makes "
            f"cross-family concordance a test with no free parameters. The control sets the "
            f"ceiling — **TEM-1 against SHV-1 agrees on "
            f"{ctxm['control_tem_vs_shv']['same_ambler_number']} of "
            f"{ctxm['control_tem_vs_shv']['aligned_pairs_with_numbers']} aligned residues, "
            f"{100 * ctxm['control_tem_vs_shv']['concordance']:.1f}%** — two mappings derived "
            f"independently from different structures and reference sequences. Imposing the "
            f"skips improves CTX-M against both independently "
            f"({ctxm['gain_vs_tem']:+.3f} and {ctxm['gain_vs_shv']:+.3f}), and CTX-M-15 and "
            f"CTX-M-32 then both read D240G."
        )
        st.warning(
            "**This remains a repair we applied, not one the deposited structure supports.** "
            "The coordinate file and the convention disagree, and we chose the convention. "
            "The transferable warning is that conserved-landmark checks cannot catch this "
            "when the landmarks precede the discrepancy — and in class A beta-lactamases "
            "they all do."
        )


def unit_figure(rows):
    """Substitution-level against corrected position-level value, one row per predictor."""
    rows = sorted(rows, key=lambda r: r["position"])
    names = [r["predictor"] for r in rows]
    fig = go.Figure()
    for r, n in zip(rows, names):
        fig.add_trace(go.Scatter(
            x=[r["substitution"], r["position"]], y=[n, n], mode="lines",
            line={"color": GRID, "width": 2}, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=[r["substitution"] for r in rows], y=names, mode="markers", name="counting substitutions",
        marker={"color": BLUE, "size": 10, "line": {"color": "white", "width": 1.5}},
        hovertemplate="%{y}<br>by substitution %{x:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[r["position"] for r in rows], y=names, mode="markers",
        name="one row per residue (corrected)",
        marker={"color": CRITICAL, "size": 11, "symbol": "diamond",
                "line": {"color": "white", "width": 1.5}},
        error_x={"type": "data", "symmetric": False,
                 "array": [r["position_hi"] - r["position"] for r in rows],
                 "arrayminus": [r["position"] - r["position_lo"] for r in rows],
                 "color": CRITICAL, "thickness": 2, "width": 0},
        hovertemplate="%{y}<br>by residue %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0.5, line={"color": MUTED, "width": 1.5, "dash": "dash"})
    fig.update_layout(
        height=36 * len(rows) + 150, margin={"l": 10, "r": 20, "t": 46, "b": 10},
        title="Every apparent resistance signal was a unit-of-analysis artefact",
        xaxis={"title": "area under the curve, resistance vs neutral", "range": [0.22, 0.86],
               "gridcolor": GRID, "constrain": "domain"},
        yaxis={"gridcolor": GRID},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.16, "x": 0},
        plot_bgcolor="white", paper_bgcolor="white")
    return fig


def tab_blind_spot(d):
    e = d.get("phase2e")
    if e is None:
        st.info("Run `scripts/amr/phase2e.py` to populate this tab.")
        return
    rows = e["resistance_by_position"]
    by_name = {r["predictor"]: r for r in rows}
    lof = {r["predictor"]: r for r in e["lof_by_position"]}

    st.markdown(
        "Our scanner asks one question of every mutation: **does this break the protein?** "
        "Antibiotic-resistance mutations do not break the enzyme — they *extend what it can do*. "
        "So we predicted the scanner would miss them, and it does. **The harder finding is that "
        "nothing else detects them either**, including the laboratory assay — and that three "
        "drafts of this page reported a signal that turned out to be a counting artefact."
    )

    ent = by_name["ESMC-300M entropy"]["position"]
    assay = by_name["Measured assay"]["position"]
    lr_lof = lof["ESMC-300M log-ratio"]["position"]
    c1, c2, c3 = st.columns(3)
    for col, label, a, help_text in [
        (c1, "Resistance · model entropy", ent,
         "By residue, the correct unit for a score that is constant within a residue."),
        (c2, "Resistance · measured assay", assay,
         "A direct laboratory measurement on the same residues. Also chance."),
        (c3, "Loss of function · model", lr_lof,
         "The positive control: the same pipeline detects a real effect when one exists.")]:
        col.metric(label, f"{a['auc']:.3f}")
        col.caption(f"95% CI [{a['lo']:.3f}, {a['hi']:.3f}]")

    st.error(
        "**The correction.** Seven of these predictors assign one value per *residue*, which every "
        "substitution at that residue then inherits. Scoring them per *substitution* weights each "
        "residue by how many catalogued variants it happens to have — and residues near the active "
        f"site have more (correlation −0.56 with distance to the catalytic serine, p = 0.0002). "
        f"The comparison draws **1.36 resistance rows per resistance residue against 9.32 neutral "
        f"rows per neutral residue**. Recomputed one row per residue, model entropy falls from "
        f"**0.647 to {ent['auc']:.3f}** and active-site proximity from **0.724 to "
        f"{by_name['Active-site proximity']['position']['auc']:.3f}**. "
        "A clustered bootstrap does not fix this: it corrects the interval and leaves the point "
        "estimate wrong."
    )

    fam = "TEM-1"
    if d.get("phase4_shv"):
        fam = st.segmented_control("Family", ["TEM-1", "SHV-1"], default="TEM-1",
                                   key="amr_family", width="stretch")
    shown = _tem_rows(d) if fam == "TEM-1" else _shv_rows(d)
    st.plotly_chart(unit_figure(shown), width="stretch")

    st.markdown(f"#### {fam}: all {len(shown)} predictors, both units side by side")
    table = paired_table(shown)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f")
        for c in ["By residue", "By substitution", "Shift"]})
    st.caption(
        "• marks a per-residue predictor, for which the by-substitution figure is **invalid** "
        "rather than merely a different question. Every interval contains 0.5 except semantic "
        "change, which is significantly below chance. The shift is **not** a constant: it ranges "
        "from −0.124 to +0.176 and correlates +0.881 with the by-substitution value itself, so it "
        "pushes predictors away from chance in whichever direction they already leaned. It has to "
        "be recomputed per predictor, never applied as a published offset."
    )

    st.success(
        "**Why this is a result about the problem, not about the models.** The measured assay "
        f"fails too ({assay['auc']:.3f} [{assay['lo']:.3f}, {assay['hi']:.3f}]). A direct "
        "laboratory experiment on the same residues cannot separate resistance from neutral "
        "either, because it measures ampicillin fitness and extended-spectrum resistance is "
        "activity against a drug it never applied. Meanwhile every predictor is strong on loss of "
        f"function at the same unit — the log-ratio reaches {lr_lof['auc']:.3f} and the assay "
        "0.999 — so the pipeline detects real effects when they are present."
    )

    tiers = (d.get("phase2c") or {}).get("check1", {}).get("by_tier")
    st.markdown("#### The one finding that survives every correction")
    st.markdown(
        "Splitting resistance residues by strength of evidence separates two populations the "
        "aggregate had blended. Residues with **independent single-mutation evidence** sit "
        "genuinely close to the catalytic serine (**11.3 Å** against 18.2 Å for neutral residues, "
        "area under the curve **0.848 [0.759, 0.924]**). Residues seen only alongside other "
        "mutations do not (18.0 Å, **0.502 [0.398, 0.608]** — exact chance). Enrichment inside "
        "conventional pocket radii decays with distance as a real active-site effect should: "
        "×2.78 within 8 Å, ×2.23 within 10 Å, ×1.39 within 12 Å, ×1.17 within 15 Å."
    )
    st.warning(
        "**This rests on ten residues.** It was run as a test of whether proximity was predicting "
        "the *curator* rather than the biology; a curation artefact predicts the opposite pattern, "
        "so that explanation is refuted. It is reported as the surviving positive result and as a "
        "hypothesis for the next protein family, not as a predictor anyone should use."
    )

    st.info(
        "**Practical conclusion.** On this enzyme, no zero-shot readout, no alignment statistic, "
        "no structural measure and no laboratory assay identifies which residues host resistance "
        "mutations. With 39 resistance residues the intervals are about ±0.10 wide, so this is "
        "**no evidence of discrimination, not evidence of none** — effects below roughly 0.64 can "
        "be neither ruled in nor out."
    )
    retired_note()


def retired_note():
    with st.expander("Four results we retired, and the control that caught each"):
        st.markdown(
            "Each of these led a draft of this page, and each was destroyed by a control built "
            "afterwards. They are recorded rather than quietly deleted, because the controls are "
            "the transferable part of the work.\n\n"
            "**Retired: 0.412, \"resistance keeping original activity\".** It compared 38 "
            "substitutions the assay calls neutral against ~2,263 others the assay *also* calls "
            "neutral — two groups defined as identical on the only measured axis. "
            "*Caught by the assay-as-predictor control*, which scored **the assay itself at "
            "0.501** there. A comparison on which ground truth scores at chance cannot be "
            "evidence about a model.\n\n"
            "**Retired: 0.456, variant-level additive scoring.** Catalogued variants often pair a "
            "destabilising resistance change with a stabilising suppressor; summing their scores "
            "lets them cancel. *Caught by mutation-count stratification* — the model degrades with "
            "every extra summed term while the assay stays flat (chart below). All analysis moved "
            "to the substitution level, where no summation occurs.\n\n"
            "**Retired: \"resistance substitutions are positionally clustered\".** Sequence index "
            "scored 0.593, which we attributed to clustering. *Caught by testing against the right "
            "null*: resistance residues are **not** clustered (mean nearest-neighbour spacing 3.31 "
            "against 3.60 expected, p = 0.25). The real mechanism is a **location shift** — "
            "resistance substitutions sit 24 residues further along the sequence on average "
            "(p = 0.021), and a monotone index turns that into area under the curve.\n\n"
            "**Retired: entropy 0.647 and active-site proximity 0.724.** Both are per-residue "
            "quantities scored per substitution. *Caught by recomputing at the residue level*, "
            "where they fall to **0.492** and **0.558**, both spanning chance. Two checks confirm "
            "it: entropy at resistance and neutral residues is indistinguishable (1.320 against "
            "1.303 nats, p = 0.95), and the measured assay shows the same shift (0.667 → 0.491), "
            "which a real biological signal would not.\n\n"
            "One control was retired too. **Distance matching leaked**: it returned 0.622 for "
            "distance itself where 0.500 is required, because a window centred on a residue "
            "collects more comparators from the more densely populated side. Replaced by "
            "residualisation, which is exactly calibrated and asserts it before any result is read."
        )
        st.plotly_chart(mutation_count_figure(st.session_state["_amr_strat"]), width="stretch")


def mutation_count_figure(strat):
    order = ["1 mutation", "2 mutations", "3 or more"]
    fig = go.Figure()
    for col, color, name in [("dms_score", AQUA, "measured assay"),
                             ("model_score", ORANGE, "model score")]:
        vals = [strat[k][col]["auc"] for k in order]
        fig.add_trace(go.Scatter(
            x=order, y=vals, mode="lines+markers", name=name,
            line={"color": color, "width": 2.5}, marker={"size": 11},
            error_y={"type": "data", "symmetric": False,
                     "array": [strat[k][col]["hi"] - strat[k][col]["auc"] for k in order],
                     "arrayminus": [strat[k][col]["auc"] - strat[k][col]["lo"] for k in order],
                     "color": color, "thickness": 1.5},
            hovertemplate="%{x}<br>AUC %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0.5, line={"color": MUTED, "width": 1, "dash": "dash"},
                  annotation_text="chance", annotation_position="top right")
    fig.update_layout(height=340, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      title={"text": "Additive scoring degrades the model but not the assay",
                             "font": {"size": 13}},
                      xaxis={"title": "mutations carried by the variant"},
                      yaxis={"title": "area under the curve", "gridcolor": GRID, "range": [0.25, 1]},
                      legend={"orientation": "h", "y": -0.25, "yanchor": "top"},
                      plot_bgcolor="white")
    return fig


def tab_by_class(d):
    dms, muts, thresholds = d["dms"], d["muts"], d["label_thresholds"]
    st.markdown(
        "The same groups of mutations, seen two ways: what the **model predicts** on the left, "
        "and what the **laboratory measured** on the right. Resistance mutations sit with the "
        "harmless ones, not the damaging ones — while the suppressors sit far above everything."
    )
    res = muts[muts.is_resistance]
    sup = res[res.model_score > SUPPRESSOR_SCORE]
    groups = [
        ("Neutral<br>(measured)", dms[dms.fitness_label == "neutral"], BLUE),
        ("Loss of function<br>(measured)", dms[dms.fitness_label == "lof"], CRITICAL),
        ("Resistance<br>substitutions", res[res.model_score <= SUPPRESSOR_SCORE], ORANGE),
        ("Suppressor-like", sup, AQUA),
    ]
    col = st.radio("Show", ["model_score", "dms_score"], horizontal=True,
                   format_func=lambda c: {"model_score": "What the model predicts",
                                          "dms_score": "What the laboratory measured"}[c])
    titles = {"model_score": "model score (log-ratio) — negative means predicted damaging",
              "dms_score": "measured fitness under the original antibiotic — low means broken"}
    fig = go.Figure()
    for name, d, color in groups:
        v = d[col].dropna().values
        if not len(v):
            continue
        fig.add_trace(go.Violin(y=v, name=f"{name}<br>n={len(v):,}", line_color=color,
                                fillcolor=color, opacity=.35, meanline_visible=False,
                                box_visible=True, points="all" if len(v) < 100 else False,
                                marker={"size": 5, "opacity": .75},
                                hovertemplate="%{y:.2f}<extra></extra>"))
    fig.update_layout(height=520, margin={"l": 10, "r": 10, "t": 20, "b": 10}, showlegend=False,
                      yaxis={"title": titles[col], "gridcolor": GRID}, plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")

    t = thresholds
    st.caption(
        f"Loss of function and neutral are separated at **{t['trough']:+.3f}**, the trough of the "
        f"fitness density between its two modes ({t['lof_mode']:+.2f} and {t['neutral_mode']:+.2f}) — "
        f"not a round number and not the median. Mutations within ±{t['margin']} of the trough are "
        f"excluded as ambiguous ({t['counts'].get('ambiguous', 0)} of {sum(t['counts'].values()):,})."
    )


# ------------------------------------------------------------------ tab 3: the mechanism

def tab_entropy(d):
    muts, seq, entropy, aucs = d["muts"], d["seq"], d["entropy"], d["auc_results"]
    st.markdown(
        "**Entropy** is how unsure the model is about which amino acid belongs at a position: "
        "0 means total certainty, about 3.0 means anything goes. This is the mechanism behind "
        "the blind spot."
    )
    res = muts[muts.is_resistance]
    sup = res[res.model_score > SUPPRESSOR_SCORE]
    res_pos = sorted(res.seq_pos.unique())
    cat = {a: ambler_to_seq(a) for a in LANDMARKS}
    means = aucs["C3_entropy_means"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Catalytic positions", f"{means['catalytic']:.3f} nats", help="n=8, the active-site chemistry")
    c2.metric("Resistance positions", f"{means['resistance']:.3f} nats",
              help=f"n={len(res_pos)} — statistically indistinguishable from the protein average")
    c3.metric("Protein average", f"{means['mature_protein']:.3f} nats", help="n=263")

    amb = np.array([seq_to_ambler(p) for p in range(MATURE_START, len(seq) + 1)])
    ent = entropy[MATURE_START - 1:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=amb, y=ent, mode="lines", name="entropy at each position",
                             line={"color": BLUE, "width": 1.2}, fill="tozeroy",
                             fillcolor="rgba(42,120,214,0.12)",
                             text=[f"{seq[p-1]}{seq_to_ambler(p)}" for p in range(MATURE_START, len(seq)+1)],
                             hovertemplate="%{text}<br>entropy %{y:.2f} nats<extra></extra>"))
    fig.add_hline(y=float(np.mean(ent)), line={"color": MUTED, "width": 1, "dash": "dash"},
                  annotation_text=f"protein mean {np.mean(ent):.2f} nats",
                  annotation_position="top left",
                  annotation={"font": {"size": 11, "color": MUTED}, "bgcolor": "white"})
    fig.add_trace(go.Scatter(
        x=[seq_to_ambler(p) for p in res_pos], y=entropy[np.array(res_pos) - 1], mode="markers",
        name=f"resistance positions (n={len(res_pos)})",
        marker={"color": ORANGE, "size": 9, "line": {"color": "white", "width": 1}},
        text=[f"{seq[p-1]}{seq_to_ambler(p)}" for p in res_pos],
        hovertemplate="%{text}<br>entropy %{y:.2f} nats<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=list(cat), y=[entropy[p - 1] for p in cat.values()], mode="markers",
        name=f"catalytic positions (n={len(cat)})",
        marker={"color": CRITICAL, "size": 13, "symbol": "triangle-down",
                "line": {"color": "white", "width": 1}},
        text=[f"{seq[cat[a]-1]}{a}" for a in cat],
        hovertemplate="%{text}<br>entropy %{y:.2f} nats<extra></extra>"))
    if len(sup):
        fig.add_trace(go.Scatter(
            x=[seq_to_ambler(p) for p in sup.seq_pos], y=entropy[sup.seq_pos.values - 1],
            mode="markers+text", name=f"suppressor-like (n={len(sup)})",
            marker={"color": AQUA, "size": 16, "symbol": "star",
                    "line": {"color": "white", "width": 1}},
            text=sup.mutation, textposition="top center", textfont={"size": 10, "color": AQUA},
            hovertemplate="%{text}<br>entropy %{y:.2f} nats<extra></extra>"))
    fig.update_layout(height=430, margin={"l": 10, "r": 10, "t": 20, "b": 10}, hovermode="closest",
                      xaxis={"title": "position (Ambler numbering)", "gridcolor": GRID,
                             "range": [amb[0], amb[-1]]},
                      yaxis={"title": "entropy (nats) — low means the model is certain",
                             "gridcolor": GRID, "range": [0, 3.05]},
                      legend={"orientation": "h", "y": -0.2, "yanchor": "top"}, plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    if len(sup):
        st.info(
            f"**The suppressor positions (stars) sit at {sup.entropy.mean():.2f} nats** — well below "
            f"the protein mean of {means['mature_protein']:.2f}. These are positions the model has a "
            "definite opinion about, unlike the resistance positions scattered around the average. "
            "See the *Stability finding* tab."
        )

    cat_t, oth_t = aucs["C3_resistance_vs_catalytic"], aucs["C3_resistance_vs_all_other_positions"]
    st.success(
        "**What this shows.** The model's constraint landscape has essentially **one axis**: the "
        "catalytic core versus everything else. It is near-certain about the eight active-site "
        f"residues ({means['catalytic']:.3f} nats, effectively zero) and carries almost no "
        f"positional information anywhere else ({means['mature_protein']:.2f} nats on average). "
        "Gain of function happens entirely inside that undifferentiated remainder, so the model has "
        "no signal to give there — not because those positions are special, but because they are not."
    )
    st.error(
        "**Tested directly, and it does not separate them.** Comparing entropy at the 39 resistance "
        "residues against the 181 neutral residues gives **0.492 [0.388, 0.595]** — chance. The two "
        "sets have indistinguishable entropy (1.320 against 1.303 nats, p = 0.95). An earlier "
        "version of this page reported 0.647 here; that figure counted substitutions rather than "
        "residues, and *The blind spot* tab explains why it was invalid."
    )
    st.markdown(
        f"- Resistance positions **are** far less constrained than catalytic ones: "
        f"P(higher) = {cat_t['effect']:.3f}, p = {cat_t['p']:.1e}. This was hypothesis H3, and it holds.\n"
        f"- But they are **not** more tolerant than the protein at large: "
        f"P = {oth_t['effect']:.3f}, p = {oth_t['p']:.2f}. The original expectation that resistance "
        f"occurs at unusually tolerant sites is **not supported**. They are simply ordinary."
    )


# ------------------------------------------------------------------ tab 4: variant explorer

def tab_stability(d):
    muts, sup_data, variants = d["muts"], d["suppressors"], d["variants"]
    res = muts[muts.is_resistance].copy()
    # n_variants in mutations.csv counts every catalogued variant; here we want resistance ones
    res_vars = variants[variants.is_resistance & (variants.n_mutations > 0)]
    counts = {}
    for m in res_vars.mutations:
        for t in (x for x in m.split(";") if x):
            counts[t] = counts.get(t, 0) + 1
    res["n_resistance_variants"] = res.mutation.map(lambda t: counts.get(t, 0))
    sup = res[res.model_score > SUPPRESSOR_SCORE].sort_values("model_score", ascending=False)
    st.markdown(
        "This is the positive finding inside the negative one, and it supplies the mechanism. "
        "A **compensatory suppressor** is a stabilising change that rescues a destabilising "
        "resistance change. The model has no stability data and no labels of any kind — yet:"
    )
    c1, c2, c3 = st.columns(3)
    top = sup.iloc[0]
    c1.metric(f"{top.mutation} model score", f"{top.model_score:+.2f}",
              help="A known global suppressor of destabilising resistance mutations")
    c2.metric("Its rank in the protein", "1 of 5,434",
              help="Out of every possible single substitution in TEM-1")
    c3.metric("Substitutions scoring above +2",
              f"{sup_data['fraction_of_all_substitutions_above_threshold']:.2%}",
              help="So a score above +2 is already unusual")

    st.dataframe(
        sup[["mutation", "model_score", "dms_score", "entropy",
             "n_resistance_variants"]].rename(columns={
            "mutation": "Substitution", "model_score": "Model score",
            "dms_score": "Measured fitness", "entropy": "Entropy at position",
            "n_resistance_variants": "Resistance variants containing it"}),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.2f")
                       for c in ["Model score", "Measured fitness", "Entropy at position"]})

    st.markdown("#### Is rank 1 just luck in a thin tail?")
    st.markdown(
        "The first thing a reviewer would ask. So the whole top of the protein-wide list was "
        "inspected: the **other eighteen substitutions in the top twenty have no catalogued role "
        "of any kind**. Two of twenty belong to the resistance set, against 0.21 expected by "
        "chance. The model's favourable tail also tracks reality — its top 100 substitutions have "
        "a median measured fitness of −0.015 against −0.064 for the neutral set, the fit end even "
        "of the already-fit group. Position 182 is flagged twice over: M182S is rank 3 independently."
    )
    st.success(
        "**What the model can and cannot see.** Will this mutation break the enzyme? Yes — by "
        "residue the log-ratio reaches 0.899 and the assay 0.999. Will it stabilise a destabilised "
        "enzyme? Apparently yes — it ranks a known suppressor first of 5,434. Will it let the "
        "enzyme attack a *new* drug? No — and neither does anything else tested, including the "
        "laboratory assay: see *The blind spot*. Folding and stability are written into the "
        "evolutionary record, because a protein that cannot fold leaves no descendants. Affinity "
        "for a drug the lineage has never met is not."
    )
    st.caption(
        "Caveat: we have no direct stability measurement here. The claim is that the model scores "
        "a *known* suppressor favourably, not that it predicts stability in general. Two "
        "substitutions in one protein cannot carry more than that."
    )


def tab_variants(variants, muts):
    st.markdown(
        "The catalogued TEM variants, with the score our model gives each one. This table is here "
        "as **evidence about the model**: the point is that its scores do not line up with the "
        "clinical classes. Variant names, mutation lists and phenotype classes are public "
        "surveillance records from BLDB; the scores are ours."
    )
    usable = variants[variants.n_mutations > 0].copy()
    usable["Class"] = usable["class"].map(CLASS_LABELS)

    chosen = st.multiselect("Phenotype classes", list(CLASS_LABELS.values()),
                            default=["Extended spectrum", "Inhibitor resistant", "Narrow spectrum"])
    view = usable[usable["Class"].isin(chosen)]

    fig = go.Figure()
    for cls, label in CLASS_LABELS.items():
        d = view[view["class"] == cls]
        if not len(d):
            continue
        fig.add_trace(go.Scatter(
            x=d.n_mutations, y=d.additive_score, mode="markers", name=label,
            marker={"color": CLASS_COLORS[cls], "size": 9, "opacity": .8,
                    "line": {"color": "white", "width": 1}},
            text=d.variant,
            hovertemplate="%{text}<br>%{x} mutation(s)<br>score %{y:.2f}<extra></extra>"))
    fig.update_layout(height=400, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      title={"text": "Model score against number of mutations — the classes overlap",
                             "font": {"size": 13}},
                      xaxis={"title": "mutations in the variant", "gridcolor": GRID, "dtick": 1},
                      yaxis={"title": "additive model score", "gridcolor": GRID},
                      legend={"orientation": "h", "y": -0.22, "yanchor": "top"}, plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    st.error(
        "**Variant-level scores are confounded — do not read an area under the curve off this.** "
        "Multi-mutation variants are scored by summing their single-mutation scores, and many pair "
        "a destabilising resistance change with a stabilising suppressor, so the two cancel. The "
        "model's apparent performance degrades with every extra summed term while the measured "
        "assay's does not. The headline analysis is done at the substitution level, where no "
        "summation is involved. See *\"Two numbers we retired\"* on the first tab."
    )

    show = view[["variant", "Class", "n_mutations", "additive_score", "mean_score",
                 "phenotype", "phenotype_uncertain"]].rename(columns={
        "variant": "Variant", "n_mutations": "Mutations", "additive_score": "Model score (sum)",
        "mean_score": "Model score (mean)", "phenotype": "Bush-Jacoby group",
        "phenotype_uncertain": "Class uncertain"})
    st.dataframe(show.sort_values("Model score (sum)"), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f")
                                for c in ["Model score (sum)", "Model score (mean)"]})
    st.caption(f"{len(view)} variants shown. Full tables, including the substitution-level data, "
               f"are in `results/amr/`.")


# ------------------------------------------------------------------ tab 5: the numbering gate

def tab_numbering(seq):
    st.markdown(
        "Before computing anything, we had to prove we could convert between two numbering systems. "
        "The literature numbers these residues by a **structural convention** (Ambler numbering), "
        "not by position in the sequence — and the offset **changes partway along the protein**, "
        "because two numbers are skipped entirely."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Skipped Ambler numbers", ", ".join(map(str, AMBLER_SKIPS)))
    c2.metric("Match under sequence numbering", "4,996 / 4,996")
    c3.metric("Match under Ambler numbering", "247 / 4,996", delta="-95%", delta_color="inverse")
    st.error(
        "**Why this gate mattered.** Had the two conventions been confused, 95% of the laboratory "
        "data would have been attached to the wrong residue — and nothing would have raised an "
        "error. The result would simply have been noise. The mapping was therefore *derived* from "
        "the 1BTL crystal structure, which is itself numbered in the Ambler convention, rather "
        "than taken on trust from any source."
    )

    st.markdown("#### Try the conversion")
    a, b = st.columns(2)
    amb = a.number_input("Ambler number", AMBLER_MIN, AMBLER_MAX, 70, key="amr_amb")
    if amb in AMBLER_SKIPS:
        a.error(f"Ambler {amb} does not exist in this numbering scheme — that is the trap.")
    else:
        sp = ambler_to_seq(int(amb))
        note = " · a conserved catalytic residue" if amb in LANDMARKS else ""
        a.success(f"Ambler {amb} → sequence position **{sp}**, which is **{seq[sp-1]}**{note}")

    sp = b.number_input("Sequence position", MATURE_START, len(seq), 68, key="amr_seq")
    b.success(f"Sequence position {sp} ({seq[int(sp)-1]}) → Ambler **{seq_to_ambler(int(sp))}**")

    st.markdown("#### The evidence the mapping is right")
    rows = [{"Ambler": a_, "Sequence position": ambler_to_seq(a_),
             "Amino acid": seq[ambler_to_seq(a_) - 1], "Expected": e,
             "Match": "yes" if seq[ambler_to_seq(a_) - 1] == e else "NO"}
            for a_, e in LANDMARKS.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "All eight conserved landmarks of this enzyme family land on the correct amino acid. "
        "Independently, mapping 116 catalogued variants through this function produced zero "
        "mismatches across 58 distinct substitutions — two unrelated sources agreeing."
    )


# ------------------------------------------------------------------ page

def render():
    st.title("Where the scanner fails: antibiotic resistance")
    data = load_amr()
    if data is None:
        st.warning(
            "The resistance case study has not been built yet. Run, in order:\n\n"
            "```\n.\\.venv\\Scripts\\python.exe scripts\\amr\\verify_numbering.py\n"
            ".\\.venv\\Scripts\\python.exe scripts\\amr\\fetch_variants.py\n"
            ".\\.venv\\Scripts\\python.exe scripts\\amr\\build_labels.py\n"
            ".\\.venv\\Scripts\\python.exe scripts\\amr\\analyze.py\n```")
        return
    st.session_state["_amr_strat"] = data["stratification"]

    st.caption(
        "A deliberate test of a limitation, on TEM beta-lactamase — the bacterial enzyme behind much "
        "of the penicillin-resistance story. Hypotheses were written down before the numbers were "
        "computed, and the unsupported one is reported alongside the supported ones."
    )
    tabs = st.tabs(["The blind spot", "Replication & numbering", "Score by class",
                    "The mechanism", "Stability finding", "Catalogued variants",
                    "The numbering gate"])
    with tabs[0]:
        tab_blind_spot(data)
    with tabs[1]:
        tab_replication(data)
    with tabs[2]:
        tab_by_class(data)
    with tabs[3]:
        tab_entropy(data)
    with tabs[4]:
        tab_stability(data)
    with tabs[5]:
        tab_variants(data["variants"], data["muts"])
    with tabs[6]:
        tab_numbering(data["seq"])
