#!/usr/bin/env python3
"""The technical record of every chain v4 report (report_v4.build calls build() here): one self-contained HTML page from the bundle, every stage's
record, the red flags, the safeguards and troubleshooting. Explained in the Chain Decoder, manual/OM_v4_decoder.md, section 14.
The gauge marker is the tared reading (tare.A_rel) whenever Stage T produced one, for whole blood and isolated neutrophils alike.
Untared isolated neutrophils: the A against the healthy reference, labelled untared. Untared whole blood: no gauge position (the number is printed).

Sections (SOP v3 section 2b, stage 13 - the v3 report carries every section the retired v2 report carried that still applies):
  the reading (Stage 0 intake, Stage 1, composition, Met-A, tare, noise gate, C-score, IAM-A when sequencing input is given),
  red flags (STOP / WITHHELD / CAUTION / NOTE, also written into the bundle as `red_flags`), safeguards (rendered-claim scan,
  formula self-test, anchors, deconvolver conformance, atlas separability), troubleshooting, integrity (file hashes), the chain's
  file inventory, run it yourself, the stage table (SOP 2b, 14 stages) and the toolkit table (PASS / FAIL / NOT_RUN / NOT_BUILT; development rows RAN / NOT_RUN / ERROR).
Every section carries an HTML id listed in REPORT_SECTIONS so a harness can check the page without parsing prose."""
import html, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CHAIN = os.path.dirname(HERE)
REPORT_SECTIONS = ("sec-reading-intake", "sec-composition", "sec-met-a", "sec-tare", "sec-noise-gate", "sec-cscore", "sec-red-flags",
                   "sec-safeguards", "sec-troubleshooting", "sec-integrity", "sec-inventory", "sec-run-yourself", "sec-stages",
                   "sec-toolkit", "sec-withheld", "sec-bundle")
# SOP v3 section 2b - the 14 stages and their status on this build (kept in step with the SOP status column)
STAGES_2B = [("0", "Intake", "running (specimen rule; sex and age optional; identifiers hashed in bundle and ledger)"), ("1", "Calibration", "running"),
             ("2", "Composition, blood groups", "running"),
             ("3", "Atlas deconvolution", "development flag --dev-atlas-e; IAM-Atlas v2.1 COMMISSIONED 2026-10-16 for three cell references (cortical neurons, lung bronchus epithelium, naive CD4 T cells; 450K) and the colon and lung blind sites; its composition (U3) development; Deconvolution tool COMMISSIONED 2026-10-17 for blood-cell shares (neutrophils, monocytes, CD4 T, CD8 T; arrays), error bars information"), ("4", "NILC component separation", "development flag --dev-nilc"),
             ("5", "Met-A", "running (neutrophils); B cells behind --dev-percell-b"),
             ("6", "C-score", "COMMISSIONED 2026-10-15 on whole blood (one-sided band, upper 1.152); IAM-A C-score in Stage Q (development)"), ("7", "IAM-A", "COMMISSIONED 2026-10-17 on healthy blood CD8 T cells (whole-genome bisulfite), read against its own reference; other specimens development"),
             ("G", "Group-A", "COMMISSIONED 2026-10-20 for groups of whole bloods run in one series (chain/stage_groupa.py): compares groups, not one person"),
             ("8", "Same-run tare", "running (self-tare II, then the median tare; self-tare II wired 2026-10-04)"),
             ("9", "Noise gate", "running (state withheld above N_max untared, and below 90 % noise-site coverage)"),
             ("10", "Directional decomposition", "development flag --dev-direction"), ("11", "Sky map", "development flag --dev-sky"),
             ("12", "Sky statistics", "development flag --dev-sky"), ("13", "Report", "running"),
             ("3b", "Trace-cell detection", "development flag --dev-trace"), ("3c", "Foreign-cell detection", "development flag --dev-foreign"),
             ("11b", "Surface brightness", "development flag --dev-brightness"),
             ("12b", "Difference map", "running with --prior-betas (per-address difference; the sky drawing is not built)")]
# toolkit stages: (stage, name, module, bundle key written when the stage is wired and runs)
TOOLKIT_STAGES = [("3", "Atlas deconvolution (atlas_e, --dev-atlas-e)", "chain/dev_stages.py", "dev:atlas_e"),
                  ("3b", "Trace-cell detection (--dev-trace)", "chain/dev_stages.py", "dev:trace"),
                  ("3c", "Foreign-cell detection (--dev-foreign)", "chain/dev_stages.py", "dev:foreign"),
                  ("4", "NILC component separation (NILC-e, --dev-nilc)", "chain/dev_stages.py", "dev:nilc"),
                  ("10", "Directional decomposition (--dev-direction)", "chain/dev_stages.py", "dev:direction"),
                  ("11", "Sky map (--dev-sky)", "chain/dev_stages.py", "dev:sky"),
                  ("11b", "Surface brightness (--dev-brightness)", "chain/dev_stages.py", "dev:brightness"),
                  ("12", "Sky statistics (--dev-sky)", "chain/sky_statistics.py", "dev:sky"),
                  ("12b", "Difference map", "chain/serial_mode.py", "difference_map")]   # 12b wired 2026-10-03; the rest behind development flags since 2026-10-04
NOT_BUILT = ["apodised mask", "beam smoothing", "cell-type covariance in the separation (GLS)",
             "Fisher degeneracy of the composition", "ILC on the residual sky", "per-specimen composition posterior",
             "cross-spectra between cell panels", "difference map drawn as a sky"]
# words the report prose must not carry (no disease, cohort or population vocabulary; the instrument reads one cell against itself)
CLAIM_SCAN = r"\b(cancer|tumou?r|leuka?emia|lymphoma|carcinoma|malignan\w*|diagnos(?!tic test)\w*|disease|cohort|population|percentile|age-matched|risk|prognos\w*|patient)\b"


def _gauge(A, lo=None, hi=None, w=640, label="", instrument="Met-A", top=None):
    """The whole cell gauge, drawn from Runtime Matrices/Gauge/cell_gauge_marks_v1.json (the book's marks) - never a bare band.
    Left to right: the floor (off the left edge), more order than healthy, Normal, over-writing, the full surface. The direction is
    CANON/foundation.json gauge_direction, remembered by the black hole: right is over-writing toward the full surface."""
    if A is None: return f'<p style="margin:2px 0"><b>{html.escape(label)}</b></p>' if label else ""   # no reading on the gauge: no gauge is drawn (2026-10-17)
    G = _load("Runtime Matrices/Gauge/cell_gauge_marks_v1.json")
    top = top or G["full_surface"][instrument] or G["full_surface"].get(instrument + "_position")   # IAM-A: the sample's own end, 0.5/eps_pred(L), passed by report_v4; the retired position form (this v3 record) keeps its own 4.26
    _nb = (G.get("normal_by_instrument") or {}).get(instrument, [G["normal"]["lo"], G["normal"]["hi"]])
    nl, nh = (_nb if _nb else (None, None))   # None: this instrument's healthy band is not measured yet, so none is drawn
    x = lambda v: 30 + int(min(max(v, 0.0), top * 1.04) / (top * 1.04) * w)
    E = html.escape
    arrow = lambda x0, y, d: f'<path d="M{x0},{y} l{-6*d},-4 l0,8 z" fill="currentColor"/>'   # apex at x0, pointing d (-1 left, +1 right)
    xm = (x(nl) + x(nh)) // 2 if nl is not None else 30 + w // 2
    out = [f'<p style="margin:2px 0"><b>{E(label)}</b></p>', f'<svg width="{w + 60}" height="150" font-family="sans-serif" style="color:#333">',
           (f'<text x="{xm}" y="26" font-size="10" text-anchor="middle" fill="#2e7d32">Normal {nl:g}&#8211;{nh:g}</text>' if nl is not None else
            f'<text x="{xm}" y="26" font-size="10" text-anchor="middle" fill="#555">healthy band not yet measured for {E(instrument)}</text>'),
           f'<rect x="30" y="34" width="{x(top) - 30}" height="18" fill="#f2f2f2"/>',
           *((f'<rect x="{x(nh)}" y="34" width="{x(top) - x(nh)}" height="18" fill="#f6d5d1"/>',
              f'<rect x="30" y="34" width="{x(nl) - 30}" height="18" fill="#d6e4f5"/>',
              f'<rect x="{x(nl)}" y="34" width="{max(2, x(nh) - x(nl))}" height="18" fill="#9fd39f"/>') if nl is not None else ()),
           f'<line x1="30" y1="28" x2="30" y2="58" stroke="#333" stroke-width="2"/>',
           f'<text x="30" y="14" font-size="10">floor {G["floor"]["A"]:g} (off scale, to the left)</text>',
           f'<line x1="{x(top)}" y1="28" x2="{x(top)}" y2="58" stroke="#111" stroke-width="3"/>',
           f'<text x="{x(top)}" y="14" font-size="10" text-anchor="end">full surface {top:g}</text>',
           f'<g style="color:#3a5f8f">{arrow(30, 80, -1)}<text x="40" y="84" font-size="10" fill="#3a5f8f">{E(G["left_region"])}</text></g>',
           f'<g style="color:#9b3a2e"><text x="{x(top) - 10}" y="100" font-size="10" fill="#9b3a2e" text-anchor="end">{E(G["right_region"])}</text>{arrow(x(top), 96, 1)}</g>',
           f'<text x="30" y="122" font-size="9" fill="#555">{E(G["floor"]["label"])}.</text>',
           f'<text x="30" y="136" font-size="9" fill="#555">{E(G["breach"]["label"])}.</text>']
    if A is not None:
        past = A > top
        out.append(f'<line x1="{x(A)}" y1="30" x2="{x(A)}" y2="56" stroke="#c0392b" stroke-width="3"/>')
        out.append(f'<text x="{x(A)}" y="68" font-size="11" font-weight="bold" fill="#c0392b" text-anchor="middle">{A:.3f}{" past the full surface" if past else ""}</text>')
    out.append("</svg>")
    # How to read the gauge, and the misreading to avoid: printed under every gauge from the marks file (author 2026-10-15)
    out.append("<p style='margin:4px 0'><b>How to read this gauge</b></p><ul style='margin:0'>" + "".join(f"<li>{E(t)}</li>" for t in G["reading"]) + "</ul>")
    out.append(f"<p style='margin:4px 0;border-left:3px solid #c0392b;padding-left:6px'><b>{E(G['misreading'].split('. ')[0])}.</b> {E(G['misreading'].split('. ', 1)[1])}</p>")
    if A is None: out.insert(1, f"<p><i>{E(label) or 'A not reported'}</i> - the gauge is shown without a position.</p>")
    return "<!--GAUGE-->" + "".join(out) + "<!--/GAUGE-->"   # the drawn gauge and its legend: the book's fixed marks, skipped by the claim scan

def _H(b):
    b = np.clip(np.asarray(b, dtype="float64"), 1e-6, 1 - 1e-6)
    return -(b * np.log2(b) + (1 - b) * np.log2(1 - b))


def _load(rel):
    try: return json.load(open(os.path.join(CHAIN, rel)))
    except Exception: return None


FLAG_ORDER = ["STOP", "FLAG", "WITHHELD", "CAUTION", "NOTE"]   # FLAG: a commissioned reading outside its band (C-Score clustered; LESSONS C27, 2026-10-18)
def red_flags(o):
    """STOP / FLAG / WITHHELD / CAUTION / NOTE, from the bundle only. Returned as a list of {level, code, text}."""
    m, t, it = o.get("met_a") or {}, o.get("tare") or {}, o.get("intake") or {}
    c, q = o.get("met_a_cscore") or {}, o.get("iam_a") or {}
    F = []
    add = lambda lv, code, txt: F.append({"level": lv, "code": code, "text": txt})
    if o.get("refusal"): add("STOP", o.get("refusal_code") or "PLATFORM_REFUSED", o["refusal"])
    if q.get("refusal"): add("STOP", "MAINTENANCE_NOT_READ", q["refusal"])
    if m.get("reason"): add("WITHHELD", "A_WITHHELD", m["reason"])
    if str(m.get("state", "")).startswith("withheld"): add("WITHHELD", "NOISE_GATE", m["state"])
    if m.get("A") is not None and t.get("A_rel") is None and m.get("specimen") == "whole blood":
        add("WITHHELD", "WHOLE_BLOOD_UNTARED", "whole blood without >= 3 same-run references: no gauge position (SOP section 3 rule 2)")
    for w in o.get("withheld", []): add("WITHHELD", "OUT_OF_SCOPE", w)
    if it.get("stage0_verdict") == "PROCEED_WITH_PENALTY": add("CAUTION", "INTAKE_PENALTY", f"Stage 0 borderline: {it.get('stage0_borderline')}")
    if o.get("intake_skipped") or (not it and o.get("met_a")): add("CAUTION", "INTAKE_NOT_RUN", "Stage 0 intake was not run on this specimen")
    for fl in it.get("flags", []) or []:
        if str(fl).startswith("STAGE1_"): add("CAUTION", "STAGE1_QC", str(fl))
    if m.get("past_entropy_ceiling"): add("CAUTION", "ENTROPY_CEILING", "methylated sites past beta 0.5: A falls as loss continues; read beta, not A")
    if m.get("noise_gate") == "above the reference arrays' range" and t.get("A_rel") is not None:
        add("NOTE", "NOISE_ABOVE_RANGE_TARED", f"noise index {m.get('noise_index')} above N_max {m.get('noise_gate_N_max')}; reading is tared, so the gate does not withhold")
    if c.get("C_call", "").startswith("above the band"): add("FLAG", "CSCORE_CLUSTERED", f"C-score {c.get('C_rel')} above the healthy band (1.152): clustered departure")
    if c.get("C") is not None and not c.get("commissioning"): add("NOTE", "CSCORE_DEVELOPMENT", "C-score printed for development: specimen outside the commissioned scope (whole blood, EPIC v1) or untared")
    if (q.get("cscore") or {}).get("C") is not None: add("NOTE", "IAMA_CSCORE_DEVELOPMENT", "IAM-A C-score printed for development (independent errors = 1, derived); band not set")
    if o.get("development"): add("NOTE", "DEVELOPMENT_FLAGS", "development stages ran behind flags: " + ", ".join(o["development"].get("flags", [])) + "; they are not part of the reading")
    add("NOTE", "DEVELOPMENT_BUILD", str(o.get("build", "development build")) + "; not a diagnostic test")
    return F


def safeguards(o, prose):
    """Rendered-claim scan, formula self-test, anchors, deconvolver conformance, atlas separability. Each PASS / FAIL / NOT_RUN."""
    m, t, a, c = o.get("met_a") or {}, o.get("tare") or {}, o.get("composition") or {}, o.get("met_a_cscore") or {}
    S = []
    hits = sorted(set(x.lower() for x in re.findall(CLAIM_SCAN, prose, flags=re.I)))
    S.append(("rendered-claim scan", "PASS" if not hits else "FAIL", "no disease, cohort or population words in the report prose" if not hits else f"found: {hits}"))
    ok = abs(_H(0.5) - 1) < 1e-9 and abs(_H(0.25) - 0.8112781244591328) < 1e-9 and _H(1e-6) < 3e-5
    det = "H(0.5) = 1, H(0.25) = 0.811278, H(0) -> 0"
    if t.get("A_rel") is not None and m.get("A") is not None and t.get("reference_median"):
        r = abs(round(m["A"] / t["reference_median"], 4) - t["A_rel"]) <= 2e-4; ok &= r; det += f"; A_rel = A / reference median ({'agrees' if r else 'DISAGREES'})"
    if m.get("A") is not None and m.get("state") and t.get("A_rel") is not None:
        st = "Normal" if 0.95 <= t["A_rel"] <= 1.05 else ("above Normal" if t["A_rel"] > 1.05 else "below Normal")
        r = t.get("state") == st; ok &= r; det += f"; tare state matches the band ({'yes' if r else 'NO'})"
    S.append(("formula self-test", "PASS" if ok else "FAIL", det))
    anc, bad = [], []
    try:
        import stage_m_met_a as SM
        anc.append(f"Normal {SM.NORMAL[0]}-{SM.NORMAL[1]}"); (bad.append("Normal band") if tuple(SM.NORMAL) != (0.95, 1.05) else None)
    except Exception as e: bad.append(f"stage_m_met_a not importable ({type(e).__name__})")
    R = _load("Runtime Matrices/Met_A_Floors/neutrophil_reference_v1_2.json"); G = _load("Runtime Matrices/Met_A_Floors/noise_gate_EPIC_v1.json")
    if R is not None and c.get("healthy_baseline") is not None:
        anc.append(f"C-score baseline {R['healthy_clustering_median']}"); (bad.append("C baseline") if R["healthy_clustering_median"] != c["healthy_baseline"] else None)
    if G is not None and m.get("noise_gate_N_max") is not None:
        anc.append(f"N_max {G['N_max']}"); (bad.append("N_max") if G["N_max"] != m["noise_gate_N_max"] else None)
    if m.get("floor") is not None:
        Fl = _load("Runtime Matrices/Met_A_Floors/metA_floors_v1_3.json")
        try:
            f0 = Fl["platforms"]["EPIC"]["neutrophils"]["floor"]; anc.append(f"neutrophil floor {round(f0, 5)}")
            (bad.append("floor") if abs(round(f0, 5) - m["floor"]) > 1e-9 else None)
        except Exception: bad.append("floor not readable")
    S.append(("anchors", "PASS" if anc and not bad else ("FAIL" if bad else "NOT_RUN"), ("; ".join(anc) + (f" | DIFFER: {bad}" if bad else "")) or "no anchor applies"))
    fr = a.get("fractions")
    if fr:
        s, mn = sum(fr.values()), min(fr.values())
        r = abs(s - 1) < 1e-6 and mn >= 0
        S.append(("deconvolver conformance", "PASS" if r else "FAIL", f"fractions sum {s:.6f}, min {mn:.4f}, residual MAE {a.get('residual_mae')}, markers {a.get('n_markers_used')} of {a.get('n_markers_total')}"))
    else:
        S.append(("deconvolver conformance", "NOT_RUN", str(a.get("note") or a.get("reason") or "no composition on this specimen")))
    ac = o.get("atlas_composition") or {}
    if ac.get("separability"):
        S.append(("atlas separability", "PASS" if all(v.get("separable") for v in ac["separability"].values()) else "FAIL", f"{sum(v.get('separable', False) for v in ac['separability'].values())} of {len(ac['separability'])} cells separable"))
    else:
        S.append(("atlas separability", "NOT_RUN", "stage 3 (atlas deconvolution) is not wired into this build"))
    return S


def troubleshooting(o):
    m, t, it = o.get("met_a") or {}, o.get("tare") or {}, o.get("intake") or {}
    T = []
    if o.get("refusal_code") == "SPECIMEN_REFUSED": T.append(("specimen refused", "intake reads whole blood, buffy coat, isolated / sorted / purified neutrophils and constructed DNA mixtures of blood cells; this specimen needs its own healthy reference before it can be read"))
    elif o.get("refusal"): T.append(("platform refused", "the chain reads EPIC v1 arrays only; a 450K or EPIC v2 array needs its own frozen healthy reference first"))
    if "neutrophil share" in str(m.get("reason", "")): T.append(("no neutrophils to read", "the composition found no neutrophils in this blood (a share of 0); the shares are printed; there is no fixed share cut: any share above 0 is read with its own detection limit"))
    if "sites measured" in str(m.get("reason", "")) or "markers measured" in str(m.get("reason", "")):
        T.append(("too few sites or markers measured", "check Stage 1 detection: probes at background are removed before the reading; re-hybridize if the array is low-signal"))
    if m.get("A") is not None and t.get("A_rel") is None:
        T.append(("untared", "run >= 3 healthy references of the same specimen type on the same slide (else the same batch) and give their untared readings with --ref-table (column A, and C for the C-Score)"))
    if str(m.get("state", "")).startswith("withheld: only"): T.append(("noise sites not measured", "fewer than 90 % of the noise sites were measured, so the array's own noise is unknown and no state is shown; re-hybridize or check the array's signal"))
    elif str(m.get("state", "")).startswith("withheld"): T.append(("noise gate", "the array's noise index is above the reference arrays' range; tare it against same-run references to get a gauge state"))
    if m.get("past_entropy_ceiling"): T.append(("entropy ceiling", "the methylated sites have fallen past beta 0.5; read the mean beta, not A"))
    if it.get("stage0_verdict") == "PROCEED_WITH_PENALTY": T.append(("intake penalty", f"borderline {it.get('stage0_borderline')}: the reading is printed with this flag"))
    if o.get("intake_skipped"): T.append(("intake not run", "the specimen was read without Stage 0 (beta table or --no-intake); intake hashes and QC are absent"))
    if not T: T.append(("none", "no condition on this specimen needs operator action"))
    return T


def toolkit_table(o):
    out = []
    for st, name, mod, key in TOOLKIT_STAGES:
        rec = (o.get("development") or {}).get(key[4:]) if key.startswith("dev:") else o.get(key)
        if rec is None: out.append((st, name, mod, "NOT_RUN", "behind a development flag (not given), or not run on this specimen" if key.startswith("dev:") else "built; not run on this specimen"))
        elif isinstance(rec, dict) and rec.get("status") == "NOT_RUN": out.append((st, name, mod, "NOT_RUN", str(rec.get("reason"))[:160]))
        elif isinstance(rec, dict) and rec.get("status") == "ERROR": out.append((st, name, mod, "ERROR", str(rec.get("reason"))[:160]))
        elif isinstance(rec, dict) and (rec.get("error") or rec.get("status") == "FAIL"): out.append((st, name, mod, "FAIL", str(rec.get("error") or rec.get("reason"))[:160]))
        elif isinstance(rec, dict) and rec.get("status") == "REFUSED": out.append((st, name, mod, "REFUSED", str(rec.get("reason"))[:160]))
        else: out.append((st, name, mod, "RAN" if key.startswith("dev:") else "PASS", ("DEVELOPMENT - not commissioned: ran on this specimen" if key.startswith("dev:") else "ran on this specimen") + (f" ({rec.get('status')})" if isinstance(rec, dict) and rec.get("status") else "")))
    out += [("12", n, "-", "NOT_BUILT", "listed under stage 12 as a tool to build") for n in NOT_BUILT]
    return out


def _table(rows, head):
    e = html.escape
    return ("<table border='1' cellpadding='3' style='border-collapse:collapse;font-size:12px'><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{e(str(x))}</td>" for x in r) + "</tr>" for r in rows) + "</table>")


def build(o, out, sid):
    m, c, t, a, intake = o.get("met_a") or {}, o.get("met_a_cscore") or {}, o.get("tare") or {}, o.get("composition") or {}, o.get("intake") or {}
    q = o.get("iam_a") or {}; s1 = intake.get("stage1_qc") or {}
    e = html.escape
    rows = "".join(f"<tr><td>{e(k)}</td><td>{v*100:.1f} %</td></tr>" for k, v in sorted((a.get("fractions") or {}).items(), key=lambda kv: -kv[1]) if v >= 0.01)
    if str(m.get("state", "")).startswith("withheld"): gA, glabel = None, f"gauge not drawn - {m['state']}"   # the noise gate withholds the state: no gauge position
    elif t.get("A_rel") is not None: gA, glabel = t["A_rel"], f"tared: A_rel {t['A_rel']} ({t.get('state')})"
    elif m.get("A") is not None and m.get("specimen") != "whole blood": gA, glabel = m["A"], f"untared: A {m['A']} against the healthy reference (no same-run references)"
    elif m.get("A") is not None: gA, glabel = None, "whole blood, untared: no gauge position until Stage T (supply >= 3 same-run references)"
    else: gA, glabel = None, ""
    P = [f"<div style='background:#fff3cd;padding:8px;border:1px solid #e0c060'><b>{e(o.get('build',''))}</b>. Not a diagnostic test.</div>",
         f"<h1>Cellular Performance Gauge - {e(sid)}</h1><p>Run {e(str(o.get('run_id')))} | specimen: {e(o.get('specimen',''))} | platform {e(str(o.get('platform','')))} | array type {e(str(o.get('array_type')))} | floors {e(str(o.get('floors_version')))} | reference {e(str(o.get('reference_version')))}</p>",
         (f"<p style='color:#a00'><b>Refused:</b> {e(o['refusal'])}</p>" if o.get("refusal") else ""),
         f"<h2 id='sec-reading-intake'>Stage 0 intake</h2><p>verdict: <b>{e(str(intake.get('stage0_verdict','not run')))}</b> | call rate: {e(str(intake.get('call_rate_status','-')))} {e(str(intake.get('call_rate','')))} | flags: {e(', '.join(map(str,intake.get('flags',[])))[:300])}</p>"
         + (f"<p>Stage 1 (recorded, not gated): poobah detection {e(str(s1.get('detection_qc')))} {e(str(s1.get('pct_probes_detected','')))} | call rate {e(str(s1.get('call_rate_status', s1.get('call_rate_note','-'))))} {e(str(s1.get('call_rate','')))} | controls {e(str(s1.get('ctrl_qc')))}</p>" if s1 else (f"<p>Stage 1 (recorded, not gated): not run - {e(str(o.get('refusal') or 'no Stage 1 record on this specimen'))}</p>" if intake else "")),
         "<h2 id='sec-composition'>Stage 2 composition (8 blood groups)</h2>" + (f"<table>{rows}</table>" if rows else f"<p>{e(str(a.get('note', a.get('reason',''))))}</p>"),
         f"<h2 id='sec-met-a'>Stage 5 Met-A - neutrophils</h2>"
         + ((lambda c: f"<p style='background:#e6f4ea;padding:6px;border:1px solid #7cb98a'><b>COMMISSIONED {e(c['date'])}</b> (Met-A, isolated neutrophils, {e(c['platform'])}). "
             f"Detection limit: a loss of <b>{c['detection_limit_pct_loss']['isolated neutrophils']:g} %</b> of the neutrophil pattern in isolated neutrophils "
             f"is the smallest loss that reliably reads outside Normal (measured); "
             f"smaller losses may read Normal. Separately, this run's references are tight enough to tell a {e(str(t.get('detection_limit_pct_loss')))} % loss "
             f"from them (2 × their spread), which shows as A_rel moving within the band.</p>")(m["commissioning"]) if m.get("commissioning") else
            (f"<p style='background:#fff4e5;padding:6px;border:1px solid #e0a040'><b>{e(m['development'])}</b></p>" if m.get("development") else ""))
         + f"{_gauge(gA, label=glabel)}<p>A = <b>{m.get('A')}</b> ({e(str(m.get('state', m.get('reason',''))))}); "
         f"neutrophil fraction {m.get('fraction')}; sites {m.get('n_sites')}; {e(str(m.get('expectation') or ('composition-matched healthy expectation (not computed: A withheld)' if m.get('specimen') == 'whole blood' else 'healthy reference')))}; shift per 1 % loss {m.get('shift_per_1pct_loss')}</p>"
         f"<p>Methylated sites mean beta {m.get('methylated_sites_mean_beta')}" + (" - <b>past the entropy ceiling: A falls as loss continues; read beta, not A</b>" if m.get('past_entropy_ceiling') else "") + "</p>",
         f"<h2 id='sec-tare'>Stage 8 same-run tare</h2><p>A_rel = <b>{t.get('A_rel')}</b> {e(str(t.get('state', t.get('reason',''))))}"
         f" | references {t.get('n_refs')} (median {t.get('reference_median')}) | detection limit: <b>{t.get('detection_limit_pct_loss')}</b> % loss of the neutrophil pattern (reference spread {t.get('reference_spread_sd')})</p>"
         f"<p>Tare method: step 1 self-tare II ({e(str((t.get('selftare_ii') or {}).get('status', 'not run')))}), then step 2 {e(str(t.get('method', 'median tare: not run')))}</p>",
         f"<h2 id='sec-noise-gate'>Stage 9 noise gate</h2><p>noise index N {m.get('noise_index')} ({m.get('noise_sites_measured')} of {m.get('noise_sites_total')} noise sites) | N_max {m.get('noise_gate_N_max')} | gate: {e(str(m.get('noise_gate')))}</p>",
         f"<h2 id='sec-cscore'>Stage 6 Met-A C-score</h2><p>C = <b>{c.get('C')}</b> (healthy = 1; healthy held-out range {c.get('healthy_range')}); tared C_rel <b>{c.get('C_rel')}</b> against {c.get('C_n_refs')} same-run references; call: <b>{e(str(c.get('C_call', 'not tared')))}</b>; {e(str(c.get('status', c.get('reason',''))))}</p>"
         + (f"<p class='commissioned'>COMMISSIONED {e(str((c.get('commissioning') or {}).get('date')))} on {e(', '.join((c.get('commissioning') or {}).get('specimens', [])))}: {e(str((c.get('commissioning') or {}).get('reading_rule')))}; detection limit {e(str((c.get('commissioning') or {}).get('detection_limit')))}</p>" if c.get('commissioning') else "<p>DEVELOPMENT - not commissioned for this specimen</p>"),
         (f"<h2 id='sec-iam-a'>Stage 7 maintenance error rate - {e(str(q.get('cell')))}</h2>"
          f"<p>maintenance error rate = <b>{q.get('maintenance_error_rate')}</b> &plusmn; {q.get('maintenance_error_rate_se')} ({e(str(q.get('state') or q.get('refusal', '')))}); "
          f"operating range {q.get('operating_range')}; held error {q.get('measured_held_error')} against IAM's Law {q.get('law_expected_held_error')} on the laboratory's term "
          f"{q.get('laboratory_term')}; held errors counted {q.get('held_errors_counted')}; pipeline {e(str(q.get('pipeline')))}</p>"
          + (f"<p id='sec-iam-a-cscore'>C-score of the held errors (DEVELOPMENT - not commissioned): C = <b>{(q.get('cscore') or {}).get('C')}</b> over {(q.get('cscore') or {}).get('n_blocks')} blocks of "
             f"{(q.get('cscore') or {}).get('block_sites')} sites (independent copy errors give 1 within {(q.get('cscore') or {}).get('se_null')}; derived, not from other readings); "
             f"halves A {((q.get('cscore') or {}).get('halves') or {}).get('A', {}).get('C')}, B {((q.get('cscore') or {}).get('halves') or {}).get('B', {}).get('C')}; band not set</p>" if q.get("cscore") else "") if q else ""),
         (f"<h2 id='sec-difference-map'>Stage 12b difference map (two draws of one person)</h2><p>{e(str(o['difference_map'].get('status')))}: "
          + (f"{o['difference_map'].get('n_addresses')} addresses both draws measured; median delta beta {o['difference_map'].get('median_dbeta')}; mean |delta beta| {o['difference_map'].get('mean_abs_dbeta')}; "
             f"q99 |delta beta| {o['difference_map'].get('q99_abs_dbeta')}; prior run {e(str(o['difference_map'].get('prior_run_id')))}. {e(o['difference_map'].get('note', ''))}"
             if o["difference_map"].get("status") == "OK" else e(str(o["difference_map"].get("reason")))) + "</p>" if o.get("difference_map") else ""),
         "<h2 id='sec-withheld'>Withheld</h2><ul>" + "".join(f"<li>{e(w)}</li>" for w in o.get("withheld", [])) + "</ul>",
         (("<h2 id='sec-development'>Development stages (behind flags) - DEVELOPMENT - not commissioned</h2><p>These ran because a development flag was given. "
           "None of them is part of the reading above, the gauge or the tare.</p>"
           + _table([(k, (v or {}).get("status"), json.dumps({x: y for x, y in (v or {}).items() if x not in ("label", "status", "tb")}, default=str)[:400])
                     for k, v in o["development"].items() if isinstance(v, dict)], ("stage", "status", "record (truncated; full record in the bundle)")))
          if o.get("development") else "")]
    F = red_flags(o); o["red_flags"] = F
    P.append("<h2 id='sec-red-flags'>Red flags</h2>" + _table([(f["level"], f["code"], f["text"]) for f in sorted(F, key=lambda f: FLAG_ORDER.index(f["level"]))], ("level", "code", "what")))
    TS = troubleshooting(o)
    WX = list((o.get("intake") or {}).get("stage0_explained") or [])   # every stop explained, in the report as well as on screen (author rule 2026-10-20)
    for k in ("cell_shares", "iam_a_intake", "iam_a"):
        x = (o.get(k) or {}).get("explained") if isinstance(o.get(k), dict) else None
        if x and x not in WX: WX.append(x)
    if WX:
        P.append("<h2 id='sec-why-stopped'>Why the chain stopped or flagged this sample</h2>" + _table(
            [(x.get("check"), x.get("outcome"), x.get("measured"), x.get("limit"), str(x.get("limit_source")) + (" (provisional)" if x.get("provisional") else ""),
              x.get("means"), x.get("what_to_do")) for x in WX],
            ("check", "outcome", "measured on this sample", "limit", "where the limit comes from", "what it means", "what to do")))
    P.append("<h2 id='sec-troubleshooting'>Troubleshooting</h2>" + _table(TS, ("condition", "what to do")))
    v = o.get("versions") or {}
    integ = [("Grn IDAT", intake.get("grn_sha256", "intake not run")), ("Red IDAT", intake.get("red_sha256", "intake not run")),
             ("chain commit", f"{v.get('chain_commit')}{' (uncommitted changes)' if v.get('chain_dirty') else ''}"), ("methylprep", v.get("methylprep")), ("python", v.get("python"))]
    P.append("<h2 id='sec-integrity'>Integrity</h2>" + _table(integ, ("item", "sha256 / version")))
    P.append("<h2 id='sec-inventory'>Chain file inventory</h2>" + _table([(k, d.get("sha256_12"), d.get("bytes")) for k, d in sorted((v.get("inputs") or {}).items())], ("file (relative to chain/)", "sha256 (12)", "bytes")))
    cmd = o.get("command")
    P.append("<h2 id='sec-run-yourself'>Run it yourself</h2><p>From <code>Biological_Physics/MethylPhys/chain/MethylPhys_Interface</code> at the chain commit above:</p><pre>"
             + e("python " + " ".join((f'"{x}"' if " " in str(x) else str(x)) for x in cmd) if cmd else "command not recorded in the bundle") + "</pre>"
             + "<p>The frozen inputs are listed in the inventory with their hashes; a reading made from the same IDATs, commit and inputs is identical.</p>")
    P.append("<h2 id='sec-stages'>The chain (SOP v3 section 2b)</h2>" + _table(STAGES_2B, ("#", "stage", "status on this build")))
    P.append("<h2 id='sec-toolkit'>Toolkit stages</h2>" + _table(toolkit_table(o), ("stage", "name", "module", "status", "note")))
    prose = re.sub(r"<[^>]+>", " ", re.sub(r"<pre>.*?</pre>|<!--GAUGE-->.*?<!--/GAUGE-->", " ", "\n".join(P), flags=re.S))   # the command line (flag names) is not prose; nor is the gauge's fixed legend (the book's marks, cell_gauge_marks_v1.json), which is a scale, not a statement about the sample (2026-10-17)
    SG = safeguards(o, prose); o["safeguards"] = [{"check": s[0], "result": s[1], "detail": s[2]} for s in SG]
    if any(s[1] == "FAIL" for s in SG):
        F.append({"level": "CAUTION", "code": "SAFEGUARD_FAIL", "text": "; ".join(f"{s[0]}: {s[2]}" for s in SG if s[1] == "FAIL")})
        P[P.index(next(x for x in P if x.startswith("<h2 id='sec-red-flags'>")))] = "<h2 id='sec-red-flags'>Red flags</h2>" + _table([(f["level"], f["code"], f["text"]) for f in sorted(F, key=lambda f: FLAG_ORDER.index(f["level"]))], ("level", "code", "what"))
    P.insert(P.index(next(x for x in P if x.startswith("<h2 id='sec-troubleshooting'>"))), "<h2 id='sec-safeguards'>Safeguards</h2>" + _table(SG, ("safeguard", "result", "detail")))
    H = [f"<html><head><meta charset='utf-8'><title>IAM chain v4, technical record - {e(sid)}</title></head><body style='font-family:sans-serif;max-width:900px'>"] + P + [
         "<details id='sec-bundle'><summary>bundle (JSON, also written beside this page)</summary><pre>" + e(json.dumps({k: v for k, v in o.items() if k != 'intake'}, indent=1, default=str)[:20000]) + "</pre></details></body></html>"]
    open(out, "w", encoding="utf-8").write("\n".join(H))
    ref = [x for x in (o.get("refusal"), q.get("refusal")) if x]
    return {"out": out, "bytes": sum(len(x) for x in H), "refusals": ref}
