"""Stage 6 of identification (ID-TOOLBOX): each called cell's independent witnesses, read from what the chain has already measured
on the sample, before any cell's score is reported. A cell two witnesses speak against is not confirmed and its scores are withheld.
witnesses(o, Ccpg=None) changes the bundle o in place (o["candidate_witnesses"]; each_cell.cells[c]["confirmed"]; the separated score's status)."""
import math



NEEDED_K = 2.0          # one-sided, k = 2 (the agreed coverage)
NEEDED_MIN_MOLECULES = 30
NEEDED_RULE = ("a called cell is needed when its molecule share at its own unmethylated runs (runs every other atlas cell holds methylated) is not more than "
               "2 combined SE below its called share; the share's SE from its 95 % interval, the molecule share's from counting with the run's copy overdispersion. "
               "Only that cell, or a tissue the atlas does not hold, can leave unmethylated molecules there, so a lookalike standing in for an unnamed tissue "
               "or a relative fails it. A cell that fails is not confirmed and the call is refitted without it (the unknown-cell column takes its share).")


def _pi_se(d, phi=2.0):
    """Counting SE of a molecule share pi over the molecules read, inflated by the copy overdispersion phi (read halves, K24)."""
    try:
        pi, n = float(d.get("pi")), float(d.get("molecules") or 0)
        return (phi * max(pi * (1 - pi), 1e-12) / n) ** 0.5 if n > 0 else None
    except (TypeError, ValueError): return None


def present_or_standin(m, se_m, s, se_s, null_m=0.0, null_sd=0.0):
    """The needed decision : two states for a called cell at its own runs or probes. Present: its own molecules (or level movement)
    are there in proportion to its share, m ~ N(r s, sqrt(se_s^2 + se_m^2)) with r its readability there (r = 1 when every one of its molecules
    reads as its own). Stand-in: none are, and m reads the sample's own stand-in residue, m ~ N(null_m, sqrt(se_m^2 + null_sd^2)), with null_m and null_sd the median and robust spread of the same fit at the unmethylated runs of uncalled cells (stage_percell_law, standin_null; : a stand-in leaves a residue, not zero, and at tens of thousands of molecules a residue of 0.003-0.005 was far enough from zero to pass two absent cells on the full mix). The cell is needed when the present state is the more likely of the two at
    r = 1, the same weight to each: a relative or a lookalike standing in for an unnamed tissue reads near 0 and fails; a present cell whose
    readability at its own runs is below 1 (few runs, levels that vary along them) is not mistaken for a stand-in. readability = m / s is kept
    as its own reading. The earlier form (m not more than 2 SE below s) tested whether the share is exact, a different question, and removed a
    present megakaryocyte at 25 % (readability 0.68) on the known answers of. Sequencing only: molecules of an absent cell are not
    there to count, while a present cell's own molecules can read below 1. Arrays keep the share test (array_needed): the probe estimate is
    linear, so a present cell reads its full share, and a stand-in leaves a residue rather than zero."""
    se1 = max((se_s ** 2 + se_m ** 2) ** 0.5, 1e-9); se0 = max((se_m ** 2 + null_sd ** 2) ** 0.5, 1e-9)
    l1 = -0.5 * ((m - s) / se1) ** 2 - math.log(se1); l0 = -0.5 * ((m - null_m) / se0) ** 2 - math.log(se0)   # stand-in: the sample's own null 
    return dict(needed=bool(l1 >= l0), log_ratio_present_vs_standin=round(float(l1 - l0), 3), readability=round(float(m / s), 4) if s else None,
                z_against_share=round(float((m - s) / se1), 3))


def needed(row, share_rec, phi=2.0, null=None):
    """The needed-share test for one cell: None when not assessable (no unmethylated-side reading or fewer than NEEDED_MIN_MOLECULES)."""
    bd = (row or {}).get("bare") or {}; s = share_rec or {}
    if bd.get("status") != "OK" or bd.get("pi") is None or (bd.get("molecules") or 0) < NEEDED_MIN_MOLECULES: return None
    if s.get("share") is None or not s.get("interval_95"): return None
    _lo, _hi, _sh = float(s["interval_95"][0]), float(s["interval_95"][1]), float(s["share"])
    ses = (_hi - _lo) / 3.92; pse = _pi_se(bd, phi) or 0.0
    if not (_lo <= _sh <= _hi): ses = max(ses, max(abs(_sh - _lo), abs(_sh - _hi)) / 1.96)   # an unresolved share (outside its own 95 % range) is uncertain by at least its distance from that range
    _n = null if (null or {}).get("status") == "OK" else None
    d = present_or_standin(float(bd["pi"]), pse, float(s["share"]), ses, *((float(_n["pi_median"]), float(_n["pi_spread"])) if _n else (0.0, 0.0)))
    d["standin"] = (dict(pi=_n["pi_median"], spread=_n["pi_spread"], cells=_n["cells"]) if _n else dict(pi=0.0, spread=0.0, note="the in-sample null was not read; the stand-in is taken at zero"))
    return dict(share=round(float(s["share"]), 5), share_se=round(ses, 5), pi_bare=round(float(bd["pi"]), 5), pi_se=round(pse, 6),
                molecules=int(bd["molecules"]), z=d["z_against_share"], readability=d["readability"], log_ratio_present_vs_standin=d["log_ratio_present_vs_standin"], needed=d["needed"], standin=d["standin"])


def witnesses(o, _Ccpg=None, C=None, X=None, umap=None):
    _ec = o.get("each_cell") if isinstance(o.get("each_cell"), dict) else {}
    _st = (((o.get("atlas_layers") or {}).get("identifier_stack") or {}).get("cells") or {})
    _W = {}; _unconf = []; _need = {}; _refit = []
    _shares = {x.get("cell"): x for x in ((o.get("cell_shares") or {}).get("cells") or []) if isinstance(x, dict)}
    _ln = ((o.get("identification_prep") or {}).get("line") or {}); _vw = {}
    try:
        import stage_atlas_layers as _ALv
        if _ln.get("applied") and _Ccpg is not None:
            _vw = (_ALv.valley_witness(_Ccpg, list((_ec.get("cells") or {}).keys()), float((_ln.get("held_axis") or {}).get("read")), float((_ln.get("bare_axis") or {}).get("law") or 0.013)).get("cells") or {})
    except Exception as _e_v: _vw = {}; o["valley_witness_error"] = f"{type(_e_v).__name__}: {_e_v}"[:200]
    import stage_id_families as _FAM
    _cf = ((o.get("cell_shares") or {}).get("confirmation") or {}); _hv = ((_cf.get("halves") or {}).get("cells") or {}); _bn = ((_cf.get("banana") or {}).get("cells") or {})
    _sph = dict(status="NOT_RUN", reason="the Sphere's counts or expected point were not passed")
    if C is not None and X is not None:
        try:
            _mk = ((o.get("identification_prep") or {}).get("marker_ids") or [])
            _ex = sorted({int(umap[int(m)]) for m in _mk if umap is not None and 0 <= int(m) < len(umap)}) if _mk else None
            _sph = _FAM.sphere_witness(C, X, exclude_units=_ex)
        except Exception as _e_sp: _sph = dict(status="ERROR", reason=f"{type(_e_sp).__name__}: {_e_sp}"[:200])
    _bal = {}
    for _c, _row in (_ec.get("cells") or {}).items():
        w = {}
        _h = _hv.get(_c) or {}
        if _h: w["marker_halves"] = bool(_h.get("shows_in_both") and _h.get("agree"))
        _bw = _FAM.balance_witness(_row.get("held"))
        if _bw is not None: w["restore_balance"] = _bw["supports"]; _bal[_c] = _bw
        _sw = ((_sph.get("cells") or {}).get(_c) or {}) if isinstance(_sph, dict) else {}
        if "supports" in _sw: w["sphere_with_without"] = bool(_sw["supports"])
        s_ = _st.get(_c) or {}
        if s_.get("stacked_share_over_se") is not None: w["birthmarks_stacked"] = bool(s_["stacked_share_over_se"] >= 2)
        bd = (_row.get("bare") or {}); hd = (_row.get("held") or {})
        for nm, d in (("own_unique_runs_bare", bd), ("own_unique_runs_held", hd)):   # the SE of the molecule share pi itself (it was the rate's SE)
            _pse = _pi_se(d)
            _nl = _ec.get("standin_null") or {}; _n0, _ns = ((float(_nl["pi_median"]), float(_nl["pi_spread"])) if _nl.get("status") == "OK" and nm == "own_unique_runs_bare" else (0.0, 0.0))
            if d.get("status") == "OK" and d.get("pi") is not None and _pse: w[nm] = bool(d["pi"] - _n0 >= 2 * (_pse ** 2 + _ns ** 2) ** 0.5)   # above the sample's own stand-in null, not above zero
        _nd = needed(_row, _shares.get(_c), null=_ec.get("standin_null"))
        if _nd is not None:
            _need[_c] = _nd; w["share_at_own_bare_runs"] = _nd["needed"]
        _tc = {d_.get("cell"): d_ for d_ in ((o.get("deconv_tools") or {}).get("cells") or []) if isinstance(d_, dict)}.get(_c) or {}
        if _tc.get("filter_share") is not None and _tc.get("filter_se"): w["ilc_matched_filter"] = bool(_tc["filter_share"] >= 2 * _tc["filter_se"])
        if _tc.get("stack_z") is not None: w["tools_stack"] = bool(_tc["stack_z"] >= 2)
        _ro = (((o.get("deconv_tools") or {}).get("read_origin") or {}).get("cells") or {}).get(_c) or {}
        if _ro.get("read_share") is not None and _ro.get("read_share_se"): w["molecules_read_by_origin"] = bool(_ro["read_share"] >= 2 * _ro["read_share_se"])
        _fasg = ((o.get("fragment_channel") or {}).get("assignment") or {}); _fa = ((_fasg.get("cells") or {}).get(_c) or {})
        if _fa.get("assigned_share") is not None and (_fasg.get("molecules") or 0) > 0:   # each molecule's posterior over the present cells (read-level assignment)
            _fs = float(_fa["assigned_share"]); _fse = (max(_fs * (1 - _fs), 1e-9) / float(_fasg["molecules"])) ** 0.5; w["molecules_assigned"] = bool(_fs >= 2 * _fse)
        for _pk, _pv in ((((o.get("fragment_channel") or {}).get("siblings") or {}).get("pairs") or {}).items()):   # sibling markers: two cells of one lineage
            if not isinstance(_pv, dict) or _pv.get("status") != "OK" or not _pv.get("first_fraction_se"): continue
            _p1, _p2 = [x.strip() for x in _pk.split("|")]
            if _c not in (_p1, _p2): continue
            _own = float(_pv["first_fraction"]) if _c == _p1 else 1 - float(_pv["first_fraction"])
            w["sibling_markers"] = bool(_own >= 2 * float(_pv["first_fraction_se"]))
        if (_vw.get(_c) or {}).get("status") == "OK": w["own_valleys"] = bool(_vw[_c]["supports"])
        _sm = ((((o.get("cell_shares") or {}).get("confirmation") or {}).get("second_method") or {}).get(_c) or {})
        if isinstance(_sm, dict) and _sm.get("agrees") is not None: w["second_method_gls"] = bool(_sm["agrees"])
        lf = _row.get("law_fingerprint") or {}
        if lf.get("consistent_with_type") is not None: w["lawprint_names_the_type"] = bool(lf["consistent_with_type"])
        nfail = sum(1 for v in w.values() if v is False)
        _f1 = bool((_bn.get(_c) or {}).get("reading") == "detected") if _bn else True   # family 1: called (every row here is) and the bounded posterior detects it
        _vd = _FAM.verdict(w, _f1)
        if _c in _need and not _need[_c]["needed"]:   # the decisive test (ID-CONFIRM-STRICT): a cell whose own unmethylated runs do not carry its share is not needed
            _vd = dict(_vd, confirmed=False, reason=f"not needed: its molecule share at its own unmethylated runs ({_need[_c]['pi_bare']:.4f}) is closer to the stand-in residue read at uncalled cells' runs ({(_need[_c].get('standin') or {}).get('pi', 0.0):.4f}) than to its called share ({_need[_c]['share']:.4f}); the call is refitted without it")
            _refit.append(_c)
        _W[_c] = dict(witnesses=w, against=nfail, confirmed=_vd["confirmed"], families=_vd["families"], reason=_vd["reason"])
        if not _vd["confirmed"]: _unconf.append(_c)
    o["candidate_witnesses"] = dict(status="OK", rule="each called cell's witnesses grouped by evidence family (family_rule): confirmed when the call holds (family 1) and other CpGs (family 2) or other physics (family 3) back it with no more independent witnesses against than for; an unconfirmed cell's scores are withheld with the reason",
                                    cells=_W, not_confirmed=_unconf, needed=_need, refit_without=_refit, needed_rule=NEEDED_RULE, valleys=_vw, sphere=_sph, restore_balance=_bal, family_rule=_FAM.__doc__.split("A cell is CONFIRMED")[1].strip().replace("\n", " "), siblings=((o.get("fragment_channel") or {}).get("siblings")), reliability_by_injection=((o.get("cell_shares") or {}).get("confirmation") or {}).get("reliability_by_injection"),
                                    laboratory_split="the laboratory-split maps calibrate the laboratory term (atlas_layers.lab_split); a per-candidate split needs the call run on each laboratory's reference: owed")
    for _c in _unconf:
        if isinstance(_ec.get("cells", {}).get(_c), dict): _ec["cells"][_c]["confirmed"] = False
        _sp = (_ec.get("separated") or {}).get("cells") or {}
        if isinstance(_sp.get(_c), dict): _sp[_c]["status"] = "NOT_CONFIRMED"; _sp[_c]["reason"] = "not confirmed across the evidence families (candidate_witnesses): " + (_W.get(_c) or {}).get("reason", "")
    return o


def witnesses_array(o):
    """Stage 6 on an array sample : each called cell's witnesses that an array can give, grouped by evidence family: the second
    method (family 1); the marker halves and the birthmark stack at the probes carrying the cell's identifiers (family 2); the Information
    Sphere's with-and-without angle on the probes outside the call's markers (family 3). No molecule witnesses exist on arrays. The family rule
    (stage_id_families.verdict) decides; an unconfirmed cell's share is marked and its per-cell readings withheld."""
    import stage_id_families as _FAM
    cs = o.get("cell_shares") or {}; cf = cs.get("confirmation") or {}
    hv = ((cf.get("halves") or {}).get("cells") or {}); bn = ((cf.get("banana") or {}).get("cells") or {}); sm_ = cf.get("second_method") or {}
    st = ((o.get("array_identifier_stack") or {}).get("cells") or {}); sp = o.get("array_sphere") or {}
    W = {}; unconf = []
    for c in (cs.get("cells_called") or []):
        w = {}
        if hv.get(c): w["marker_halves"] = bool(hv[c].get("shows_in_both") and hv[c].get("agree"))
        if isinstance(sm_.get(c), dict) and sm_[c].get("agrees") is not None: w["second_method_gls"] = bool(sm_[c]["agrees"])
        s_ = st.get(c) or {}
        if s_.get("stacked_share_over_se") is not None: w["birthmarks_stacked"] = bool(s_["stacked_share_over_se"] >= 2)
        sw = (sp.get("cells") or {}).get(c) or {}
        if "supports" in sw: w["sphere_with_without"] = bool(sw["supports"])
        nd = (((o.get("array_needed") or {}).get("cells") or {}).get(c) or {})
        if nd.get("status") == "OK": w["share_at_own_unmethylated_probes"] = bool(nd["needed"])
        f1 = bool((bn.get(c) or {}).get("reading") == "detected") if bn else True
        vd = _FAM.verdict(w, f1)
        if nd.get("status") == "OK" and not nd["needed"]: vd = dict(vd, confirmed=False, reason=f"not needed: its share at the probes where only it is unmethylated ({nd['share_at_own_probes']:.4f}) is {-nd['z']:.1f} SE below its called share ({nd['share']:.4f})")
        W[c] = dict(witnesses=w, against=sum(1 for v in w.values() if v is False), confirmed=vd["confirmed"], families=vd["families"], reason=vd["reason"])
        if not vd["confirmed"]: unconf.append(c)
    o["candidate_witnesses"] = dict(status="OK", route="array", cells=W, not_confirmed=unconf, sphere=sp,
                                    family_rule=_FAM.__doc__.split("A cell is CONFIRMED")[1].strip().replace("\n", " "),
                                    not_on_arrays="molecule witnesses (restore balance, molecules by origin, molecules assigned, fragments) and the law fingerprint need reads; an array carries one level per probe")
    for r in (cs.get("cells") or []):
        if isinstance(r, dict) and r.get("cell") in W: r["confirmed"] = W[r["cell"]]["confirmed"]
    for k in ("met_a_each_cell", "cscore_each_cell"):
        sec = o.get(k)
        cells = (sec.get("cells") if isinstance(sec, dict) else None) or {}
        if isinstance(cells, dict):
            for c in unconf:
                if isinstance(cells.get(c), dict): cells[c]["confirmed"] = False; cells[c]["withheld"] = "not confirmed across the evidence families (candidate_witnesses): " + W[c]["reason"]
    return o


FOOTPRINT_Z = 2.0   # the footprint witness's threshold in SE 


def add_footprint(o):
    """The nucleosome footprint as a family-3 witness, added after the fragment channel. Each called cell's coverage dip at its
    own unique unmethylated runs (fragment_channel.F2). The full dip of a pure cell is calibrated in the sample on its brightest confirmed cell
    (dip / share), as Planck sets its gain on the brightest calibrator; a cell supports when its dip is at least FOOTPRINT_Z SE and not more
    than FOOTPRINT_Z SE below share x full dip; it speaks against when its dip falls more than FOOTPRINT_Z SE below that prediction. The
    family verdict is then recomputed and a newly unconfirmed cell's scores are withheld."""
    import stage_id_families as _FAM
    cw = o.get("candidate_witnesses") or {}; W = cw.get("cells") or {}
    F2 = ((o.get("fragment_channel") or {}).get("F2") or {})
    if not W: return o
    if F2.get("status") != "OK":
        cw["footprint"] = dict(status="NOT_AVAILABLE", reason=F2.get("reason") or "no nucleosome footprint on this input (it needs aligned reads with fragment ends: a BAM)"); return o
    fc = F2.get("cells") or {}; sh = {r["cell"]: r["share"] for r in ((o.get("cell_shares") or {}).get("cells") or []) if isinstance(r, dict) and r.get("share")}
    conf = [c for c, w in W.items() if w.get("confirmed") and (fc.get(c) or {}).get("status") == "OK" and sh.get(c)]
    if not conf:
        cw["footprint"] = dict(status="NOT_ASSESSABLE", reason="no confirmed cell with a footprint to calibrate the full dip on"); return o
    ref = max(conf, key=lambda c: sh[c]); full = fc[ref]["footprint"] / sh[ref]
    bn = ((((o.get("cell_shares") or {}).get("confirmation") or {}).get("banana") or {}).get("cells") or {})
    rec = dict(status="OK", calibrated_on=ref, full_dip=round(float(full), 5), cells={})
    for c, w in W.items():
        v = fc.get(c) or {}
        if v.get("status") != "OK" or not v.get("footprint_se") or c not in sh: continue
        d, se = float(v["footprint"]), float(v["footprint_se"]); exp = sh[c] * full
        below = (exp - d) / se; sup = bool(d / se >= FOOTPRINT_Z and below <= FOOTPRINT_Z); ag = bool(below > FOOTPRINT_Z)
        if sup or ag: w["witnesses"]["nucleosome_footprint"] = sup
        rec["cells"][c] = dict(dip=round(d, 5), se=round(se, 5), expected=round(exp, 5), z_dip=round(d / se, 2), z_below_expected=round(below, 2), supports=sup, against=ag)
        f1 = bool((bn.get(c) or {}).get("reading") == "detected") if bn else True
        vd = _FAM.verdict(w["witnesses"], f1); was = w.get("confirmed")
        w.update(confirmed=vd["confirmed"], families=vd["families"], reason=vd["reason"], against=sum(1 for x in w["witnesses"].values() if x is False))
        nc_ = cw.setdefault("not_confirmed", [])
        if was and not vd["confirmed"]:
            nc_.append(c); ec = o.get("each_cell") or {}
            if isinstance((ec.get("cells") or {}).get(c), dict): ec["cells"][c]["confirmed"] = False
            sp = (ec.get("separated") or {}).get("cells") or {}
            if isinstance(sp.get(c), dict): sp[c]["status"] = "NOT_CONFIRMED"; sp[c]["reason"] = "not confirmed across the evidence families (candidate_witnesses, after the footprint): " + vd["reason"]
        elif vd["confirmed"] and c in nc_: nc_.remove(c)
    cw["footprint"] = rec
    return o
