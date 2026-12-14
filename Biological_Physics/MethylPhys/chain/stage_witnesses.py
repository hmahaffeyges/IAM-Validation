"""Stage 6 of identification (ID-TOOLBOX, 2026-12-13): each called cell's independent witnesses, read from what the chain has already measured
on the sample, before any cell's score is reported. A cell two witnesses speak against is not confirmed and its scores are withheld.
witnesses(o, Ccpg=None) changes the bundle o in place (o["candidate_witnesses"]; each_cell.cells[c]["confirmed"]; the separated score's status)."""



def witnesses(o, _Ccpg=None):
    _ec = o.get("each_cell") if isinstance(o.get("each_cell"), dict) else {}
    _st = (((o.get("atlas_layers") or {}).get("identifier_stack") or {}).get("cells") or {})
    _W = {}; _unconf = []
    _ln = ((o.get("identification_prep") or {}).get("line") or {}); _vw = {}
    try:
        import stage_atlas_layers as _ALv
        if _ln.get("applied") and _Ccpg is not None:
            _vw = (_ALv.valley_witness(_Ccpg, list((_ec.get("cells") or {}).keys()), float((_ln.get("held_axis") or {}).get("read")), float((_ln.get("bare_axis") or {}).get("law") or 0.013)).get("cells") or {})
    except Exception as _e_v: _vw = {}; o["valley_witness_error"] = f"{type(_e_v).__name__}: {_e_v}"[:200]
    for _c, _row in (_ec.get("cells") or {}).items():
        w = {}
        s_ = _st.get(_c) or {}
        if s_.get("stacked_share_over_se") is not None: w["birthmarks_stacked"] = bool(s_["stacked_share_over_se"] >= 2)
        bd = (_row.get("bare") or {}); hd = (_row.get("held") or {})
        for nm, d in (("own_unique_runs_bare", bd), ("own_unique_runs_held", hd)):
            if d.get("status") == "OK" and d.get("pi") is not None and d.get("se"): w[nm] = bool(d["pi"] >= 2 * d["se"])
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
        _W[_c] = dict(witnesses=w, against=nfail, confirmed=bool(nfail < 2))
        if nfail >= 2: _unconf.append(_c)
    o["candidate_witnesses"] = dict(status="OK", rule="each called cell's independent witnesses: its birthmarks stacked with brilliance weights (z >= 2), its own unique runs (its molecules' share at least 2 SE above 0), LAWPRINT naming its type; a cell two witnesses speak against is not confirmed and its scores are withheld",
                                    cells=_W, not_confirmed=_unconf, valleys=_vw, siblings=((o.get("fragment_channel") or {}).get("siblings")), reliability_by_injection=((o.get("cell_shares") or {}).get("confirmation") or {}).get("reliability_by_injection"),
                                    laboratory_split="the laboratory-split maps calibrate the laboratory term (atlas_layers.lab_split); a per-candidate split needs the call run on each laboratory's reference: owed")
    for _c in _unconf:
        if isinstance(_ec.get("cells", {}).get(_c), dict): _ec["cells"][_c]["confirmed"] = False
        _sp = (_ec.get("separated") or {}).get("cells") or {}
        if isinstance(_sp.get(_c), dict): _sp[_c]["status"] = "NOT_CONFIRMED"; _sp[_c]["reason"] = "two independent witnesses speak against this cell's presence (candidate_witnesses)"
    return o
