"""stage_compare.py: every identification tool's finding for each candidate cell, side by side (2026-12-14).

Planck compared its separation methods map against map; IAMCell compares its tools cell against cell. For every cell any tool names
(called by the Deconvolver, detected by the banana, or carrying a stacked birthmark signal of z >= 2), one row with:
  deconvolver      the called-cell share and its 95 % interval (cell_shares)
  all_cell_fit     the same fit before the call (all 74 cells)
  second_method    the unconstrained inverse-variance (GLS) share and SE (confirmation.second_method)
  banana           the bounded posterior's reading: mean and 95 % interval, or its upper limit (confirmation.banana)
  birthmarks       the brilliance-weighted stack over the cell's stable identifiers: share and SE (atlas_layers.identifier_stack)
  matched_filter   the constrained ILC share and SE (deconv_tools.cells.filter_share)
  tools_fit        the Deconvolver tools' own fit: share and jackknife SE (deconv_tools.cells)
  by_origin        each molecule read by origin: read share and SE (deconv_tools.read_origin)
  law_channel      the tools' fit on the law's levels: share and model SE (deconv_tools.law_channel)
  confirmation_z   the cell's own stacked evidence z (confirmation.z); reliability by injection
  witnesses        for / against counts from stage 6 (candidate_witnesses)
Agreement: each share-type reading is compared with the Deconvolver's share by |x - d| <= 2 sqrt(se_x^2 + se_d^2); the row reports how
many readings agree out of how many were made. Nothing here changes a result: it lays the tools' findings beside each other."""
import math


READ_FAMILY = {"second_method": 1, "banana": 1, "matched_filter": 1, "tools_fit": 1, "law_channel": 1, "birthmarks": 2, "marker_half_a": 2, "marker_half_b": 2, "by_origin": 3}

def _d_se(iv):
    try: lo, hi = float(iv[0]), float(iv[1]); return (hi - lo) / 3.92 if hi > lo else None
    except Exception: return None


def table(o):
    cs = o.get("cell_shares") or {}; cf = cs.get("confirmation") or {}
    dec = {c["cell"]: c for c in (cs.get("cells") or []) if isinstance(c, dict) and "cell" in c}
    allfit = (cs.get("all_cell_fit") or {}) if isinstance(cs.get("all_cell_fit"), dict) else {}
    called = set(cs.get("cells_called") or [c for c, v in dec.items() if (v.get("share") or 0) > 0])
    gls = cf.get("second_method") or {}; ban = ((cf.get("banana") or {}).get("cells") or {}); zc = cf.get("z") or {}; rel = cf.get("reliability_by_injection") or {}
    stk = (((o.get("atlas_layers") or {}).get("identifier_stack") or {}).get("cells") or {}) or ((o.get("array_identifier_stack") or {}).get("cells") or {})   # arrays: the stack at the probes
    dtc = {c["cell"]: c for c in ((o.get("deconv_tools") or {}).get("cells") or []) if isinstance(c, dict) and "cell" in c}
    org = (((o.get("deconv_tools") or {}).get("read_origin") or {}).get("cells") or {})
    lch = ((o.get("deconv_tools") or {}).get("law_channel") or {}); lsh = lch.get("shares") or {}; lse = lch.get("share_se_model") or {}
    wit_all = o.get("candidate_witnesses") or {}; wit = (wit_all.get("cells") or {})
    names = set(called) | {c for c, v in ban.items() if v.get("reading") == "detected"} | {c for c, v in stk.items() if (v.get("stacked_share_over_se") or 0) >= 2}
    rows = []
    for c in sorted(names, key=lambda x: -float((dec.get(x) or {}).get("share") or 0)):
        d = dec.get(c) or {}; ds = float(d.get("share") or 0); dse = _d_se(d.get("interval_95") or [0, 0]) or 0.0
        r = dict(cell=c, called=c in called, deconvolver=round(ds, 4), deconvolver_interval_95=d.get("interval_95"))
        if c in allfit: r["all_cell_fit"] = allfit[c]
        reads = []; hv = ((cf.get("halves") or {}).get("cells") or {}).get(c) or {}
        def add(key, x, se):
            if x is None: return
            r[key] = dict(share=round(float(x), 4), se=round(float(se), 4) if se is not None else None)
            if se is not None: reads.append((key, abs(float(x) - ds) <= 2 * math.sqrt(float(se) ** 2 + dse ** 2)))
        g = gls.get(c) or {}; add("second_method", g.get("share"), g.get("se"))
        b = ban.get(c) or {}
        if b: r["banana"] = {k: b[k] for k in ("reading", "mean", "interval_95", "upper_limit_95") if k in b}
        if b.get("interval_95"): reads.append(("banana", b["interval_95"][0] - 2 * dse <= ds <= b["interval_95"][1] + 2 * dse))
        s = stk.get(c) or {}; add("birthmarks", s.get("stacked_share"), s.get("stacked_share_se"))
        t = dtc.get(c) or {}; add("matched_filter", t.get("filter_share"), t.get("filter_se")); add("tools_fit", t.get("share"), t.get("se"))
        m = org.get(c) or {}; add("by_origin", m.get("read_share"), m.get("read_share_se"))
        if hv: add("marker_half_a", hv.get("share_a"), hv.get("se_a")); add("marker_half_b", hv.get("share_b"), hv.get("se_b"))
        if isinstance(lsh, dict) and c in lsh: add("law_channel", lsh.get(c), lse.get(c) if isinstance(lse, dict) else None)
        if c in zc: r["confirmation_z"] = zc[c]
        if c in rel: r["reliability_by_injection"] = rel[c]
        w = wit.get(c) or {}
        if w: r["witnesses"] = dict(against=w.get("against"), confirmed=w.get("confirmed"), reason=w.get("reason"), each=w.get("witnesses")); r["families"] = w.get("families")
        sp = ((wit_all.get("sphere") or {}).get("cells") or {}).get(c)
        if sp: r["sphere_with_without"] = sp
        bl = (wit_all.get("restore_balance") or {}).get(c)
        if bl: r["restore_balance"] = bl
        r["agreement"] = dict(agree=sum(1 for _, a in reads if a), made=len(reads), disagree=[k for k, a in reads if not a],
                              by_family={fn: dict(agree=sum(1 for k, a in reads if READ_FAMILY.get(k) == f and a), made=sum(1 for k, _ in reads if READ_FAMILY.get(k) == f)) for f, fn in ((1, "same markers"), (2, "different CpGs"), (3, "different physics"))})
        r["confirmed"] = (w or {}).get("confirmed")
        rows.append(r)
    return dict(status="OK", rule="readings grouped by evidence family (1 same markers, 2 different CpGs, 3 different physics); confirmation across families is candidate_witnesses' rule; each share-type reading against the Deconvolver's share: agree when |x - d| <= 2 sqrt(se_x^2 + se_d^2); the banana agrees when the "
                "Deconvolver's share lies in its 95 % interval widened by 2 SE", cells=rows,
                what="every identification tool's finding for each candidate cell, side by side (as Planck compared its separation methods)")



PLACE_FIELDS = ("chr", "start", "end", "unit", "kind", "island", "nearest_gene_refseq", "relation_refseq", "nearest_gene_known", "cpg_context")


def where_table(o, name=None, name_units=None, name_pos=None):
    """Every place a reading flags, side by side (2026-12-14; report_spec RS80): one row per gene-library place with each reading that flagged it:
      Locator (loss, gain)       the Locator's called places (already named)
      Globe (right, left)        the Globe's strongest called pixels (unit ids)
      region families            copy-timing, clock-site, island-territory, islands-meter-run and domain-run groups called (their pixel ids)
      unmethylated runs          runs carrying more stray marks than the law's stray level (chromosome and hg19 span)
      confidence map             the identification markers the named cells cannot explain (CpG numbers)
      nucleosome footprint       unique unmethylated runs whose fragment coverage dips (the run's cell named; BAM inputs)
      fragment size              5 Mb bins whose short-to-long share departs from the genome-wide share (BAM inputs)
    Places flagged by more readings come first. Readings over whole sets (never-marked islands, the Globe's totals, the fragment channel's loss runs and blocks,
    loose and firm domains per cell, territories) are listed beside the table with their totals. name / name_units / name_pos: the naming
    functions (stage_where.name_cpgs / name_units / name_positions by default; replaceable in checks)."""
    import stage_where as _SW
    name = name or _SW.name_cpgs; name_units = name_units or _SW.name_units; name_pos = name_pos or _SW.name_positions
    rows = {}; unplaced = []
    def put(base, src, detail):
        key = (base.get("chr"), base.get("unit")) if base.get("unit") is not None else (base.get("chr"), base.get("start"), base.get("end"))
        r = rows.setdefault(key, {k: base.get(k) for k in PLACE_FIELDS}); fb = r.setdefault("flagged_by", {})
        if src in fb and isinstance(fb[src], dict) and "items" in fb[src]: fb[src]["items"].append(detail)
        elif src in fb: fb[src] = dict(items=[fb[src], detail])
        else: fb[src] = detail
    W = o.get("where") or {}
    for side in ("loss", "gain"):
        for pl in ((W.get(side) or {}).get("places") or []):
            put(pl, f"Locator ({side})", dict(times_expected=pl.get("times_expected"), z=pl.get("z"), q=pl.get("q")))
    unit_src = []
    for pl in ((o.get("globe") or {}).get("places") or []): unit_src.append((pl["unit"], f"Globe ({pl.get('direction')})", dict(z=pl.get("z"), side=pl.get("side"))))
    fams = ((o.get("where_regions") or {}).get("families") or {})
    for fam, S in fams.items():
        for setname, rec in (S or {}).items():
            for g in ((rec or {}).get("places") or []):
                for u in (g.get("units") or []): unit_src.append((u, f"region family: {setname}" + ("" if fam == "default" else f" ({fam})"), dict(group=g.get("group"), times_expected=g.get("times_expected"), z=g.get("z"), q=g.get("q"))))
    if unit_src:
        try: U = name_units([u for u, _, _ in unit_src])
        except Exception as e: U = {}; unplaced.append(dict(source="pixel ids", reason=f"{type(e).__name__}: {e}"[:160]))
        for u, src, d in unit_src:
            if int(u) in U: put(U[int(u)], src, d)
            else: unplaced.append(dict(source=src, unit=int(u), reason="pixel id not in the gene library"))
    runs = ((((o.get("atlas_layers") or {}).get("bare_runs")) or {}).get("places") or [])
    if runs:
        try: Np = name_pos({k: (r_["chr"], r_["start"], r_["end"]) for k, r_ in enumerate(runs)})
        except Exception as e: Np = {}; unplaced.append(dict(source="unmethylated runs", reason=f"{type(e).__name__}: {e}"[:160]))
        for k, r_ in enumerate(runs):
            v = Np.get(k) or {}
            d = dict(span=f"{r_['chr']}:{r_['start']}-{r_['end']}", times_expected=r_.get("times_expected"), z=r_.get("z"))
            if v.get("unit") is not None: put(v, "unmethylated run", d)
            else: unplaced.append(dict(source="unmethylated run", **d, reason=v.get("reason")))
    fcp = o.get("fragment_channel") or {}   # 2026-12-14: the fragment channel's places (nucleosome footprint runs, 5 Mb size bins)
    for key, src in (("F2", "nucleosome footprint"), ("F1", "fragment size")):
        P = (((fcp.get(key) or {}).get("places") or {}).get("places") or [])
        if not P: continue
        try: Nf = name_pos({k: (x["chr"], x["start"], x["end"]) for k, x in enumerate(P)})
        except Exception as e: Nf = {}; unplaced.append(dict(source=src, reason=f"{type(e).__name__}: {e}"[:160]))
        for k, x in enumerate(P):
            v = Nf.get(k) or {}; d = {kk: x.get(kk) for kk in ("cell", "dip", "direction", "z", "q") if x.get(kk) is not None}; d["span"] = f"{x['chr']}:{x['start']}-{x['end']}"
            if v.get("unit") is not None: put(v, src if key == "F1" else f"{src} ({x.get('cell')})", d)
            else: unplaced.append(dict(source=src, **d, reason=v.get("reason")))
    fl = (((o.get("cell_shares") or {}).get("confidence_map")) or {}).get("flagged_markers") or []
    _probe = [m for m in fl if not str(m).lstrip("-").isdigit()]
    if _probe:   # 2026-12-15: on arrays the flagged markers are probe names; each is placed by its CpG through the array atlas's sequencing key
        try:
            import stage_array_identify as _SAI; _K = _SAI._key()
            fl = [m for m in fl if str(m).lstrip("-").isdigit()] + [int(_K[m]) for m in _probe if m in _K.index]
            for m in _probe:
                if m not in _K.index: unplaced.append(dict(source="confidence map", probe=str(m), reason="array probe with no sequencing CpG in the atlas key"))
        except Exception as e:
            unplaced += [dict(source="confidence map", probe=str(m), reason=f"{type(e).__name__}: {e}"[:160]) for m in _probe]; fl = [m for m in fl if str(m).lstrip("-").isdigit()]
    if fl:
        try: Nm = name(fl)
        except Exception as e: Nm = {int(m): dict(reason=f"{type(e).__name__}: {e}"[:160]) for m in fl}
        for m in fl:
            v = Nm.get(int(m)) or {}
            if v.get("unit") is None: unplaced.append(dict(source="confidence map", cpg=int(m), chr=v.get("chr"), pos=v.get("pos"), reason=v.get("reason"))); continue
            put(v, "confidence map", dict(cpg=int(m), pos=v.get("pos"), distance_bp=v.get("distance_bp")))
    zmax = lambda r: max([abs(x.get("z") or 0) for x in r["flagged_by"].values() if isinstance(x, dict)] + [0])
    out = sorted(rows.values(), key=lambda r: (-len(r["flagged_by"]), -zmax(r)))
    for r in out: r["readings"] = len(r["flagged_by"])
    sets = {}
    nm = o.get("never_marked_islands") or {}
    if nm.get("status") == "OK": sets["never-marked islands"] = {k: nm.get(k) for k in ("all", "off_array", "meter_beside")}
    g = o.get("globe") or {}
    if g.get("blocks_changed") is not None: sets["Globe totals"] = dict(blocks=g.get("blocks"), changed=g.get("blocks_changed"), map_file=g.get("map_file"), territories=(g.get("territories") or {}).get("territories_changed"))
    al = o.get("atlas_layers") or {}
    if (al.get("loose_firm_domains") or {}).get("cells"): sets["loose and firm domains (per cell)"] = {c: {k: (v.get(k) or {}).get("maintenance_error_rate") for k in ("loose", "firm")} for c, v in al["loose_firm_domains"]["cells"].items()}
    fc = o.get("fragment_channel") or {}
    for k in ("loss_runs", "blocks"):
        if isinstance(fc.get(k), dict) and fc[k].get("status") == "OK": sets[f"fragment channel: {k}"] = {kk: fc[k].get(kk) for kk in ("observed", "law_expected", "molecules")}
    return dict(status="OK", places=out, places_flagged_by_two_or_more=sum(1 for r in out if r["readings"] >= 2),
                readings=sorted({s_ for r in out for s_ in r["flagged_by"]}), unplaced=unplaced, set_readings=sets,
                what="every place a reading flags, named from the gene library, with the readings that flagged it; places flagged by several readings first")
