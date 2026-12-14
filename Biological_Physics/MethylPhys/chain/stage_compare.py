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


def _d_se(iv):
    try: lo, hi = float(iv[0]), float(iv[1]); return (hi - lo) / 3.92 if hi > lo else None
    except Exception: return None


def table(o):
    cs = o.get("cell_shares") or {}; cf = cs.get("confirmation") or {}
    dec = {c["cell"]: c for c in (cs.get("cells") or []) if isinstance(c, dict) and "cell" in c}
    allfit = (cs.get("all_cell_fit") or {}) if isinstance(cs.get("all_cell_fit"), dict) else {}
    called = set(cs.get("cells_called") or [c for c, v in dec.items() if (v.get("share") or 0) > 0])
    gls = cf.get("second_method") or {}; ban = ((cf.get("banana") or {}).get("cells") or {}); zc = cf.get("z") or {}; rel = cf.get("reliability_by_injection") or {}
    stk = (((o.get("atlas_layers") or {}).get("identifier_stack") or {}).get("cells") or {})
    dtc = {c["cell"]: c for c in ((o.get("deconv_tools") or {}).get("cells") or []) if isinstance(c, dict) and "cell" in c}
    org = (((o.get("deconv_tools") or {}).get("read_origin") or {}).get("cells") or {})
    lch = ((o.get("deconv_tools") or {}).get("law_channel") or {}); lsh = lch.get("shares") or {}; lse = lch.get("share_se_model") or {}
    wit = ((o.get("candidate_witnesses") or {}).get("cells") or {})
    names = set(called) | {c for c, v in ban.items() if v.get("reading") == "detected"} | {c for c, v in stk.items() if (v.get("stacked_share_over_se") or 0) >= 2}
    rows = []
    for c in sorted(names, key=lambda x: -float((dec.get(x) or {}).get("share") or 0)):
        d = dec.get(c) or {}; ds = float(d.get("share") or 0); dse = _d_se(d.get("interval_95") or [0, 0]) or 0.0
        r = dict(cell=c, called=c in called, deconvolver=round(ds, 4), deconvolver_interval_95=d.get("interval_95"))
        if c in allfit: r["all_cell_fit"] = allfit[c]
        reads = []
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
        if isinstance(lsh, dict) and c in lsh: add("law_channel", lsh.get(c), lse.get(c) if isinstance(lse, dict) else None)
        if c in zc: r["confirmation_z"] = zc[c]
        if c in rel: r["reliability_by_injection"] = rel[c]
        w = wit.get(c) or {}
        if w: r["witnesses"] = dict(against=w.get("against"), confirmed=w.get("confirmed"), each=w.get("witnesses"))
        r["agreement"] = dict(agree=sum(1 for _, a in reads if a), made=len(reads), disagree=[k for k, a in reads if not a])
        rows.append(r)
    return dict(status="OK", rule="each share-type reading against the Deconvolver's share: agree when |x - d| <= 2 sqrt(se_x^2 + se_d^2); the banana agrees when the "
                "Deconvolver's share lies in its 95 % interval widened by 2 SE", cells=rows,
                what="every identification tool's finding for each candidate cell, side by side (as Planck compared its separation methods)")


def where_table(o, name=None):
    """Every place a reading flags, side by side (2026-12-14; report_spec RS80): one row per gene-library place, with each reading that flagged
    it. Readings at single places: the Locator's loss and gain places (already named), the identification confidence map's flagged markers
    (named here through stage_where.name_cpgs). Readings over sets (never-marked islands, region families, the Globe's block counts) are listed
    beside the table with their totals; their place-by-place maps join the table when the bundle carries them. name: the naming function
    (stage_where.name_cpgs by default)."""
    rows = {}
    def put(key, base, src, detail):
        r = rows.setdefault(key, dict(base)); r.setdefault("flagged_by", {})[src] = detail
    W = o.get("where") or {}
    for side in ("loss", "gain"):
        for pl in ((W.get(side) or {}).get("places") or []):
            key = (pl.get("chr"), pl.get("unit"))
            base = {k: pl.get(k) for k in ("chr", "start", "end", "unit", "kind", "island", "nearest_gene_refseq", "relation_refseq", "nearest_gene_known", "cpg_context")}
            put(key, base, f"Locator ({side})", dict(times_expected=pl.get("times_expected"), z=pl.get("z"), q=pl.get("q")))
    cm = (((o.get("cell_shares") or {}).get("confidence_map")) or {}); fl = cm.get("flagged_markers") or []
    named = {}
    if fl:
        try:
            if name is None: import stage_where as _SW; name = _SW.name_cpgs
            named = name(fl)
        except Exception as e: named = {int(m): dict(reason=f"{type(e).__name__}: {e}"[:160]) for m in fl}
    unplaced = []
    for m in fl:
        v = named.get(int(m)) or {}
        if v.get("unit") is None: unplaced.append(dict(cpg=int(m), chr=v.get("chr"), pos=v.get("pos"), reason=v.get("reason"))); continue
        base = {k: v.get(k) for k in ("chr", "start", "end", "unit", "kind", "island", "nearest_gene_refseq", "relation_refseq", "nearest_gene_known", "cpg_context")}
        r = rows.setdefault((v.get("chr"), v.get("unit")), dict(base)); r.setdefault("flagged_by", {}).setdefault("confidence map", dict(markers=[]))["markers"].append(dict(cpg=int(m), pos=v.get("pos"), distance_bp=v.get("distance_bp")))
    out = sorted(rows.values(), key=lambda r: (-len(r["flagged_by"]), -max([abs(d.get("z") or 0) for d in r["flagged_by"].values()] + [0])))
    for r in out: r["readings"] = len(r["flagged_by"])
    sets = {}
    nm = o.get("never_marked_islands") or {}
    if nm.get("status") == "OK": sets["never-marked islands"] = {k: nm.get(k) for k in ("all", "off_array", "meter_beside")}
    g = o.get("globe") or {}
    if g.get("blocks_changed") is not None: sets["Globe departures"] = dict(blocks=g.get("blocks"), changed=g.get("blocks_changed"), map_file=g.get("map_file"))
    wr = o.get("where_regions") or {}
    if wr.get("status") == "OK": sets["region families"] = "see where_regions (copy timing, clock sites, islands meter runs)"
    return dict(status="OK", places=out, places_flagged_by_two_or_more=sum(1 for r in out if r["readings"] >= 2), unplaced=unplaced, set_readings=sets,
                what="every place a reading flags, named from the gene library, with the readings that flagged it; places flagged by several readings first")
