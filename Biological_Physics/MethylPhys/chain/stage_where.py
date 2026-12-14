"""The Locator (instrument 22): where the sample departs from IAM's Law, pixel by pixel, and the name of each place.
Wiring edit 2026-12-10 (the Locator on Atlas_IAMCell_v3; replaces the 57-type relative-rate reference, its leave-one-out null and the 50-CpG
unit tables as the source of the expectation).

Places: the pixels of IAM's Law Sphere (each UCSC hg19 CpG island one pixel; outside islands, each block of 50 consecutive CpGs one pixel), the same
pixels the Law Sphere reads on the atlas v3: the sample's per-CpG counts summed into pixels (stage_law_sphere.to_units).
Expected point: the law's expected per-call level e at each pixel in the sample's own cell shares (stage_law_sphere.expect_v3: each share cell's
atlas v3 law level, held CpGs at 1 - q with q = T eps, weighted by the sample's own calls at each CpG). No control samples enter.
Sides, from the expected point (the coin flip, the law's upper fixed point CEILING_EPS, divides them):
  loss  held pixels (expected point above the coin flip, with a held error defined): more unmethylated calls than the law's point expects
  gain  unmethylated pixels (expected point below the coin flip): more methylated calls than the law's point expects
Both are departures toward the full surface (every identity site at a coin flip): more writing, right of the reference point.
Null at each pixel: counting at the pixel's own calls, binomial with the sample's own copy overdispersion phi (stage_deconv_tools.measure_phi, the
sample's two read halves; beta-binomial with variance phi x binomial), mixed over the person-to-person width from the law module
(SD_PERSON_LN_HELD on ln of a held pixel's unmethylated share; SD_PERSON_LND_BARE on ln D of an unmethylated pixel; Gauss-Hermite, GH_NODES nodes).
Places are called by Benjamini and Hochberg at a 5 % false discovery rate, per sample and per side. Each place also carries its reading in ln (its
departure from the law's point), the operating half-width at k = 2 (the law module's OPERATING_HALFWIDTH of the counting standard error and the
person width) and whether the reading is an exceedance (beyond that operating limit).
Each called place is named from the positions reference v2 (the gene library; layout only: chromosome, hg19 coordinates, CpG island, gene
relation from both gene tables it carries, NCBI RefSeq and UCSC known genes, CpG context, array probes), whose unit ids are the pixel ids.
Detection limit per side: at the median calls and median expected share of the pixels tested, the smallest count of departing calls whose p passes
the sample's cut, as a multiple of the expected count. It falls with depth.
"""
import os, numpy as np
import stage_law_constants as LC   # IAM's Law: every law number and law function by name

REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Where")
POSITIONS = "where_units_v2.parquet"   # the gene library (layout): one row per pixel id
FDR = 0.05
TOP_IN_BUNDLE = 300
GH_NODES = 9       # Gauss-Hermite nodes for the person-to-person mixture
K_COVER = 2        # coverage factor of the operating range (k = 2, the factor inside the law module's OPERATING_HALFWIDTH)
SCREEN_Z = 0.5     # pixels below this normal-approximation z keep the normal tail (p >= 0.3, never near a Benjamini-Hochberg cut); the rest are exact
NAME_COLS = ["unit", "chr", "start", "end", "kind", "cpgs", "array_probes", "island", "nearest_gene_refseq", "relation_refseq", "tss_distance_refseq",
             "promoter_genes_refseq", "body_genes_refseq", "nearest_gene_known", "relation_known", "tss_distance_known", "promoter_genes_known",
             "body_genes_known", "cpg_context"]   # both gene relations the gene library carries: NCBI RefSeq (UCSC refGene) and UCSC known genes (knownGene)
SIDES = dict(loss=dict(width="SD_PERSON_LN_HELD", counted="unmethylated calls at held pixels",
                       meaning="held pixels with more unmethylated calls than the law's expected point: held marks lost, toward the full surface"),
             gain=dict(width="SD_PERSON_LND_BARE", counted="methylated calls at unmethylated pixels",
                       meaning="unmethylated pixels with more methylated calls than the law's expected point: stray marks written, toward the full surface"))


def _phi_of(phi):
    """The sample's copy overdispersion: a number, or measure_phi's record; 1 (counting alone) when not measured."""
    if isinstance(phi, dict): v = phi.get("phi"); return (float(v), dict(phi=round(float(v), 4), measured=True, note=phi.get("note"))) if v else (1.0, dict(phi=1.0, measured=False, note=phi.get("note") or "not measured; counting alone"))
    if phi is None or not np.isfinite(phi): return 1.0, dict(phi=1.0, measured=False, note="not measured; counting alone")
    return max(float(phi), 1.0), dict(phi=round(max(float(phi), 1.0), 4), measured=True, note="given")


def _bb_sf(x, n, s, phi):
    """P(X >= x), X beta-binomial on n calls at share s with variance phi x n s (1 - s) (binomial where phi <= 1 or n < 2)."""
    from scipy.stats import betabinom, binom
    x, n, s = (np.asarray(v, float) for v in (x, n, s)); s = np.clip(s, 1e-12, 1 - 1e-12)
    out = binom.sf(x - 1, n, s)
    if phi <= 1.0: return out
    bb = n >= 2
    if bb.any():
        rho = np.clip((phi - 1.0) / (n[bb] - 1.0), 1e-12, 1 - 1e-9); c = 1.0 / rho - 1.0
        ib = np.nonzero(bb)[0]; small = n[ib] <= BB_DIRECT_MAX
        if small.any(): j = ib[small]; out[j] = betabinom.sf(x[j] - 1, n[j], s[j] * c[small], (1 - s[j]) * c[small])
        for k_, j in enumerate(ib[~small]):
            cj = c[~small][k_]; out[j] = _bb_upper(x[j], n[j], s[j] * cj, (1 - s[j]) * cj)
    return out


BB_DIRECT_MAX = 2000   # above this many calls the tail is summed directly in log space (_bb_upper); below it scipy's betabinom.sf


def _bb_upper(x, n, a, b):
    """P(X >= x) for X beta-binomial(n, a, b), exact to machine precision: the probabilities are summed in log space over the smaller tail, in
    blocks, until a block adds less than 1e-17 of the running sum. Same value as scipy's betabinom.sf; scipy sums its tail one term at a time."""
    from scipy.special import betaln, gammaln
    x, n = int(max(0, np.ceil(x))), int(n)
    if x <= 0: return 1.0
    if x > n: return 0.0
    lc = gammaln(n + 1) - betaln(a, b)
    lp = lambda k: lc - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + a, n - k + b)
    mean = n * a / (a + b); upper = x > mean   # sum the tail that does not contain the mean, then take the complement if needed
    lo, step, tot = (x if upper else x - 1), 4096, 0.0
    while True:
        ks = np.arange(lo, min(n, lo + step - 1) + 1) if upper else np.arange(max(0, lo - step + 1), lo + 1)[::-1]
        if not len(ks): break
        l = lp(ks.astype(float)); tot += float(np.exp(l).sum()); last = float(np.exp(l[-1]))   # terms fall away from the mean, so the block's last is its smallest
        if last < 1e-17 * max(tot, 1e-300) or (upper and ks[-1] >= n) or (not upper and ks[-1] <= 0): break
        lo = (ks[-1] + 1) if upper else (ks[-1] - 1)
    tot = min(max(tot, 0.0), 1.0)
    return tot if upper else 1.0 - tot


def _shift(s, width, t, side):
    """The expected share moved by t person-to-person widths: loss, in ln of the unmethylated share; gain, in ln D (the log odds)."""
    from scipy.special import expit, logit
    return np.clip(s * np.exp(width * t), 0, 1) if side == "loss" else expit(logit(s) + width * t)


def null_p(x, n, s, phi, width, side):
    """Upper-tail p of x departing calls out of n at expected share s: counting (beta-binomial, the sample's phi) mixed over the person-to-person
    width (normal in ln for the loss side, in ln D for the gain side). Exact where the normal screen gives z >= SCREEN_Z."""
    from numpy.polynomial.hermite_e import hermegauss
    from scipy.stats import norm
    x, n, s = (np.asarray(v, float) for v in (x, n, s)); t, wt = hermegauss(GH_NODES); wt = wt / wt.sum()
    ds = s * width if side == "loss" else s * (1 - s) * width                       # first-order move of the share per width (screen only)
    z = (x - n * s) / np.sqrt(np.maximum(phi * n * s * (1 - s) + (n * ds) ** 2, 1e-12)); p = norm.sf(z); ex = z >= SCREEN_Z
    if ex.any():
        pe = np.zeros(int(ex.sum()))
        for tj, wj in zip(t, wt): pe += wj * _bb_sf(x[ex], n[ex], _shift(s[ex], width, tj, side), phi)
        p[ex] = pe
    return np.clip(p, 1e-300, 1)


def bh(p, q=FDR):
    """Benjamini and Hochberg (1995): which p-values pass at false discovery rate q, the q-value of each, and the p cut used."""
    n = len(p); o = np.argsort(p); k = np.nonzero(p[o] <= q * np.arange(1, n + 1) / n)[0]
    keep = np.zeros(n, bool); cut = q * ((k[-1] + 1) if len(k) else 1) / max(n, 1)
    if len(k): keep[o[:k[-1] + 1]] = True
    qv = np.empty(n); qv[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return keep, np.minimum(qv, 1), cut


def reading_ln(x, n, s, phi, side):
    """A place's reading in ln (its departure from the law's point toward the full surface) and the reading's counting standard error at the law's
    point: loss, ln(observed unmethylated share / expected); gain, ln D expected - ln D observed (D the unmethylated-to-methylated odds)."""
    from scipy.special import logit
    x, n, s = (np.asarray(v, float) for v in (x, n, s)); f = np.clip(x / np.maximum(n, 1), 0.5 / np.maximum(n, 1), 1 - 0.5 / np.maximum(n, 1))
    if side == "loss": return np.log(f / s), np.sqrt(phi * (1 - s) / (n * s))
    return logit(f) - logit(s), np.sqrt(phi / (n * s * (1 - s)))


def pixel_sides(C, X):
    """Per pixel: calls n, methylated calls k, the law's expected level e, and the two sides' masks (tested pixels: a finite expected point, at least
    the Law Sphere's MIN_CALLS calls, not a depth pile-up; held: e above the coin flip with a held error defined; unmethylated: e below it)."""
    import stage_law_sphere as LS
    e = np.asarray(X["e"], float); nU = len(e)
    ma, ca, mb, cb = (np.asarray(C[k], float)[:nU] for k in ("meth_a", "calls_a", "meth_b", "calls_b")); n = ca + cb; k = ma + mb
    base = np.isfinite(e) & (e > 0) & (e < 1) & (n >= LS.MIN_CALLS) & ~LS.pileup_mask(n)
    above = np.greater(e, LC.CEILING_EPS); below = np.less(e, LC.CEILING_EPS)   # the side of the coin flip each expected point sits on
    held = base & above & np.isfinite(np.asarray(X["eps"], float)); bare = base & below
    return dict(n=n, k=k, e=e, loss=dict(mask=held, x=n - k, s=1 - e, width=LC.SD_PERSON_LN_HELD), gain=dict(mask=bare, x=k, s=e, width=LC.SD_PERSON_LND_BARE))


def detection_limit(n, s, phi, width, side, cut):
    """At the median calls and median expected share of the tested pixels: the smallest departing count whose p passes the cut, and that count over
    the expected count."""
    if not len(n): return dict(median_calls=None, median_expected=None, count_needed=None, times_expected=None)
    nm, sm = float(np.median(n)), float(np.median(s)); em = nm * sm
    pf = lambda x_: float(null_p(np.array([float(x_)]), np.array([nm]), np.array([sm]), phi, width, side)[0])
    lo, hi = int(np.floor(em)), int(nm)   # the tail p falls with the count, so the smallest passing count is found by bisection (same answer as a full scan)
    passes = lambda x_: bool(pf(x_) <= cut)   # NaN (a non-integer call count) never passes, as in a full scan
    if not passes(hi): return dict(median_calls=round(nm, 1), median_expected=round(em, 3), count_needed=None, times_expected=None)
    if passes(lo): hi = lo
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if passes(mid): hi = mid
        else: lo = mid
    return dict(median_calls=round(nm, 1), median_expected=round(em, 3), count_needed=int(hi), times_expected=round(float(hi / max(em, 1e-12)), 2))


def read(C, X, phi=None):
    """C: the sample's counts on the Law Sphere's pixels (stage_law_sphere.to_units); X: the law's expected point per pixel (stage_law_sphere.expect_v3);
    phi: the sample's copy overdispersion (measure_phi's record or a number). Returns, per side, the pixels tested, the places called (pixel, calls,
    observed, expected, reading, operating half-width, exceedance, z, p, q), the p cut and the detection limit."""
    if X is None: return dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    if X.get("status") != "OK": return dict(status="NOT_RUN", reason=X.get("reason") or "the law's expected point was not built")
    ph, phrec = _phi_of(phi); P = pixel_sides(C, X)
    out = dict(status="OK", fdr=FDR, overdispersion=phrec, shares_used=X.get("shares_used"), unmatched_cells=X.get("unmatched"), pixels=int(len(P["e"])))
    for nm in ("loss", "gain"):
        S = P[nm]; idx = np.where(S["mask"])[0]; x, n, s = S["x"][idx], P["n"][idx], S["s"][idx]
        p = null_p(x, n, s, ph, S["width"], nm); keep, qv, cut = bh(p) if len(p) else (np.zeros(0, bool), np.zeros(0), 0.0)
        rd, se = reading_ln(x, n, s, ph, nm); hw = LC.OPERATING_HALFWIDTH(se, S["width"]); z = K_COVER * rd / hw
        sel = np.where(keep)[0]; sel = sel[np.argsort(-z[sel])]; E = n * s
        out[nm] = dict(tested=int(len(idx)), called=int(len(sel)), called_beyond_operating_limit=int((rd[sel] > hw[sel]).sum()), p_cut=float(cut),
                       counted=SIDES[nm]["counted"], meaning=SIDES[nm]["meaning"], person_width=dict(name=SIDES[nm]["width"], value=S["width"]),
                       observed_over_expected=round(float(x.sum() / max(E.sum(), 1e-12)), 4) if len(idx) else None,
                       detection_limit=detection_limit(n, s, ph, S["width"], nm, cut),
                       places=[dict(unit=int(idx[j]), calls=int(n[j]), observed=int(x[j]), expected=round(float(E[j]), 3), times_expected=round(float(x[j] / max(E[j], 1e-12)), 2),
                                    reading_ln=round(float(rd[j]), 4), operating_halfwidth_ln=round(float(hw[j]), 4), exceedance=bool(rd[j] > hw[j]),
                                    z=round(float(z[j]), 2), q=float(qv[j]), p=float(p[j])) for j in sel])
    return out


def name(out):
    """Adds each called place's name from the positions reference v2 (the gene library; reads only the rows of the called pixels)."""
    units = sorted({pl["unit"] for nm in ("loss", "gain") for pl in (out.get(nm) or {}).get("places", [])})
    if not units: return out
    path = os.path.join(REF_DIR, POSITIONS)
    if not os.path.exists(path): out["names"] = f"not available: {POSITIONS} is not in Runtime Matrices/Where"; return out
    import pyarrow.parquet as pq
    T = pq.read_table(path, columns=NAME_COLS, filters=[("unit", "in", units)]).to_pandas().set_index("unit")
    for nm in ("loss", "gain"):
        S = out.get(nm) or {}; blind = 0
        for pl in S.get("places", []):
            if pl["unit"] in T.index:
                row = T.loc[pl["unit"]]; pl.update({k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()})
                pl["array_visible"] = bool(row["array_probes"] > 0); blind += int(row["array_probes"] == 0)
        if S.get("places") is not None: S["array_blind_called"] = blind
    return out


def _lib(chs):
    import pyarrow.parquet as pq, pandas as pd
    path = os.path.join(REF_DIR, POSITIONS)
    if not os.path.exists(path): return None
    return pq.read_table(path, columns=NAME_COLS, filters=[("chr", "in", sorted(chs))]).to_pandas() if chs else pd.DataFrame(columns=NAME_COLS)


def name_positions(items, near_bp=10000):
    """{key: (chr, start, end)} -> {key: the gene-library place overlapping the span (or the nearest on the chromosome within near_bp), with its
    nearest genes (NCBI RefSeq and UCSC), promoter or body relation, island and CpG context, and distance_bp}; unplaced keys carry a reason."""
    out = {k: {} for k in items}
    T = _lib({v[0] for v in items.values() if v and v[0]})
    if T is None:
        for v in out.values(): v["reason"] = f"no gene library ({POSITIONS})"
        return out
    for k, (ch, a, b) in items.items():
        U = T[T["chr"] == ch]
        if not len(U): out[k]["reason"] = "no gene-library place on this chromosome"; continue
        d = np.where((U["start"] <= b) & (U["end"] >= a), 0, np.minimum(abs(U["start"] - b), abs(U["end"] - a)))
        j = int(np.argmin(d))
        if d[j] > near_bp: out[k]["reason"] = f"no gene-library place within {near_bp} bp"; continue
        out[k].update({kk: (vv.item() if hasattr(vv, "item") else vv) for kk, vv in U.iloc[j].items()}); out[k]["distance_bp"] = int(d[j])
    return out


def name_units(units):
    """{unit: the gene-library row of that pixel id} (Globe and region-family places carry pixel ids)."""
    import pyarrow.parquet as pq
    path = os.path.join(REF_DIR, POSITIONS); u = sorted({int(x) for x in units})
    if not (u and os.path.exists(path)): return {}
    T = pq.read_table(path, columns=NAME_COLS, filters=[("unit", "in", u)]).to_pandas()
    return {int(r["unit"]): {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for _, r in T.iterrows()}


def name_cpgs(cpgs, r=None, near_bp=10000):
    """Names CpGs by their number (wgbstools numbering): chromosome and hg19 position from the atlas's own per-chromosome CpG tables
    (tier1/x250, columns cpg and pos), else from the positions file (IAM_Q2_POSITIONS); then name_positions. Unplaced CpGs carry a reason."""
    import stage_iamcell_atlas as V3, pyarrow.parquet as pq
    cp = sorted({int(x) for x in cpgs}); loc = {}
    rt = V3.root(r)
    if rt:
        for rel, v in V3.manifest(rt).items():
            if not (rel.startswith("tier1/x250/") and v.get("cpg_first") and v.get("cpg_last")): continue
            want = [c for c in cp if int(v["cpg_first"]) <= c <= int(v["cpg_last"])]
            if not want: continue
            ch = rel.rsplit("/", 1)[-1][len("x250_"):-len(".parquet")]
            T = pq.read_table(V3.checked(rt, rel), columns=["cpg", "pos"], filters=[("cpg", "in", want)]).to_pandas()
            for c, p_ in zip(T["cpg"], T["pos"]): loc[int(c)] = (ch, int(p_))
    pf = os.environ.get("IAM_Q2_POSITIONS")
    if len(loc) < len(cp) and pf and os.path.exists(pf):
        P = np.load(pf)["pos"]
        for c in cp:
            if c not in loc and 0 < c <= len(P): loc[c] = (None, int(P[c - 1]))
    out = {c: dict(chr=loc[c][0], pos=loc[c][1]) if c in loc else dict(reason="not placed: no atlas CpG table or positions file covers it") for c in cp}
    N = name_positions({c: (v["chr"], v["pos"], v["pos"]) for c, v in out.items() if v.get("chr") and v.get("pos") is not None}, near_bp)
    for c, v in N.items(): out[c].update(v)
    return out


def run(C, X, phi=None, places_csv=None):
    """The Locator in the one button: read, name, write the full place list beside the report (places_csv), keep the top places in the bundle."""
    out = read(C, X, phi)
    if out.get("status") != "OK": return out
    out = name(out)
    if places_csv:
        import pandas as pd
        rows = [dict(side=nm, **pl) for nm in ("loss", "gain") for pl in out[nm]["places"]]
        pd.DataFrame(rows).to_csv(places_csv, index=False); out["places_file"] = os.path.basename(places_csv)
    for nm in ("loss", "gain"):
        if len(out[nm]["places"]) > TOP_IN_BUNDLE: out[nm]["places"] = out[nm]["places"][:TOP_IN_BUNDLE]; out[nm]["places_in_bundle"] = TOP_IN_BUNDLE
    out["reference"] = dict(expected="the law's expected point per pixel on Atlas_IAMCell v3 in the sample's own cell shares (stage_law_sphere.expect_v3)",
                            null="counting at each pixel's own calls with the sample's own overdispersion, mixed over the law module's person-to-person width",
                            positions=POSITIONS, atlas="Atlas_IAMCell v3 (10.5281/zenodo.25001829)")
    return out

# ---- edit 277 (finding F304): a genetic variant at a CpG reads, through bisulfite, as a lost mark on every molecule that carries it ----
VARIANT_TOP = 0.6     # the one or two CpGs that carry at least this share of a place's changed calls (operational, from F304: 0.92 at one CpG)
VARIANT_T_MIN = 0.35  # and read changed on at least this share of the molecules covering them (one copy about 0.5, both copies about 1)

def variant_check(pat_path, out, isl_first, isl_last, block, min_calls=4, min_meth=0.75):
    """Edit 277: for each place the Locator named, the calls of the sample's own molecules CpG by CpG (one pass over the molecule file, only the
    named places' CpGs). Loss side: T calls on held molecules (at least min_calls calls, at least min_meth of them C); gain side: C calls on unmarked
    molecules (at most 1 - min_meth C). A place where the top one or two CpGs carry at least VARIANT_TOP of the changed calls, each read changed on
    at least VARIANT_T_MIN of the molecules covering it, is marked 'probable genetic variant at a CpG' (the CpGs printed) and counted apart from the
    changes: a variant changes one CpG on every molecule that carries it, a change of methylation spreads over the place."""
    import gzip, bisect, collections
    nI = len(isl_first); R = []
    for side in ("loss", "gain"):
        for p in (out.get(side) or {}).get("places") or []:
            u = int(p["unit"]); a, b = (int(isl_first[u]), int(isl_last[u])) if u < nI else ((u - nI) * block + 1, (u - nI + 1) * block)
            R.append((a, b, side, p))
    if not R: return out
    R.sort(key=lambda r: r[0]); starts = [r[0] for r in R]; ch = collections.defaultdict(collections.Counter); cov = collections.defaultdict(collections.Counter)
    with gzip.open(pat_path, "rt") as f:
        for line in f:
            q = line.split("\t")
            if len(q) < 4: continue
            s, pat, w = int(q[1]), q[2], int(q[3]); e = s + len(pat) - 1
            j = bisect.bisect_right(starts, e) - 1
            while j >= 0 and R[j][1] >= s - 2000:
                a, b, side, p = R[j]
                if a <= e and b >= s:
                    n = sum(1 for x in pat if x != "."); nc = pat.count("C")
                    keep = (n >= min_calls) and ((nc >= min_meth * n) if side == "loss" else (nc <= (1 - min_meth) * n))
                    if keep:
                        bad = "T" if side == "loss" else "C"
                        for k, x in enumerate(pat):
                            i = s + k
                            if a <= i <= b and x in "CT": cov[(side, p["unit"])][i] += w; ch[(side, p["unit"])][i] += w if x == bad else 0
                j -= 1
    for side in ("loss", "gain"):
        o = out.get(side) or {}; nv = 0
        for p in o.get("places") or []:
            c, v = ch[(side, p["unit"])], cov[(side, p["unit"])]; tot = sum(c.values())
            top = sorted(c, key=lambda i: -c[i])[:2]; top = [i for i in top if v[i] and c[i] / v[i] >= VARIANT_T_MIN]
            p["changed_calls"] = tot; p["top_cpgs"] = [dict(cpg=i, changed=c[i], covered=v[i]) for i in sorted(c, key=lambda i: -c[i])[:2]]
            if tot and top and sum(c[i] for i in top) >= VARIANT_TOP * tot:
                p["probable_variant"] = ("probable genetic variant at a CpG: " + ", ".join(f"CpG {i} changed on {c[i]} of {v[i]} molecules" for i in top) +
                                         "; a variant changes one CpG on every molecule that carries it, so this place is not counted as a change of methylation"); nv += 1
        if o: o["probable_variants"] = nv; o["called_changes"] = int(o.get("called") or 0) - nv
    out["variant_check"] = dict(rule=f"top one or two CpGs carry at least {VARIANT_TOP:.0%} of the place's changed calls, each changed on at least {VARIANT_T_MIN:.0%} of the molecules covering it", source="the sample's own molecules, named places only")
    return out
