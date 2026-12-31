"""stage_se_fill.py: the uncertainty of every measured reading the chain writes without one (work item SE-FOR-ALL).

Run once on the finished record, before it is written. It changes no value: it adds <key>_se beside a reading, from the counts the record
already holds, by the rule the Law Sphere's hold readings use (F620, K24): a rate's binomial error on its own chances, widened by the run's
copy overdispersion (the read halves' agreement squared, never below 1), carried to derived readings to first order. A fitted line's error is
the fit's own covariance with each bin weighted by its counts, widened the same way. Each section gets se_basis saying how."""
import math
import numpy as np


def _num(x):
    try:
        v = float(x); return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _r(x):
    return float(f"{x:.3g}") if x is not None and math.isfinite(x) else None


def _binom(p, n, od):
    p, n = _num(p), _num(n)
    if p is None or n is None or n <= 0 or not (0 <= p <= 1): return None
    return math.sqrt(max(p * (1 - p), 0.0) / n * od)


def _fit_cov(x, w):
    """Covariance of (a, b) for y = a + b ln x, each point's variance 1/w (the counting variance of a bin's log-odds)."""
    X = np.vstack([np.ones_like(x), np.log(x)]).T
    return np.linalg.inv(X.T @ (X * np.asarray(w, float)[:, None]))


def _od(o):
    h = _num(((o.get("law_sphere") or {}).get("whole") or {}).get("halves"))
    return (max(1.0, h * h), f"copy overdispersion {max(1.0, h * h):.2f} (the read halves' agreement squared)") if h else (1.0, "no read-halves overdispersion on this run (counting only)")


def _bare(o, od, basis):
    b = o.get("bare_side")
    if not isinstance(b, dict): return
    hb, bb = b.get("held_bins") or [], b.get("bare_bins") or []
    if len(hb) < 3 or len(bb) < 3: return
    hx = np.array([r["x"] for r in hb], float); hw = np.array([r["errors"] for r in hb], float)
    bx = np.array([r["x"] for r in bb], float); bw = np.array([r["strays"] for r in bb], float)
    Ch = _fit_cov(hx, hw) * od; se_nh = math.sqrt(Ch[1, 1])
    k = (bx >= hx.min()) & (bx <= hx.max())
    se_nbk = math.sqrt((_fit_cov(bx[k], bw[k]) * od)[1, 1]) if k.sum() >= 3 else None
    Cb = _fit_cov(bx, bw) * od
    n_h, n_b, kap = _num(b.get("n_h")), _num(b.get("n_b")), _num(b.get("kappa"))
    b["n_h_se"] = _r(se_nh); b["n_b_se"] = _r(se_nbk)
    if kap is not None and n_h and n_b and se_nbk is not None: b["kappa_se"] = _r(abs(kap) * math.sqrt((se_nbk / n_b) ** 2 + (se_nh / n_h) ** 2))
    b["lnD_less_nb_se"] = _r(math.sqrt(Cb[0, 0]))
    se_lnD = _num(b.get("lnD_counting_se"))
    if se_lnD is not None:
        b["lnD_se"] = _r(se_lnD * math.sqrt(od)); D = _num(b.get("D"))
        if D is not None: b["D_se"] = _r(D * se_lnD * math.sqrt(od))
    try:   # the drive slope: ATP equivalents per restore on ln x, each bin's variance (d ATP equivalents / d E)^2 / errors, the fit's sandwich covariance
        import stage_bare_side as SB
        hr = np.array([r["err_rate"] for r in hb], float); E = np.log((1 - hr) / hr)
        dE = 1e-4; dc = np.array([(SB._coins(1 / (1 + math.exp(e + dE))) - SB._coins(1 / (1 + math.exp(e - dE)))) / (2 * dE) for e in E])
        X = np.vstack([np.ones_like(hx), np.log(hx)]).T; W = hw / hw.sum(); A = np.linalg.inv(X.T @ (X * W[:, None]))
        S = np.diag(W * W * dc * dc / hw * od); V = A @ X.T @ S @ X @ A
        if _num(b.get("drive_slope")) is not None: b["drive_slope_se"] = _r(math.sqrt(V[1, 1]))
    except Exception as e:
        b["drive_slope_se_note"] = f"not computed: {type(e).__name__}: {e}"[:160]
    t_se, k_se = _num(b.get("t_se")), _num(b.get("kappa_se"))
    if t_se is not None and k_se is not None and _num(b.get("eraser_share")) is not None: b["eraser_share_se"] = _r(math.sqrt(t_se ** 2 + k_se ** 2))
    L = _num(b.get("L")); tiles = _num(((o.get("maintenance") or {}).get("count") or {}).get("tiles"))
    if L is not None and tiles: b["L_se"] = _r(math.sqrt(L * (1 - L) / tiles))
    h = b.get("held_amount_on_law")
    if isinstance(h, dict) and _num(h.get("ratio")) is not None and n_h: h["ratio_se"] = _r(abs(h["ratio"]) * se_nh / n_h)
    b["se_basis"] = "fits: each bin's log-odds with counting variance 1/count, the fit's covariance; rates: binomial on chances; " + basis


def _count(c, od, basis):
    if not isinstance(c, dict): return
    he, ho = _num(c.get("held_err")), _num(c.get("held_opp"))
    ec, el = _num(c.get("held_e_call")), _num(c.get("held_err_length"))
    s = _binom(el, ho, od)
    if ec is not None and s is not None and 0 < ec < 1 / 3:   # e solved from e (1 - e)^2 = the measured rate: carry the solve's slope
        c["held_e_call_se"] = _r(s / ((1 - ec) * (1 - 3 * ec)))
    for k, n in (("held_err", ho), ("held_err_length", ho), ("gain_err", c.get("gain_opp"))):
        s = _binom(c.get(k), n, od)
        if s is not None: c[k + "_se"] = _r(s)
    tl = c.get("tile_line_n") or {}
    for k, n in (("held_err_firm_tiles", tl.get("firm_opp")), ("held_err_loose_tiles", tl.get("loose_opp"))):
        s = _binom(c.get(k), n, od)
        if s is not None: c[k + "_se"] = _r(s)
    s = _binom(c.get("loose_share"), c.get("tiles"), 1.0)
    if s is not None: c["loose_share_se"] = _r(s)
    cp, pairs = _num(c.get("coupling")), _num(c.get("coupling_pairs"))
    if cp is not None and pairs: c["coupling_se"] = _r(cp / math.sqrt(pairs) * math.sqrt(od))
    ps = _num(c.get("coupling_pair_share"))
    if ps and pairs: c["coupling_pair_share_se"] = _r(_binom(ps, pairs / ps, od))
    if he and ho and _num(c.get("coupling_err_share")) is not None: c["coupling_err_share_se"] = _r(_binom(c["coupling_err_share"], he * ho, od))
    lr = c.get("loss_runs") or {}; ob, ex = lr.get("obs") or {}, lr.get("exp") or {}
    for k, key in (("loss_run_excess_2", "2"), ("loss_run_excess_3", "3")):
        v, n = _num(c.get(k)), _num(ob.get(key))
        if v is not None and n: c[k + "_se"] = _r(v / math.sqrt(n) * math.sqrt(od))
    if _num(c.get("loss_run_ratio")) is not None and ob:
        n = sum(_num(v) or 0 for kk, v in ob.items() if kk != "1")
        if n: c["loss_run_ratio_se"] = _r(c["loss_run_ratio"] / math.sqrt(n) * math.sqrt(od))
    d, m = _num(c.get("loss_dispersion")), _num(c.get("loss_dispersion_molecules"))
    if d is not None and m and m > 1: c["loss_dispersion_se"] = _r(d * math.sqrt(2.0 / (m - 1)))
    bd = c.get("held_by_distance") or {}
    near = [(float(v[0]), float(v[1])) for k, v in bd.items() if str(k) in ("1", "2") and v and v[1]]
    far = [(float(v[0]), float(v[1])) for k, v in bd.items() if str(k) in ("4", "5", "6") and v and v[1]]
    if near and far and _num(c.get("end_damage")) is not None:
        var = sum((e / n) * (1 - e / n) / n for e, n in near) / len(near) ** 2 + sum((e / n) * (1 - e / n) / n for e, n in far) / len(far) ** 2
        c["end_damage_se"] = _r(math.sqrt(var * od))
    c["se_basis"] = ("rates: binomial on their own chances (held opportunities; firm and loose tile opportunities; gain opportunities); loose share: "
                     "binomial on tiles; coupling and run excesses: Poisson on their observed counts; loss dispersion: the index of dispersion's "
                     "sampling error sqrt(2/(m - 1)) on m molecules; " + basis)


def fill(o):
    """Adds the uncertainties in place and returns o."""
    od, basis = _od(o)
    try: _bare(o, od, basis)
    except Exception as e: (o.get("bare_side") or {}).update(se_note=f"uncertainties not computed: {type(e).__name__}: {e}"[:200]) if isinstance(o.get("bare_side"), dict) else None
    m = o.get("maintenance")
    if isinstance(m, dict):
        _count(m.get("count"), od, basis)
        s = _binom(m.get("held_err"), (m.get("count") or {}).get("held_opp"), od)
        if s is not None: m["held_err_se"] = _r(s)
        n_e, n_c = _num(m.get("held_errors_counted")), _num(m.get("held_chances_counted"))
        s = _binom(m.get("measured_held_error"), n_c, od)
        if s is not None: m["measured_held_error_se"] = _r(s)
        if n_e: m["held_errors_counted_se"] = _r(math.sqrt(n_e * od))
        A1 = _num(m.get("single_layout_reading"))
        if A1 is not None and n_e: m["single_layout_reading_se"] = _r(A1 * math.sqrt(od / n_e))
        elif A1 is not None and _num(m.get("maintenance_error_rate")) and _num(m.get("maintenance_error_rate_se")) is not None:   # same counts, same relative error
            m["single_layout_reading_se"] = _r(A1 * m["maintenance_error_rate_se"] / m["maintenance_error_rate"])
        m["se_basis"] = "binomial on the counted held chances, Poisson on the counted held errors; " + basis
    mm = o.get("maintenance_in_mixture")
    if isinstance(mm, dict):
        s = _binom(mm.get("held_error"), mm.get("held_chances"), od)
        if s is not None: mm["held_error_se"] = _r(s)
    w = ((o.get("law_sphere") or {}).get("whole") or {})
    hv, hvs, raw = _num(w.get("hold_vs_law")), _num(w.get("hold_vs_law_se")), _num(w.get("hold_vs_law_raw"))
    if hv and hvs is not None and raw is not None: w["hold_vs_law_raw_se"] = _r(raw * hvs / hv)
    si = o.get("sphere_inputs")
    tiles = _num(((m or {}).get("count") or {}).get("tiles")) if isinstance(m, dict) else None
    if isinstance(si, dict) and _num(si.get("loose_share")) is not None and tiles: si["loose_share_se"] = _r(math.sqrt(si["loose_share"] * (1 - si["loose_share"]) / tiles))
    return o
