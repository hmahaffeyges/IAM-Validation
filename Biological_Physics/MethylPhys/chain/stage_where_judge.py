"""Where it changed, read off the Locator's own false discovery control (wiring edit 2026-12-10; replaces the allowances measured on atlas
libraries, where_rules_v1.json). Every 'where' reader now calls places against IAM's Law with Benjamini and Hochberg at its false discovery rate
q, so the called count carries its own bound: among the places called, at most q x called are expected to be false. This stage reads each reader's
called count already in the bundle (o['where'], o['where_regions'], o['where_shape']) and labels it: 'changed places found' when the reader called
at least one place, else 'no place departs from the law beyond the null'. The places themselves are unchanged and still listed either way."""


def judge(o, cell=None, R=None):
    """cell and R are kept for the chain's call; nothing is read from a rules file."""
    out = []
    def add(key, rec):
        if not isinstance(rec, dict) or rec.get("status", "OK") != "OK" or rec.get("called") is None: return
        c = int(rec["called"]); q = float(rec.get("fdr") or o.get("where", {}).get("fdr") or 0.05)
        out.append(dict(reader=key, called=c, fdr=q, false_places_expected_at_most=round(q * c, 2), beyond_operating_limit=rec.get("called_beyond_operating_limit"),
                        label="changed places found" if c > 0 else "no place departs from the law beyond the null"))
    w = o.get("where") or {}
    if w.get("status") == "OK":
        add("locator|places|all_places", dict(called=sum(int((w.get(k) or {}).get("called") or 0) for k in ("loss", "gain")), fdr=w.get("fdr"),
                                              called_beyond_operating_limit=sum(int((w.get(k) or {}).get("called_beyond_operating_limit") or 0) for k in ("loss", "gain"))))
    g = o.get("where_regions") or {}
    for fam, sets in (g.get("families") or {}).items():
        for st, v in (sets or {}).items(): add(f"regions|{fam}|{st}", v)
    s = o.get("where_shape") or {}
    for win, x in (s.get("windows") or {}).items():
        for kind, v in (x or {}).items():   # window wiring 2026-12-10: every kind the window reader gives (coupling, run lengths 2, 3, 4 or more)
            if isinstance(v, dict) and "called" in v: add(f"where_shape|windows/{win}|{kind}", v)
    return dict(status="OK", cell=cell, rule="Benjamini-Hochberg false discovery control of each reader (no allowance file)", readers=out,
                changed=[r["reader"] for r in out if r["label"] == "changed places found"])
