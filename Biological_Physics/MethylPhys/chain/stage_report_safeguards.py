#!/usr/bin/env python3
"""REPORT SAFEGUARDS: claim scan, development labels, scope, red flags (build 2026-12-11, information-sphere branch). Instrument database
row S02 (restored from the earlier report's safeguards; the current report builder lacks them). A rule, not physics.

claim_scan(text)   every rendered sentence scanned against the allowed wording: disease or population claims (the earlier report's list),
                   'healthy' outside a dataset's own label, the retired names, internal identifiers (finding, edit, check, decision ids),
                   and any mention of automated assistance. Each hit with its kind and the sentence it sits in.
development(o, t)  every reading the bundle marks as development (its label or status) must carry the word 'development' within the same
                   rendered paragraph as its name; each one that does not is listed.
scope(o, t)        the scope statement the report must carry: specimen, platform, research use only, the commissioning status of each reading,
                   and the laboratory term's provenance (the atlas laboratory's term unless this laboratory has its own). Missing lines listed.
red_flags(o)       from the bundle only: exceedances (any reading whose state starts with 'exceedance'), readings NOT_AVAILABLE or
                   NOT_ASSESSABLE with their reasons, cells on the pooled kappa (flagged), and the development build note.
read(o, text)      all four, written to the bundle at o['report_safeguards']; PASS only when the claim scan, labels and scope pass.
An exceedance is never a diagnosis: the red flags say 'monitor and re-check', as the gauge's operating limits do.
"""
import re, json, html as _html

CLAIM = r"\b(cancer|tumou?r|leuka?emia|lymphoma|carcinoma|malignan\w*|diagnos(?!tic test)\w*|disease|cohort|population|percentile|age-matched|risk|prognos\w*|patient)\b"
WORDS = dict(healthy=r"\bhealthy\b", retired_name=r"\b(IAM-A|Met-A|C-Score|C-score|Cscore)\b", koide=r"\bKoide\b",
             internal_id=r"\b(F\d{3,4}|W_[A-Z0-9_]{2,}|edit \d{2,4}|[A-Z]{1,3}\d{2}[a-z]?(?=\s*[:(])(?!\s*\((?:gene|promoter|upstream|downstream|exon|intron|intergenic|first exon|TSS|5'|3')))\b",   # a gene name in the where table, such as PRR25 (gene body), is not an internal id
             assistance=r"\b(AI|artificial intelligence|language model|chatbot|assistant[- ]generated)\b")
SCOPE_LINES = dict(specimen=r"\bspecimen\b", platform=r"\bplatform\b", research_use=r"research use only", not_diagnostic=r"not a diagnostic test",
                   laboratory_term=r"laboratory(?:'s)? (?:calibration )?term")


def _text(t):
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I); t = re.sub(r"<!--GAUGE-->.*?<!--/GAUGE-->", " ", t, flags=re.S)
    t = re.sub(r"<(p|div|tr|li|h\d|br)[^>]*>", "\n", t, flags=re.I); t = re.sub(r"<[^>]+>", " ", t); return _html.unescape(t)


def _sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip()]


def claim_scan(text, dataset_labels=()):
    """Hits by kind. dataset_labels: a dataset's own label text (e.g. a public deposit's group name) allowed to carry 'healthy'."""
    hits = []
    for s in _sentences(_text(text)):
        s_ = s
        for lab in dataset_labels: s_ = s_.replace(lab, " ")
        for m in re.finditer(CLAIM, s_, flags=re.I): hits.append(dict(kind="claim", word=m.group(0), sentence=s[:200]))
        for kind, rx in WORDS.items():
            for m in re.finditer(rx, s_, flags=0 if kind in ("retired_name", "internal_id", "assistance") else re.I): hits.append(dict(kind=kind, word=m.group(0), sentence=s[:200]))
    return hits


def _walk(o, path=()):
    if isinstance(o, dict):
        yield path, o
        for k, v in o.items():
            if not str(k).startswith("_"): yield from _walk(v, path + (str(k),))
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from _walk(v, path + (str(i),))


def development(o, text):
    paras = [p for p in re.split(r"\n\s*\n|\n", _text(text)) if p.strip()]; missing = []
    for path, d in _walk(o):
        lab = " ".join(str(d.get(k, "")) for k in ("label", "status", "release", "basis")).lower(); name = d.get("name")
        if "development" not in lab or not isinstance(name, str): continue
        key = name.split(":")[0].strip()[:60]
        near = [p for p in paras if key.lower() in p.lower()]
        if near and not any("development" in p.lower() for p in near): missing.append(dict(reading=key, path="/".join(path)))
    return missing


def scope(o, text):
    t = _text(text).lower(); miss = [k for k, rx in SCOPE_LINES.items() if not re.search(rx, t)]
    return dict(specimen=o.get("specimen"), platform=o.get("platform") or o.get("array_type") or ("sequencing" if o.get("iam_a") else None), missing_lines=miss)


def red_flags(o):
    F = []; seen = set()
    def add(level, code, text):
        if (code, text) in seen: return
        seen.add((code, text)); F.append(dict(level=level, code=code, text=text))
    for path, d in _walk(o):
        st = str(d.get("state", "")); p = "/".join(path)
        if st.startswith("exceedance"): add("FLAG", "EXCEEDANCE", f"{p}: {st} (an operating limit passed: monitor and re-check; never a diagnosis)")
        if d.get("status") in ("NOT_AVAILABLE", "NOT_ASSESSABLE"): add("NOTE", d["status"], f"{p}: {d.get('reason', '')}")
        if d.get("kappa_pooled") or "KAPPA_POOLED" in str(d.get("source", "")) or "kappa pooled" in str(d.get("flag", "")).lower():
            add("CAUTION", "KAPPA_POOLED", f"{p}: the unmethylated side read on the pooled kappa (no reading of this cell's own)")
    add("NOTE", "DEVELOPMENT_BUILD", str(o.get("build", "development build")) + "; research use only, not a diagnostic test")
    return F


def read(o, text, dataset_labels=()):
    hits = claim_scan(text, dataset_labels); dev = development(o, text); sc = scope(o, text); rf = red_flags(o)
    ok = not hits and not dev and not sc["missing_lines"]
    return dict(name="report safeguards: claim scan, development labels, scope, red flags", status="PASS" if ok else "FAIL",
                claim_scan=dict(hits=hits[:200], kinds=sorted({h["kind"] for h in hits}), count=len(hits)), development_unlabelled=dev, scope=sc, red_flags=rf,
                rule="every rendered claim within the allowed wording; every development reading labelled; scope stated; red flags from the bundle")
