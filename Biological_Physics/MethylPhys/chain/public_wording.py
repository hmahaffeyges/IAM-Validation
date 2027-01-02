"""public_wording.py - the last step on every page and bundle the chain writes (decision): no status labels and no barred words.
The chain is pre-peer-review: it does not label its own readings as commissioned, in development or signed off; each reading stands with its
value, its uncertainty, its operating range and its measured limits, and readers judge it by their own rules. The word 'healthy' is never used:
the reference is the law's, and the atlas's cells are purified reference cells. Values, numbers and keys of readings are never changed here,
only wording; bundle keys named for a status are renamed (development -> law_readings, commissioning -> known_answer_tests).
Ships with the chain (no the project's records needed at run time). scrub(text) -> text; scrub_obj(obj) -> obj; hits(text) -> list of leftover words."""
import re
_R = [
 (r"Signed-off (\w)", lambda m: m.group(1).upper()),
 # the paired readings: each told apart by what it reads, no status word
 (r"Maintenance error rate: the signed-off self-reference beside the law", "Maintenance error rate: the self-reference beside the reading on the law"),
 (r"IAM-A \(signed off\) beside the maintenance error rate on the law(?: \(development\))?", "maintenance error rate (self-reference) beside the maintenance error rate on the law"),
 (r"IAM-A in the mix \(signed off\) beside the mixture reading on the law(?: \(development\))?", "maintenance error rate in the mixture (self-reference) beside the maintenance error rate in the mixture on the law"),
 (r"Whole-sample maintenance in a mixture: the signed-off reading beside the law", "Whole-sample maintenance in a mixture: the self-reference beside the reading on the law"),
 (r"Methylation entropy at identity CpGs: the signed-off reading beside the law", "Methylation entropy at identity CpGs: against the atlas, beside the reading on the law"),
 (r"Met-A, whole sample \(signed off\) beside the entropy ratio on the law(?: \(development\))?", "methylation entropy, whole sample (against the atlas) beside the entropy ratio on the law"),
 (r"Clustering of departures along the genome: the signed-off reading beside the Globe", "Clustering of departures along the genome: the C-Score beside the Globe's clustering"),
 (r"C-Score, whole genome \(signed off\) beside the Globe's departure clustering(?: \(development\))?", "clustering of departures, whole genome (C-Score) beside the Globe's departure clustering"),
 (r"\bDIFFER: signed off within its limit, law-derived beyond", "DIFFER: the first reading within its limit, the reading on the law beyond"),
 (r"\bDIFFER: signed off beyond its limit, law-derived within", "DIFFER: the first reading beyond its limit, the reading on the law within"),
 (r"\bsigned off: ", ""), (r"\blaw-derived: ", " · on the law: "),
 (r"Until the law readings meet the signed-off known answers, both are shown and compared\.\s*", ""),
 (r"(Met-A|C-Score), signed off", r"\1"),
 (r"(?i)\bsigned[- ]off\s+", ""), (r"\s*\((?:signed[- ]off)\)", ""), (r"the islands territory as signed off", "the islands territory as read"),
 # commissioned / development
 (r"\bCOMMISSIONED\b", "KNOWN_ANSWERS_MET"),
 (r"flag development: each row's readings carry their own status; not commissioned unless an instrument's row says so\.?\s*", ""),
 (r"[;,]?\s*not commissioned by\s*(?=<|$)", ""),
 (r"Status: development; not commissioned by our standards;[^.<]*\.\s*", ""),
 (r"Status:? Development, not commissioned\.\s*", ""), (r"Status: commissioned\.\s*", ""),
 (r"DEVELOPMENT: not commissioned by our own standards\.\s*", ""),
 (r"[;,]?\s*not commissioned by our (?:own )?standards(?: \(development[^)]*\))?", ""),
 (r"flag development: each row's readings carry their own status; not commissioned unless an instrument's row says so\.?\s*", ""),
 (r";?\s*not commissioned unless an instrument's row says so", ""),
 (r"label development \(([^)]*?);\s*not commissioned\)", r"(\1)"), (r",?\s*label development\b", ""),
 (r";\s*not commissioned\)", ")"), (r"\bnot commissioned\b[;,]?\s*", ""),
 (r"commissioned for [^;()]*?\(sorted sample, this platform\); every other row development", ""),
 (r"commissioned \(neutrophils, monocytes, CD4 T, CD8 T\)", ""),
 (r"the commissioned six-cell tool's", "the six-cell tool's"), (r"the commissioned six-cell call", "the six-cell call"),
 (r"is commissioned on\b", "is built on"), (r"of the commissioned rule", "of the rule"),
 (r"their own commissioned reference", "their own reference"),
 (r"the IAM-Deconvolver's commissioning", "the IAM-Deconvolver's known-answer tests"),
 (r"\bcommissioning\b", "known_answer_tests"), (r"\bcommissioned\b", ""),
 (r"report safeguards: claim scan, development labels, scope, red flags", "report safeguards: claim scan, scope, red flags"),
 (r"every development reading labelled; ", ""), (r"development build; ", ""), (r"\bdevelopment build\b", ""),
 (r"Development readings \(to merge or review\)", "Further readings"),
 (r"its mixture form is in development \(iam_a_mix\)", "its mixture form is read separately (iam_a_mix)"),
 (r"\(development, (--[a-z-]+)\)", r"(\1)"),
 (r"next tested on planted changes, then on healthy bloods, which should stay dark\.?", ""),
 (r"The sample reading is\s*$", ""),
 (r"\bdevelopment\.(law_sphere|[a-z_]+)", r"law_readings.\1"),
 (r"\s*\(development\)", ""), (r"\bDEVELOPMENT_BUILD\b", "RESEARCH_USE"),
 (r"(?i)(?<![-_./])\bdevelopment\b(?![_./])", ""),
 # the plasma answer
 (r"Each cell type, side by side \(the plasma answer\)", "Each cell type, side by side"),
 (r"a summary line, the plasma answer is per cell", "a summary line; the answer is per cell"),
 # healthy
 (r"healthy cell types", "purified reference cell types"), (r"its own expected healthy self", "its own expected reference state"),
 (r"that site's healthy width \(how much healthy people vary there", "that site's reference width (how much people vary there"),
 (r"that site's healthy width", "that site's reference width"), (r"the atlas's real healthy cells", "the atlas's purified cells"),
 (r"this sample's own mix of healthy cells", "this sample's own mix of reference cells"), (r"the healthy mix", "the reference mix"),
 (r"the healthy reference", "the reference"), (r"the full healthy map", "the full reference map"), (r"the healthy map", "the reference map"),
 (r"This cell's healthy map", "This cell's reference map"), (r"a healthy sample stays nearly dark", "a sample at its reference stays nearly dark"),
 (r"the healthy background", "the reference background"), (r"more methylation than healthy", "more methylation than the reference"),
 (r"healthy blood for this person", "reference blood for this person"), (r"<b>healthy blood", "<b>reference blood"),
 (r"(?i)\bhealthy\b", "reference"),
]
_C = [(re.compile(a), b) for a, b in _R]
_BAD = re.compile(r"(?i)\bhealthy\b|(?<![-_./])\bdevelopment\b(?![_./])|\bcommission(?:ed|ing)\b|\bsigned[- ]off\b|the plasma answer")
def scrub(t):
    if not isinstance(t, str) or not t: return t
    for rx, rep in _C: t = rx.sub(rep, t)
    return re.sub(r"\(\s*\)", "", t)
_KEYS = {"development": "law_readings", "commissioning": "known_answer_tests", "healthy": "reference_level", "Development readings (to merge or review)": "Further readings"}
def scrub_obj(o, keys=True):
    """keys=False keeps every key (for the renderers, which read the chain's own keys); the bundle on disk is written with keys=True."""
    if isinstance(o, dict): return {(_KEYS.get(k, k) if keys and isinstance(k, str) else k): scrub_obj(v, keys) for k, v in o.items()}
    if isinstance(o, list): return [scrub_obj(v, keys) for v in o]
    if isinstance(o, str): return scrub(o)
    return o
_BLOCK = re.compile(r"(<script\b[^>]*>.*?</script\s*>|<style\b[^>]*>.*?</style\s*>)", re.S | re.I)
_LIT = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|`(?:[^`\\]|\\.)*`|/\*.*?\*/|//[^\n]*', re.S)
def _scrub_code(code):
    """A page's script or style: the wording rules only inside its quoted text and its comments, never on its code (in code '()' is a call),
    never on an object key (a quoted string after '{' or ',' and before ':'), never on encoded data (a long quoted string with no space)."""
    def one(m):
        s = m.group(0)
        if s.startswith("/"): return scrub(s)
        key = re.match(r"\s*:", code[m.end():m.end() + 8]) and re.search(r"[{,]\s*$", code[max(0, m.start() - 8):m.start()])
        if key or (len(s) > 400 and " " not in s): return s
        return s[0] + scrub(s[1:-1]) + s[-1]
    return _LIT.sub(one, code)
_SRCDOC = re.compile(r'(\bsrcdoc=")([^"]*)(")')
def _scrub_text(t):
    """Page text outside scripts; a page held in an iframe's srcdoc attribute (escaped HTML) is scrubbed as a page of its own."""
    import html as _h
    parts = _SRCDOC.split(t); out = []
    for i in range(0, len(parts), 4):
        out.append(scrub(parts[i]))
        if i + 3 < len(parts) + 1 and i + 1 < len(parts): out.append(parts[i + 1] + _h.escape(scrub_page(_h.unescape(parts[i + 2])), quote=True) + parts[i + 3])
    return "".join(out)
def scrub_page(t):
    """An HTML page: its text scrubbed as any text; its scripts and styles only in their quoted text and comments."""
    if not isinstance(t, str) or not t: return t
    parts = _BLOCK.split(t)
    return "".join(_scrub_code(p) if i % 2 else _scrub_text(p) for i, p in enumerate(parts))
def hits(t): return [t[max(0, m.start() - 60):m.end() + 40] for m in _BAD.finditer(t or "")]
def scrub_file(path):
    t = open(path, encoding="utf-8").read(); s = scrub_page(t) if str(path).lower().endswith((".html", ".htm")) else scrub(t)
    if s != t: open(path, "w", encoding="utf-8").write(s)
    return len(hits(s))
