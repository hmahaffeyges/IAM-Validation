"""DEV-CHAIN-Q2-01: IAM-A sample-shape reference v2 (edit 302, 2026-11-30; design PRIVATE-SHAPE2; sign-off cell seq.04.so_cov). v1's 153 stamped
atlas counts (shape_out/) plus the three atlas granulocyte libraries GSM5652313/14/15 (shape_out_v2/, counted by chain Stage Q2 count_pat on
hg19 tiles on main 0ffdfdcd, the same count v1's inputs had), built by the same Q2.build_shape_reference. Megakaryocytes stay
identification-only (stage_metaa_atlas.ID_ONLY: never part of a healthy expectation, no IAM-A reading). v1 stays the default
(SHAPE_DEFAULT = 1, the commissioned file) until the rehearsal written here is judged: every v1 input and the ENCODE five read under v1 and v2
(no decision may change for v1's types), and each granulocyte held out against v2 built without it."""
import os, sys, json, glob
H0 = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(H0, "../../../../..")); H = os.path.join(R, "Biological_Physics/MethylPhys/doors/data/DEV_CHAIN_Q2_01")
sys.path.insert(0, os.path.join(R, "Biological_Physics/MethylPhys/chain")); import stage_q2_selfref as Q2
KNOWN = {v["chain_sha"] for v in json.load(open(os.path.join(R, "CANON/chain_versions.json")))["versions"]}
def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(H, d, "*.json"))):
        o = json.load(open(f)); st = o["chain_stamp"]
        assert Q2.payload_sha(o) == st["payload_sha256"], f"{f}: edited after the chain wrote it"
        assert st["chain_sha"] in KNOWN, f"{f}: chain version not committed"
        out[os.path.basename(f)] = o
    return out
N, N2 = load("shape_out"), load("shape_out_v2")
L = {k: v for k, v in N.items() if k.startswith("GSM")}; E = {k: v for k, v in N.items() if k.startswith("ENCFF")}
assert len(L) == 153 and len(E) == 5 and len(N2) == 3 and all(v["cell"] == "granulocytes" for v in N2.values()), (len(L), len(E), len(N2))
ref = Q2.build_shape_reference(list(L.values()) + list(N2.values()))
ref.update(version=2, built_from="Loyfer 2023 (GSE186458): v1's 153 healthy samples (56 cell types) plus the three granulocyte libraries GSM5652313/14/15, chain Stage Q2 counts with tile percentiles (edit 302)")
Q2.write_json(ref, os.path.join(Q2.LINE_DIR, "shape_reference_v2.json"), inputs=[dict(name=k, sha256=v["chain_stamp"]["payload_sha256"]) for k, v in sorted({**L, **N2}.items())], manifest=["COM-IAMA-053"])
v1 = Q2.shape_reference(1); diff = []
for k, e in list(L.items()) + list(E.items()):
    c = e.get("loyfer_cell") or e["cell"]; a, b = Q2.shape_check(e, c, ref=v1)["read"], Q2.shape_check(e, c, ref=ref)["read"]
    if a != b: diff.append(dict(file=k, cell=c, v1=a, v2=b))
ho = []
for k, e in sorted(N2.items()):
    r2 = Q2.build_shape_reference(list(L.values()) + [x for kk, x in N2.items() if kk != k]); s = Q2.shape_check(e, "granulocytes", ref=r2)
    ho.append(dict(file=k, read=s["read"], tile_p10=s.get("tile_p10"), limit=s.get("limit")))
out = dict(margin_v1=v1["margin"], margin_v2=ref["margin"], cells_v1=len(v1["cells"]), cells_v2=len(ref["cells"]), granulocytes=ref["cells"]["granulocytes"],
           decisions_changed=diff, decisions_compared=len(L) + len(E), granulocytes_held_out=ho, default_version=Q2.SHAPE_DEFAULT)
Q2.write_json(out, os.path.join(H, "shape_v2_rehearsal.json"), manifest=["COM-IAMA-053"]); print(json.dumps(out))
