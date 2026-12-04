"""Check every number in the JCIM manuscript: the RSOS claim set (scripts/verify_claims_rsos.py) + the J1 runs.

  python scripts/verify_claims_jcim.py            # check paper/jcim/manuscript.md

The JCIM text is the RSOS text with a rewritten abstract and two added sections (3.10, 4.9). Every RSOS claim must still
occur verbatim, except the RSOS abstract's own sentences (RSOS_ABSTRACT, each re-checked below in its JCIM wording) and
the table-reference style ("table 1" -> "Table 1"). The J1 claims are filled from results/j1 (scripts/56, 58, 59, 60
and the COD model's training log) and results/rsos_numbers.json. Exit code = failed claims + placeholders left.
"""
from __future__ import annotations

import json
import re
import sys
from importlib import import_module

MD = "paper/jcim/manuscript.md"
sys.argv = [sys.argv[0], "--md", MD]
sys.path.insert(0, "scripts")
V = import_module("verify_claims_rsos")
f2, f3, mci, mr, about, need, words = V.f2, V.f3, V.mci, V.mr, V.about, V.need, V.words
D, AS, CODR, MOD = V.D, V.AS, V.CODR, V.MOD

RSOS_ABSTRACT = ("built a benchmark of ", "determined at ambient pressure (", "compound-weighted fraction of ",
                 "ranks it first for none of these compounds", "are retrieved by the model at a median rank of ")


def J(p):
    return json.load(open(f"results/j1/{p}"))


A = J("rescore_main_cod_cod_sym_s0.json")
XC, XO = J("xtalnet_rescore_main_csd.json"), J("xtalnet_rescore_main_cod.json")
ST, SV = J("cod_sim_retrieval_test_cod_sym_s0.json"), J("cod_sim_retrieval_val_cod_sym_s0.json")
XS = J("xtalnet_cod_sim_retrieval_test.json")
RM = J("random_median_ranks.json")
H = J("cod_sym_s0_history.json")
best = max(H, key=lambda e: e["val_top1"])
sc_amb_csd_model = MOD["d3_sym_s0"]["ambient_sc_macro_top1"]
x_none = all(XC["macro"][k]["top1"]["value"] == 0 for k in XC["macro"]) and \
    all(XO["macro"][k]["top1"]["value"] == 0 for k in XO["macro"])
xs, sc_, sd_ = XS["clean"], ST["clean"], ST["degraded"]
pc = XC["paired_vs_base"]["std|model_bkg"]["top10"]
codm = CODR["per_pattern"]["std|model_bkg"]["median_rank"]

J1 = [
    # abstract (JCIM wording of the RSOS abstract claims)
    f"We curated a benchmark of {D['n_queries']} measured patterns of {D['n_compounds']} organic compounds",
    f"rank it first for a compound-weighted {V.rng(V.amb_tol)} of {AS['n_ambient_compounds']} compounds",
    need(sc_amb_csd_model == 0 and x_none, "ranks it first for none, and so does the published model XtalNet."),
    # 4.9, J1a
    need(best["epoch"] == H[-1]["epoch"] == 59, f"in-batch top-1 of {f3(best['val_top1'])} on its degraded validation patterns"),
    f"512 for {f2(sc_['inbatch_top1'])} of the clean and {f2(sd_['inbatch_top1'])} of the degraded patterns, and among all "
    f"{ST['n_library']:,} entries for {f2(sc_['full_top1'])} and {f2(sd_['full_top1'])} (median ranks "
    f"{mr(sc_['full_median_rank'])} and {mr(sd_['full_median_rank'])})",
    need(sc_["inbatch_top1"] > 0.5 >= sc_["full_top1"], "expectation of a clean top-1 above 0.5 therefore holds within "
         "batches but not against the full library"),
    f"compound-weighted top-1 of {f2(A['macro']['std|model_bkg']['top1']['value'])} "
    f"[{f2(A['macro']['std|model_bkg']['top1']['ci'][0])}, {f2(A['macro']['std|model_bkg']['top1']['ci'][1])}] over "
    f"{XO['paired_vs_base']['std|model_bkg']['top1']['n_compounds']} compounds and a median rank of "
    f"{mr(A['per_pattern']['std|model_bkg']['median_rank'])}, against "
    f"{f2(CODR['macro']['std|model_bkg']['top1']['value'])} and {mr(codm)} for the CSD model",
    need(round(A["macro"]["sc|model_bkg"]["top1"]["value"] * 9) == 1, "single-crystal compounds it ranks the answer first for one"),
    # 4.9, J1b
    need(x_none, "XtalNet as released ranks the answer first for none of the measured patterns"),
    need(round(XO["per_pattern"]["std|model_bkg"]["top10"] * 190) == 1 and round(XO["per_pattern"]["std|model_raw"]["top10"] * 190) <= 1,
         f"places a correct entry among the first ten for one of the {XO['meta']['n_queries']} patterns of the replica"),
    f"median rank of {mr(XC['per_pattern']['std|model_bkg']['median_rank'])} of the {XC['meta']['n_library']:,} CSD entries "
    f"and {mr(XO['per_pattern']['std|model_bkg']['median_rank'])} of the {XO['meta']['n_library']:,} COD entries, against "
    f"about {about(RM['csd']['std']['random_median_rank'])} and {about(RM['cod']['std']['random_median_rank'])} for a random ordering",
    f"our models reach medians of about {about(MOD['d3_sym_s0']['std_median_rank'])} and "
    f"{about(min(codm, A['per_pattern']['std|model_bkg']['median_rank']))}–{about(max(codm, A['per_pattern']['std|model_bkg']['median_rank']))}",
    f"compound-weighted top-10 is {f2(-pc['diff'])} [{f2(-pc['ci'][1])}, {f2(-pc['ci'][0])}] below our model's",
    need(xs["full_top1"] == 0, f"within batches of 512 for {f3(xs['inbatch_top1'])} of the patterns (chance "
         f"{f3(xs['inbatch_chance_top1'])}) and among all {XS['n_library']:,} entries for none (median rank "
         f"{mr(xs['full_median_rank'])}, against {mr(xs['full_chance_median_rank'])} by chance), against "
         f"{f2(sc_['inbatch_top1'])} and {f2(sc_['full_top1'])} for the model trained on the COD"),
    need(x_none and xs["inbatch_top1"] < sc_["inbatch_top1"] and xs["full_top1"] < sc_["full_top1"],
         "Both preregistered expectations hold."),
    # pipeline check (results/j1/README.md; SI S15)
    need(abs(SV["degraded"]["inbatch_top1"] - H[-1]["val_top1"]) < 2e-3, "J1 pipeline check"),
]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    body = open(MD, encoding="utf-8").read()
    body = body[body.index("## Abstract"):]
    text = V.norm(body)
    rsos = [c.replace("(table 1)", "(Table 1)") for c in V.CLAIMS if not V.norm(c).startswith(RSOS_ABSTRACT)
            and not any(V.norm(c).startswith(p) for p in RSOS_ABSTRACT)]
    dropped = len(V.CLAIMS) - len(rsos)
    claims = rsos + [c for c in J1 if c != "J1 pipeline check"]
    bad = [c for c in claims if V.norm(c) not in text]
    bad += [c for c in J1 if c.startswith("PREMISE FAILED") and c not in bad]
    for c in bad:
        print("MISSING:", V.norm(c)[:400])
    left = sorted(set(re.findall(r"\{\{([A-Za-z0-9_]+)\}\}", body)))
    for k in left:
        print("PLACEHOLDER LEFT:", k)
    print(f"{len(claims) - len(bad)}/{len(claims)} claims found verbatim ({len(rsos)} from RSOS, {dropped} RSOS abstract "
          f"claims replaced, {len(J1) - 1} J1 + abstract); {len(left)} placeholders left")
    return len(bad) + len(left)


if __name__ == "__main__":
    sys.exit(main())
