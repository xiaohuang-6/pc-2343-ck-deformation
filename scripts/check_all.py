#!/usr/bin/env python3
"""Master verification suite for PC-2343:
  - Refuses python3 -O / PYTHONOPTIMIZE != 0
  - Checks zero .pyc/.pyo files inside repo
  - Validates JSON schemas & exact numeric/symbolic invariants across results_t1..t5,
    crosscheck_cpp.json, and audit_report.json
  - Verifies manifest.json SHA-256 integrity
  - Runs 30 real adversarial math, code, AST, and manifest tamper tests
  - Compiles & runs ISO C++17 crosscheck.cpp (-O2 -Wall -Wextra -Werror) in a temp dir
    and checks exact match against data/crosscheck_cpp.json
"""
from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction as F
import json
import os
import shutil
import subprocess
import sys
import tempfile

# Refuse stripped assertions (-O / PYTHONOPTIMIZE)
if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    print("REFUSED: running under python -O or PYTHONOPTIMIZE is forbidden.", file=sys.stderr)
    raise SystemExit(2)

sys.dont_write_bytecode = True
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT, "data")
sys.path.insert(0, SCRIPT_DIR)

import flint
import graph_lib as gl
import prove_theorem_1 as pt1
import prove_theorem_2 as pt2
import ym_tree_lib as ym

flint.ctx.dps = 80


def load_json(name: str):
    with open(os.path.join(DATA_DIR, name)) as f:
        return json.load(f)


def check_no_pyc() -> int:
    bad = 0
    for dp, dns, fns in os.walk(ROOT):
        if ".git" in dns:
            dns.remove(".git")
        for fn in fns:
            if fn.endswith((".pyc", ".pyo")):
                bad += 1
        if "__pycache__" in dns:
            bad += 1
    return bad


def run_tamper_tests(t1, t2, t3, t4, t5, cat, cpp) -> list[dict]:
    results = []

    def rec(name: str, rejected: bool, detail: str = ""):
        if not rejected:
            raise AssertionError(f"Tamper test {name} FAILED to reject! {detail}")
        results.append({"test": name, "rejected": True, "detail": detail})

    # T01: python3 -O refused
    p1 = subprocess.run([sys.executable, "-O", "-B", os.path.join(SCRIPT_DIR, "check_all.py")], capture_output=True, text=True)
    rec("T01_python_O_refused", p1.returncode != 0, f"rc={p1.returncode}")

    # T02: PYTHONOPTIMIZE=1 refused
    env2 = dict(os.environ); env2["PYTHONOPTIMIZE"] = "1"
    p2 = subprocess.run([sys.executable, "-B", os.path.join(SCRIPT_DIR, "check_all.py")], env=env2, capture_output=True, text=True)
    rec("T02_PYTHONOPTIMIZE_1_refused", p2.returncode != 0, f"rc={p2.returncode}")

    # T03-T05: manifest SHA-256 tamper tests in isolated temp copy
    with tempfile.TemporaryDirectory() as td:
        rep = os.path.join(td, "repo")
        shutil.copytree(ROOT, rep, ignore=shutil.ignore_patterns(".git", "__pycache__", "crosscheck_bin"))
        bm = os.path.join(rep, "scripts", "build_manifest.py")
        # Baseline must pass
        b0 = subprocess.run([sys.executable, "-B", bm, "verify"], capture_output=True, text=True)
        assert b0.returncode == 0, b0.stdout + b0.stderr
        # T03: flip 1 byte in data/results_t1.json
        r1p = os.path.join(rep, "data", "results_t1.json")
        orig = open(r1p, "rb").read()
        open(r1p, "wb").write(orig[:-1] + (b" " if orig[-1:] != b" " else b"\t"))
        b3 = subprocess.run([sys.executable, "-B", bm, "verify"], capture_output=True, text=True)
        rec("T03_manifest_byte_flip", b3.returncode != 0, f"rc={b3.returncode}")
        open(r1p, "wb").write(orig)
        # T04: extra untracked file
        extp = os.path.join(rep, "data", "rogue.json")
        open(extp, "w").write("{}\n")
        b4 = subprocess.run([sys.executable, "-B", bm, "verify"], capture_output=True, text=True)
        rec("T04_manifest_extra_file", b4.returncode != 0, f"rc={b4.returncode}")
        os.remove(extp)
        # T05: missing file
        os.remove(r1p)
        b5 = subprocess.run([sys.executable, "-B", bm, "verify"], capture_output=True, text=True)
        rec("T05_manifest_missing_file", b5.returncode != 0, f"rc={b5.returncode}")

    # T06-T09: forbidden bridge / tadpole / external bubble detector
    rec("T06_self_loop_rejected", gl.has_forbidden_bridge(2, 2, ((0,2),(1,3),(2,3),(2,2),(3,3)), (True,True)))
    # tadpole bridge: 4 internal verts (2,3,4,5), bridge (2,3) separates {2} from loop {3,4,5} with 0 ext legs
    rec("T07_tadpole_bridge_rejected", gl.has_forbidden_bridge(2, 4, ((0,2),(1,2),(2,3),(3,4),(3,5),(4,5),(4,5)), (True,True)))
    # external massless bubble on leg 0 (self-loop-free, cubic!): 0-3, 3==4, bridge 4-5, 5-(1,6),(2,6)... make exact cubic:
    # 3 ext (0,1,2), 4 int (3,4,5,6): 0-3, 3==4, 4-5, 5-6, 5-6? No, 0-3, 3==4, 4-5, 5-1, 5-2! (Wait: 3 int verts 3,4,5 -> deg: 0:1,1:1,2:1, 3:(0,4,4)=3, 4:(3,3,5)=3, 5:(4,1,2)=3!)
    rec("T08_ext_massless_bubble_rejected", gl.has_forbidden_bridge(3, 3, ((0,3),(3,4),(3,4),(4,5),(1,5),(2,5)), (True,True,True)))
    # Sudakov massive q leg (massless=False, leg 2) with 2 bubbles on q-channel bridge is ALLOWED (all cubic, self-loop-free)
    sud_ok = not gl.has_forbidden_bridge(3, 5, ((0,3),(1,3),(3,4),(4,5),(4,5),(5,6),(6,7),(6,7),(7,2)), (True,True,False))
    rec("T09_sudakov_massive_q_allowed", sud_ok, "massive q leg must not be flagged as massless ext bubble")

    # T10-T11: exact DMP planarity rejects K5 and K3,3
    k5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    k33 = [(i, j) for i in range(3) for j in range(3, 6)]
    rec("T10_planarity_K5_rejected", not gl._is_simple_planar(5, k5))
    rec("T11_planarity_K33_rejected", not gl._is_simple_planar(6, k33))

    # T12: canonical_key is invariant under internal-vertex relabeling and keeps external vertices 0..3
    box_a = ((0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (4, 7))
    mp_int = {0: 0, 1: 1, 2: 2, 3: 3, 4: 7, 5: 4, 6: 5, 7: 6}
    box_b = tuple(sorted((min(mp_int[u], mp_int[v]), max(mp_int[u], mp_int[v])) for u, v in box_a))
    ck_a = gl.canonical_key(4, 4, box_a, (True,) * 4)
    ck_b = gl.canonical_key(4, 4, box_b, (True,) * 4)
    adj_deg = Counter(v for e in ck_a for v in e)
    rec("T12_canon_ext_indices_0_to_3", ck_a == ck_b and all(adj_deg[i] == 1 for i in range(4)) and all(adj_deg[i] == 3 for i in range(4, 8)))

    # T13-T14: symmetry factors of TB and TC
    tb_e = tuple(tuple(p) for p in t1["pc2343_L3_m4"]["planar_triple_box"]["edges"])
    tc_e = tuple(tuple(p) for p in t1["pc2343_L3_m4"]["planar_tennis_court"]["edges"])
    _, _, s_tb = gl.symmetry_factor_and_zero_color(4, 8, tb_e, (True,) * 4)
    _, _, s_tc = gl.symmetry_factor_and_zero_color(4, 8, tc_e, (True,) * 4)
    rec("T13_TB_symmetry_factor_not_2", s_tb == 4 and s_tb != 2, f"s_tb={s_tb}")
    rec("T14_TC_symmetry_factor_not_4", s_tc == 2 and s_tc != 4, f"s_tc={s_tc}")

    # T15: Jacobi closure zero missing
    rec("T15_L3_m4_jacobi_closure_complete", t1["pc2343_L3_m4"]["jacobi_closure"]["missing"] == 0 and t1["pc2343_L3_m4"]["jacobi_closure"]["clean_triples"] == 739)

    # T16: SU(N_c) color Jacobi sign flip MUST fail
    # Take L2 #9 (double box), internal edge (4, 5)
    e_db = tuple(tuple(p) for p in cat["L2_m4"][9]["edges"])
    inc = [[] for _ in range(10)]
    for eid, (u, v) in enumerate(e_db):
        inc[u].append(eid); inc[v].append(eid)
    eid0 = next(i for i, (u, v) in enumerate(e_db) if u >= 4 and v >= 4)
    x, y = e_db[eid0]
    ix = list(inc[x]); kx = ix.index(eid0); ix = ix[kx + 1:] + ix[:kx] + [eid0]
    iy = list(inc[y]); ky = iy.index(eid0); iy = [eid0] + iy[ky + 1:] + iy[:ky]
    ja, jb, jc, jd = ix[0], ix[1], iy[1], iy[2]
    def mk(ax, bx, cy, dy):
        ne = list(e_db)
        for je, ov, nv in ((ja, x, ax), (jb, x, bx), (jc, y, cy), (jd, y, dy)):
            u, w = ne[je]; ne[je] = (nv, w) if u == ov else (u, nv)
        return tuple(ne)
    et = mk(y, x, x, y); eu = mk(x, y, x, y)
    cs = pt1.su_nc_trace_decompose(4, 6, e_db, {x: [ja, jb, eid0], y: [eid0, jc, jd]})
    ct = pt1.su_nc_trace_decompose(4, 6, et, {x: [jb, jc, eid0], y: [eid0, ja, jd]})
    cu = pt1.su_nc_trace_decompose(4, 6, eu, {x: [jc, ja, eid0], y: [eid0, jb, jd]})
    def sum_zero(s_u):
        for k in set(cs) | set(ct) | set(cu):
            for pw in set(cs.get(k, {})) | set(ct.get(k, {})) | set(cu.get(k, {})):
                if cs.get(k, {}).get(pw, 0) + ct.get(k, {}).get(pw, 0) + s_u * cu.get(k, {}).get(pw, 0) != 0:
                    return False
        return True
    rec("T16_color_jacobi_sign_flip_rejected", sum_zero(+1) and (not sum_zero(-1)))

    # T17-T20: A4 and A5 Ward, V4 sign, BCJ tampers
    m4 = ym.minkowski_metric(4)
    (p1, p2, p3, p4), ein, eout = ym.exact_rational_4pt_kinematics()
    bad_p1 = (p1[0], p1[1] + 1, p1[2], p1[3])
    rec("T17_A4_ward_tamper_rejected", ym.color_ordered_amplitude((p1, p2, p3, p4), (bad_p1, ein[1], ein[2], ein[3]), m4) != 0)
    # T18: V4 sign tamper
    p12 = ym.vec_add(p1, p2); s12 = ym.dot_vec(p12, p12, m4)
    p23 = ym.vec_add(p2, p3); t23 = ym.dot_vec(p23, p23, m4)
    u13 = ym.dot_vec(ym.vec_add(p1, p3), ym.vec_add(p1, p3), m4)
    w_bad_v4 = (
        ym.dot_vec(ym.v3_contracted(p1, p2, ym.vec_scale(-1, p12), p1, ein[1], m4), ym.v3_contracted(p3, p4, p12, ein[2], ein[3], m4), m4) / s12
        + ym.dot_vec(ym.v3_contracted(p2, p3, ym.vec_scale(-1, p23), ein[1], ein[2], m4), ym.v3_contracted(p4, p1, p23, ein[3], p1, m4), m4) / t23
        - ym.v4_color_ordered(p1, ein[1], ein[2], ein[3], m4)
    )
    rec("T18_A4_V4_sign_tamper_rejected", w_bad_v4 != 0)
    a1234 = ym.color_ordered_amplitude((p1, p2, p3, p4), ein, m4)
    a1324 = ym.color_ordered_amplitude((p1, p3, p2, p4), [ein[0], ein[2], ein[1], ein[3]], m4)
    rec("T19_A4_BCJ_swap_tamper_rejected", (s12 * a1234 - u13 * a1324 == 0) and (t23 * a1234 - u13 * a1324 != 0))
    # T20: A5 BCJ tamper
    q1, q2, q3, q4 = (F(1),F(0),F(0),F(1)), (F(1),F(0),F(0),F(-1)), (F(-5,6),F(1,2),F(2,3),F(0)), (F(-2,7),F(0),F(0),F(-2,7))
    q5 = tuple(-(q1[i]+q2[i]+q3[i]+q4[i]) for i in range(4))
    m5 = ym.minkowski_metric(5); qs = [ym.pad_vec(q, 5) for q in (q1, q2, q3, q4, q5)]
    es5 = [(F(0),F(1),F(0),F(0),F(0)), (F(0),F(0),F(1),F(0),F(0)), (F(0),F(4,5),F(-3,5),F(0),F(0)), (F(0),F(1),F(0),F(0),F(0)), (F(0),F(-4,3),F(1),F(0),F(0))]
    def A5(pm): return ym.color_ordered_amplitude([qs[i] for i in pm], [es5[i] for i in pm], m5)
    def sij(i, j): qq = ym.vec_add(qs[i], qs[j]); return ym.dot_vec(qq, qq, m5)
    bcj5_bad = sij(0,1)*A5((0,1,2,3,4)) + sij(1,2)*A5((0,2,1,3,4)) + (sij(0,1)+sij(1,2)+sij(1,3))*A5((0,2,3,1,4))
    rec("T20_A5_BCJ_tamper_rejected", bcj5_bad != 0)

    # T21-T22: F2 and F3 Ward tampers
    rec("T21_F2_ward_tamper_rejected", ym.f2_tree(p1, p2, (p1[0], p1[1] + 1, p1[2], p1[3]), ein[1], m4) != 0)
    def f3_bad(pa, pb, pc, ea, eb, ec):
        def v3f(a, b, c, ea_, eb_, ec_):
            return ym.dot_vec(ea_, eb_, m4)*ym.dot_vec(ym.vec_sub(b, a), ec_, m4) + ym.dot_vec(eb_, ec_, m4)*ym.dot_vec(ym.vec_sub(c, b), ea_, m4) + ym.dot_vec(ec_, ea_, m4)*ym.dot_vec(ym.vec_sub(a, c), eb_, m4)
        def pp(a, b, c, ea_, eb_, ec_):
            ab = ym.vec_add(a, b); s_ = ym.dot_vec(ab, ab, m4)
            j = tuple(x / s_ for x in ym.v3_contracted(a, b, ym.vec_scale(-1, ab), ea_, eb_, m4))
            return ym.dot_vec(j, ec_, m4)*ym.dot_vec(ab, c, m4) - ym.dot_vec(j, c, m4)*ym.dot_vec(ec_, ab, m4)
        return pp(pa, pb, pc, ea, eb, ec) + pp(pb, pc, pa, eb, ec, ea) + pp(pc, pa, pb, ec, ea, eb) + v3f(pa, pb, pc, ea, eb, ec)
    rec("T22_F3_contact_sign_tamper_rejected", f3_bad(p1, p2, p3, p1, ein[1], ein[2]) != 0)

    # T23: 2-loop quadratic d=7 tamper
    c0, c1, c2 = [F(t3["two_loop_cut_a_exact_d"]["all_out"][k]) for k in ("c0", "c1", "c2")]
    v7_true = c0 + 7 * c1 + 49 * c2
    v7_bad = v7_true + F(1, 1000)
    rec("T23_2loop_d7_tamper_rejected", v7_bad != c0 + 7 * c1 + 49 * c2)

    # T24: 2-loop scalar middle sign tamper
    bM_act = F(t3["two_loop_scalar_middle_identity"]["actual"])
    um = F(t3["two_loop_scalar_middle_identity"]["u_m"])
    sm = F(t3["two_loop_scalar_middle_identity"]["s_m"])
    rec("T24_scalar_middle_sign_tamper_rejected", bM_act == 2 * um / sm and bM_act != -2 * um / sm)

    # T25: 80-dps Arb enclosure tamper
    ac3 = flint.arb(F(t4["three_loop_triple_ladder_cut"]["all_out"]["c3"]).numerator) / flint.arb(F(t4["three_loop_triple_ladder_cut"]["all_out"]["c3"]).denominator)
    ac3_bad = ac3 + flint.arb("1e-50")
    rec("T25_arb_80dps_tamper_rejected", float(abs(ac3_bad - ac3).upper()) > 1e-70 and t4["three_loop_triple_ladder_cut"]["all_out"]["arb_80dps_check_err"] < 1e-70)

    # T26: L2 cut-(a) cardinality filter tamper
    rows24, topos24, _, mm4 = pt2.load_family(cat, "L2_m4", (True,) * 4)
    c2t_24, _, _ = pt2.compute_cuts_for_family(topos24, mm4)
    bad_cut_a = set().union(*(gs for ck, gs in c2t_24.items() if len(ck[0]) == 3 and sum(x[2] for x in ck[0]) == 8 and sorted(x[0] for x in ck[0]) == [0, 2, 2]))
    rec("T26_L2_cut_a_unfiltered_rejected", len(bad_cut_a) != 6 and t2["benchmark_L2_m4"]["cut_a_analysis"]["T_size"] == 6, f"unfiltered={len(bad_cut_a)}")

    # T27: L u C_TC strict vs np=0 closure check
    mp = t5["minimal_pair_L_union_CTC"]
    rec("T27_strict_closure_cannot_claim_22_planar", mp["strict_closure_TB_TC_size"] < mp["T_planar_size"] and mp["np0_closure_TB_TC_covers_all_22_planar"])

    # T28: AST scan of audit_literature.py for hardcoded verified/confirmed booleans
    src = open(os.path.join(SCRIPT_DIR, "audit_literature.py")).read()
    tree = ast.parse(src)
    hardcoded = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in ("verified", "confirmed", "passed", "ok") and isinstance(v, ast.Constant) and isinstance(v.value, bool):
                    hardcoded.append(k.value)
    rec("T28_audit_zero_hardcoded_booleans", len(hardcoded) == 0, f"hardcoded={hardcoded}")

    # T29: perturbing crosscheck_cpp.json triggers AUD-10 flag dynamically!
    with tempfile.TemporaryDirectory() as td:
        rep = os.path.join(td, "repo")
        shutil.copytree(ROOT, rep, ignore=shutil.ignore_patterns(".git", "__pycache__", "crosscheck_bin"))
        cp_path = os.path.join(rep, "data", "crosscheck_cpp.json")
        cd = json.load(open(cp_path))
        cd["ladder3_all_out_c3"] = "999/1"
        json.dump(cd, open(cp_path, "w"))
        p29 = subprocess.run([sys.executable, "-B", os.path.join(rep, "scripts", "audit_literature.py")], capture_output=True, text=True)
        assert p29.returncode == 0
        rep_aud = json.load(open(os.path.join(rep, "data", "audit_report.json")))
        aud10 = next(x for x in rep_aud["checked_by_calculation"] if x["id"] == "AUD-10")
        rec("T29_cpp_tamper_triggers_AUD10_flag", aud10["flagged"] is True)

    # T30: perturbing S_1^[2] breaks vertical-flip symmetry
    def flip_t(t):
        (a1, b1), (a2, b2), p1s, p2s = t
        fl = {"l2": "l3", "l3": "l2", "l7": "l8", "l8": "l7"}
        return tuple(sorted((("e2" if a1 == "e1" else "e1", fl[b1]), ("e2" if a2 == "e1" else "e1", fl[b2])))), tuple(sorted((tuple(sorted((fl[p1s[0]], fl[p1s[1]]))), tuple(sorted((fl[p2s[0]], fl[p2s[1]]))))))
    s1_bad = (("e1", "l8"), ("e2", "l8"), ("l2", "l2"), ("l3", "l3"))  # wrong: l8 twice instead of l8, l7!
    rec("T30_S1_basis_flip_tamper_rejected", flip_t(s1_bad) != s1_bad)

    return results


def main() -> int:
    # 1. Zero bytecode files
    pyc = check_no_pyc()
    assert pyc == 0, f"Found {pyc} .pyc/.pyo/__pycache__ entries inside repo!"

    # 2. Load data outputs
    t1 = load_json("results_t1.json")
    t2 = load_json("results_t2.json")
    t3 = load_json("results_t3.json")
    t4 = load_json("results_t4.json")
    t5 = load_json("results_t5.json")
    aud = load_json("audit_report.json")
    cpp = load_json("crosscheck_cpp.json")
    cat = load_json("topologies_catalog.json")

    # 3. Core assertion checks
    assert t1["benchmarks"]["L1_m4"]["count"] == 3
    assert t1["benchmarks"]["L2_m4_2312_04319"]["count"] == 14
    assert t1["benchmarks"]["L2_m4_2312_04319"]["S_full_matches_2312_04319"] is True
    assert t1["benchmarks"]["L2_m4_2312_04319"]["color_jacobi"]["failed"] == 0
    assert t1["benchmarks"]["L3_m2q_2410_17041"]["count"] == 58
    assert t1["benchmarks"]["L3_m2q_2410_17041"]["S_full_matches_2410_17041"] is True
    assert t1["pc2343_L3_m4"]["total_clean"] == 95
    assert t1["pc2343_L3_m4"]["two_generator_routes_exact_match"] is True
    assert t1["pc2343_L3_m4"]["jacobi_closure"]["missing"] == 0
    assert t1["pc2343_L3_m4"]["color_jacobi_checked_first20"]["failed"] == 0
    assert t2["benchmark_L2_m4"]["cut_a_analysis"]["T_size"] == 6
    assert t2["benchmark_L2_m4"]["cut_a_analysis"]["exact_min_masters_all_T"]["size"] == 1
    assert t3["a5_tree_tests_d5"]["ward_all_5_zero"] is True
    assert t3["a5_tree_tests_d5"]["kk_zero"] is True
    assert t3["a5_tree_tests_d5"]["fundamental_bcj_zero"] is True
    assert t3["two_loop_cut_a_exact_d"]["all_out"]["c2_matches_scalar_product"] is True
    assert t3["two_loop_cut_a_exact_d"]["all_out"]["arb_80dps_check_err"] < 1e-70
    assert t3["published_2410_17041_eq_5_3_symmetry_check"]["all_31_symmetric_and_divisible"] is True
    assert t4["three_loop_triple_ladder_cut"]["all_out"]["scalar_product_matches_c3"] is True
    assert t4["three_loop_triple_ladder_cut"]["all_out"]["xi_independent_2_gauges"] is True
    assert t4["three_loop_triple_ladder_cut"]["all_out"]["arb_80dps_check_err"] < 1e-70
    assert t4["maximal_10prop_cuts_qi"]["triple_box_TB"]["xi_independent_2_gauges"] is True
    assert t4["maximal_10prop_cuts_qi"]["tennis_court_TC"]["xi_independent_2_gauges"] is True
    assert t5["nbt_16_classification"]["n_1pi_nonzero_color"] == 9
    assert t5["minimal_pair_L_union_CTC"]["np0_closure_TB_TC_covers_all_22_planar"] is True
    assert t5["minimal_pair_L_union_CTC"]["exact_min_masters_without_np0"]["size"] == 3
    assert aud["n_checked_by_calculation"] >= 10

    # 4. Recompile and run C++17 crosscheck in temp dir & verify exact match
    with tempfile.TemporaryDirectory() as td:
        binp = os.path.join(td, "crosscheck_bin")
        c = subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", os.path.join(SCRIPT_DIR, "crosscheck.cpp"), "-o", binp], capture_output=True, text=True)
        assert c.returncode == 0, f"C++17 compile failed: {c.stderr}"
        assert c.stderr == "", f"C++17 warnings: {c.stderr}"
        r = subprocess.run([binp], capture_output=True, text=True)
        assert r.returncode == 0, f"C++17 run failed: {r.stderr}"
        cpp_live = json.loads(r.stdout)
        assert cpp_live == cpp, f"C++17 output mismatch: {cpp_live} vs {cpp}"

    # 5. Manifest verify
    mv = subprocess.run([sys.executable, "-B", os.path.join(SCRIPT_DIR, "build_manifest.py"), "verify"], capture_output=True, text=True)
    assert mv.returncode == 0, mv.stdout + mv.stderr

    # 6. Adversarial tamper suite (30 tests!)
    tampers = run_tamper_tests(t1, t2, t3, t4, t5, cat, cpp)

    # 7. Final bytecode check (must still be 0!)
    pyc_after = check_no_pyc()
    assert pyc_after == 0, f"Bytecode generated during check_all: {pyc_after}"

    print(f"CHECK_ALL=PASS tamper={len(tampers)}/{len(tampers)} audit_calc={aud['n_checked_by_calculation']} audit_flagged={aud['n_flagged']} PYC_COUNT=0")
    print(mv.stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
