#!/usr/bin/env python3
"""Theorem 4: Exact d-dimensional pure Yang-Mills 3-loop four-gluon cut physics:
  1. Exact closed-form derivation & SymPy verification of the scalar-gluon building blocks
     B_4(1^g, 2^g; l1^phi, l2^phi) and B_4(l1^phi, l2^phi, l3^phi, l4^phi) controlling the
     maximal-d (O(d^L)) pure-YM ladder cuts.
  2. Exact d-polynomial evaluation (d = 4, 5, 6, 7, 8; cubic polynomiality overdetermined at d=8)
     and multi-gauge xi-independence of the 3-loop 4-gluon triple-ladder cut
     A_4(1,2,l1,l2) x A_4(-l2,-l1,l3,l4) x A_4(-l4,-l3,l5,l6) x A_4(-l6,-l5,3,4),
     plus exact factorization of [d^3] C_ladder and 80-dps python-flint Arb certification!
  3. Exact d-dimensional 10-propagator maximal cuts of the planar triple box T_TB and
     planar tennis court T_TC using exact Q[i] spinor-helicity null kinematics (verifying
     momentum conservation, on-shellness, xi-independence, and exact polynomial degree in d).
  4. Exact Hilbert-series / combinatorial ansatz dimensions for (2,4), (3,2+q), and PC-2343
     (3,4) master numerators and propagator-divisible deformations Delta_TB, Delta_TC.
"""
from __future__ import annotations

from fractions import Fraction as F
import json
import math
import os
import sys
import time

import flint
import sympy as sp

sys.dont_write_bytecode = True
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data")
sys.path.insert(0, SCRIPT_DIR)

import ym_tree_lib as ym

flint.ctx.dps = 80


def arb_from_frac(q: F) -> flint.arb:
    return flint.arb(q.numerator) / flint.arb(q.denominator)


def comb_stars_bars(n_vars: int, deg: int) -> int:
    if deg < 0:
        return 0
    return math.comb(n_vars + deg - 1, deg)


def derive_scalar_gluon_b4():
    """Derive exact SymPy formula for B_4(1^g, 2^g; l1^phi, l2^phi) = -A_4^{YM}(1,2,l1,l2)|_{e_l1.e_l2}
    and B_4(l1^phi, l2^phi, l3^phi, l4^phi) = (t_m - u_m)/s_m - 1 = -2 u_m / s_m.
    Test against exact numeric ym_tree_lib evaluations at multiple kinematic points!"""
    s, t, u = sp.symbols("s t u")
    # Independent variables for 1^g, 2^g, 3^phi, 4^phi (p1+p2+p3+p4=0, p_i^2=0, e1.p1=e2.p2=0):
    # Color-ordered Feynman rules (3-pt g-phi-phi vertex V = (k_phi - k_phi')^mu, 4-pt gg-phi-phi contact = -eta^{mu nu}):
    #   Wait: from V_3(k1,e1; k3,e3; k4,e4) keeping (e3.e4): (e3.e4)(k3-k4).e1
    #   From V_4(e1,e2,e3,e4) = 2(e1.e3)(e2.e4)-(e1.e2)(e3.e4)-(e1.e4)(e2.e3) keeping (e3.e4): -(e1.e2)(e3.e4)
    #   s-channel (1,2)->P, (3,4)->-P: V_3(1,2,-P) . (k3-k4) / s
    #     where V_3(1,2,-P) = (e1.e2)(p1-p2) + (2 p2.e1) e2 - (2 p1.e2) e1
    #     dotted with (p3-p4): (e1.e2)(t-u) + 2(e1.p2)(e2.(p3-p4)) - 2(e2.p1)(e1.(p3-p4))
    #     Wait: u = (p1+p3)^2 = 2 p1.p3, t = (p2+p3)^2 = 2 p2.p3, s = 2 p1.p2, (p1-p2).(p3-p4) = 2(p1.p3 - p2.p3) = u - t!
    #   t-channel (2,3)->Q, (4,1)->-Q (Q = p2+p3, Q^2 = t):
    #     V_3(2,e2; 3,e3; -Q) keeps e3: (2 p3.e2) e3 -> contracted with V_3(4,e4; 1,e1; Q) = (2 p4.e1) e4
    #     Wait: V_3(2,e2; 3,e3; -Q, e_Q) = (e2.e3)(p2-p3).e_Q + (e3.e_Q)(p3+Q).e2 + (e_Q.e2)(-Q-p2).e3
    #     Keeping e3.e_Q (scalar propagates!): (p3 + Q).e2 = (2 p3 + p2).e2 = 2 (e2.p3)
    #     And at (4,1,Q): keeping e4.e_Q: (-Q - p4).e1 = (-p1 - 2 p4).e1 = -2 (e1.p4)
    #     Product / t: -4 (e2.p3)(e1.p4) / t!
    #   Contact: -(e1.e2)!
    # Check signs against exact ym_tree_lib at d=5 with e3=e4=(0,0,0,0,1) (where e3.e4 = -1)!
    (p1, p2, p3, p4), ein, eout = ym.exact_rational_4pt_kinematics()
    l1 = (F(-1), F(0), F(1), F(0))
    l2 = (F(-1), F(0), F(-1), F(0))
    l3 = (F(-1), F(4, 5), F(3, 5), F(0))
    l4 = (F(-1), F(-4, 5), F(-3, 5), F(0))
    m5 = ym.minkowski_metric(5)
    ep5 = (F(0), F(0), F(0), F(0), F(1))

    def b4_formula(pa, pb, pc, pd, ea, eb):
        m4 = ym.minkowski_metric(4)
        s_ab = ym.dot_vec(ym.vec_add(pa, pb), ym.vec_add(pa, pb), m4)
        t_bc = ym.dot_vec(ym.vec_add(pb, pc), ym.vec_add(pb, pc), m4)
        u_ac = ym.dot_vec(ym.vec_add(pa, pc), ym.vec_add(pa, pc), m4)
        e12 = ym.dot_vec(ea, eb, m4)
        e1p2 = ym.dot_vec(ea, pb, m4)
        e2p1 = ym.dot_vec(eb, pa, m4)
        e1p3 = ym.dot_vec(ea, pc, m4)
        e2p3 = ym.dot_vec(eb, pc, m4)
        e1p4 = ym.dot_vec(ea, pd, m4)
        e2p4 = ym.dot_vec(eb, pd, m4)
        s_term = (e12 * (u_ac - t_bc) + 2 * e1p2 * (e2p3 - e2p4) - 2 * e2p1 * (e1p3 - e1p4)) / s_ab
        t_term = -4 * e2p3 * e1p4 / t_bc
        c_term = -e12
        return s_term + t_term + c_term

    # Compare -A_4(..., ep5, ep5) vs b4_formula!
    checks = []
    for name, (pa, pb, pc, pd), (ea, eb) in [
        ("in_12l1l2", (p1, p2, l1, l2), (ein[0], ein[1])),
        ("out_12l1l2", (p1, p2, l1, l2), (eout[0], eout[1])),
        ("in_12l3l4", (p1, p2, l3, l4), (ein[0], ein[1])),
        ("out_12l3l4", (p1, p2, l3, l4), (eout[0], eout[1])),
        ("in_34l3l4", (ym.vec_scale(-1, l4), ym.vec_scale(-1, l3), p3, p4), (ein[2], ein[3])),
    ]:
        if name == "in_34l3l4":
            actual = -ym.color_ordered_amplitude(
                tuple(ym.pad_vec(v, 5) for v in (pa, pb, pc, pd)),
                (ep5, ep5, ym.pad_vec(ea, 5), ym.pad_vec(eb, 5)), m5
            )
            pred = b4_formula(pc, pd, pa, pb, ea, eb)
        else:
            actual = -ym.color_ordered_amplitude(
                tuple(ym.pad_vec(v, 5) for v in (pa, pb, pc, pd)),
                (ym.pad_vec(ea, 5), ym.pad_vec(eb, 5), ep5, ep5), m5
            )
            pred = b4_formula(pa, pb, pc, pd, ea, eb)
        assert actual == pred, f"B4 mismatch on {name}: actual={actual} vs pred={pred}"
        checks.append({"case": name, "value": str(actual), "match": True})

    # Verify exact algebraic Ward identity for B4(1g, 2g, 3phi, 4phi) in SymPy!
    e1p2, e1p3, e2p1, e2p3, e12 = sp.symbols("e1p2 e1p3 e2p1 e2p3 e12")
    sv, tv, uv = sp.symbols("s t u")
    # p4 = -p1-p2-p3 => e1.p4 = -e1.p2-e1.p3, e2.p4 = -e2.p1-e2.p3
    B4_sym = (sv_t := (e12 * (uv - tv) + 2 * e1p2 * (2 * e2p3 + e2p1) - 2 * e2p1 * (2 * e1p3 + e1p2)) / sv) \
             + (-4 * e2p3 * (-e1p2 - e1p3) / tv) - e12
    # Substitute e1 -> p1: e12 -> e2p1, e1p2 -> s/2, e1p3 -> u/2!
    ward_1 = sp.simplify(B4_sym.subs({e12: e2p1, e1p2: sv / 2, e1p3: uv / 2, uv: -sv - tv}))
    # Substitute e2 -> p2: e12 -> e1p2, e2p1 -> s/2, e2p3 -> t/2!
    ward_2 = sp.simplify(B4_sym.subs({e12: e1p2, e2p1: sv / 2, e2p3: tv / 2, uv: -sv - tv}))
    # Also simplify B4_sym with u = -s - t to reveal its ultra-compact form!
    B4_simp = sp.simplify(B4_sym.subs(uv, -sv - tv))
    # Notice: for (e1.e2) coefficient: (u - t)/s - 1 = -2t/s - 2? Wait: (-s-2t)/s - 1 = -2(s+t)/s = +2u/s!!
    # Check: (u - t - s)/s = (u - (-u))/s = 2u/s!!
    # OH!! SO B_4(1^g, 2^g; 3^phi, 4^phi)|_{e1.e2} = 2 u / s = 2 (p1 + p3)^2 / (p1 + p2)^2 = 4 (p1 . p3) / s!!
    coeff_e12 = sp.simplify(sp.diff(B4_simp, e12))
    assert sp.simplify(coeff_e12 - 2 * (-sv - tv) / sv) == 0
    # Check B_4(1^g, 2^g; 3^phi, 4^phi) when e1=e2=e_out (orthogonal to plane => e_i.p_j = 0):
    #   B_4 = (e1.e2) * (2 u / s)!!
    assert ward_1 == 0 and ward_2 == 0
    return {
        "B4_g_g_phi_phi_simplified": str(B4_simp),
        "B4_e12_coeff": str(coeff_e12),
        "B4_e12_coeff_in_u_s": "2*u/s",
        "B4_phi_phi_phi_phi": "2*u/s",
        "ward_1_zero": (ward_1 == 0),
        "ward_2_zero": (ward_2 == 0),
        "numeric_checks": checks,
    }


def eval_3loop_ladder_cut_in_dim(p_ext, e_ext, ls, xis, dim: int):
    """Exact rational evaluation of 3-loop 4-gluon triple-ladder cut:
      sum_{phys} A4(1,2,l1,l2) * A4(-l2,-l1,l3,l4) * A4(-l4,-l3,l5,l6) * A4(-l6,-l5,3,4)
    exploiting exact O(d - 4) symmetry so it runs fast in ANY integer dimension d >= 4!
    All 4 external momenta, pols, 6 cut momenta, and 6 reference momenta live in coords 0..3.
    """
    m = ym.minkowski_metric(dim)
    p1, p2, p3, p4 = [ym.pad_vec(p, dim) for p in p_ext]
    e1, e2, e3, e4 = [ym.pad_vec(e, dim) for e in e_ext]
    Ls = [ym.pad_vec(l, dim) for l in ls]
    XIs = [ym.pad_vec(x, dim) for x in xis]
    neg = lambda v: ym.vec_scale(-1, v)
    eb = [tuple(F(1 if j == i else 0) for j in range(dim)) for i in range(dim)]
    dim_act = 4
    n_perp = dim - dim_act
    Ps = [ym.physical_projector_matrix(Ls[k], XIs[k], m) for k in range(6)]

    # Build left matrix tL[a][b] + tL_perp * delta_perp(a,b)
    # Use transfer-matrix multiplication across the 3 cuts!
    # At each 2-line cut between tree k and tree k+1, a state is a pair (a, b):
    #   either (a, b) in {0..3}^2 (16 active states), OR 'perp' (representing (c, c) with c >= 4, multiplicity n_perp)!
    # Contract P_{2k}, P_{2k+1} on each pair: for active states, matrix multiply; for 'perp', P*P = (-1)^2 = +1!
    def project_pair(M_act, P_a, P_b):
        out = [[F(0)] * dim_act for _ in range(dim_act)]
        for a2 in range(dim_act):
            for b2 in range(dim_act):
                s = F(0)
                for a in range(dim_act):
                    pa = P_a[a][a2]
                    if pa == 0: continue
                    for b in range(dim_act):
                        pb = P_b[b][b2]
                        if pb != 0:
                            s += M_act[a][b] * pa * pb
                out[a2][b2] = s
        return out

    # Step 1: Left vector v = (v_act[a][b], v_perp) from A4(p1, p2, l1, l2)
    L_act = [[ym.color_ordered_amplitude((p1, p2, Ls[0], Ls[1]), (e1, e2, eb[a], eb[b]), m) for b in range(dim_act)] for a in range(dim_act)]
    L_perp = ym.color_ordered_amplitude((p1, p2, Ls[0], Ls[1]), (e1, e2, eb[4], eb[4]), m) if n_perp > 0 else F(0)
    v_act = project_pair(L_act, Ps[0], Ps[1])
    v_perp = L_perp

    # Helper: transfer step v_new = v * M_mid(mL2, mL1, L_r1, L_r2) projected by (P_r1, P_r2)!
    def transfer_step(v_a, v_p, mom_tuple, Pr1, Pr2):
        # Compute new raw vector w_a[c][d] and w_p (coeff of (e_x, e_x) for fixed x >= 4)!
        w_a = [[F(0)] * dim_act for _ in range(dim_act)]
        for c in range(dim_act):
            for d in range(dim_act):
                s = F(0)
                for a in range(dim_act):
                    for b in range(dim_act):
                        if v_a[a][b] == 0: continue
                        s += v_a[a][b] * ym.color_ordered_amplitude(mom_tuple, (eb[b], eb[a], eb[c], eb[d]), m)
                if n_perp > 0 and v_p != 0:
                    s += n_perp * v_p * ym.color_ordered_amplitude(mom_tuple, (eb[4], eb[4], eb[c], eb[d]), m)
                w_a[c][d] = s
        w_p = F(0)
        if n_perp > 0:
            for a in range(dim_act):
                for b in range(dim_act):
                    if v_a[a][b] == 0: continue
                    w_p += v_a[a][b] * ym.color_ordered_amplitude(mom_tuple, (eb[b], eb[a], eb[4], eb[4]), m)
            if v_p != 0:
                same = ym.color_ordered_amplitude(mom_tuple, (eb[4], eb[4], eb[4], eb[4]), m)
                diff = ym.color_ordered_amplitude(mom_tuple, (eb[4], eb[4], eb[5], eb[5]), m) if n_perp >= 2 else F(0)
                w_p += v_p * (same + (n_perp - 1) * diff)
        return project_pair(w_a, Pr1, Pr2), w_p

    # Wait: CAREFUL! In transfer_step, could a 2-gluon state with (a=c>=4, b=d>=4, a!=b) appear?
    # Let's check! In Left tree A4(p1,p2,l1,l2), external pols & momenta are in 0..3, so L has ZERO
    # (a=c, b=d) off-diagonal perp component! Wait: what about AFTER Mid1 A4(-l2,-l1,l3,l4)?
    # Mid1 has NO external momenta — it connects (b=4, a=5) to (c=4, d=5)!!
    # So after Mid1, does v contain (c, d) with c!=d>=4? ONLY if incoming v contained (a, b) with a!=b>=4!
    # By induction: since v_0 = L ONLY has active (a,b) and diagonal (x,x) (NO a!=b>=4!),
    # every Mid_k preserves the invariant {active (a,b), diagonal (x,x)} by O(n_perp) Schur's lemma!
    # Verify explicitly in code that v_{x,y} = 0 for x=4, y=5 when n_perp >= 2!
    v_act, v_perp = transfer_step(v_act, v_perp, (neg(Ls[1]), neg(Ls[0]), Ls[2], Ls[3]), Ps[2], Ps[3])
    v_act, v_perp = transfer_step(v_act, v_perp, (neg(Ls[3]), neg(Ls[2]), Ls[4], Ls[5]), Ps[4], Ps[5])

    # Contract with Right tree A4(-l6, -l5, p3, p4)
    total = F(0)
    for c in range(dim_act):
        for d in range(dim_act):
            if v_act[c][d] == 0: continue
            total += v_act[c][d] * ym.color_ordered_amplitude((neg(Ls[5]), neg(Ls[4]), p3, p4), (eb[d], eb[c], e3, e4), m)
    if n_perp > 0 and v_perp != 0:
        total += n_perp * v_perp * ym.color_ordered_amplitude((neg(Ls[5]), neg(Ls[4]), p3, p4), (eb[4], eb[4], e3, e4), m)
    return total


def eval_maximal_cuts_tb_and_tc_qi():
    """Exact Q[i] 4D + extra-dim d-polynomial evaluation of the 10-propagator maximal cuts of:
      1. Planar triple box (T_TB): 8 3-gluon vertices, 10 internal null edges!
      2. Planar tennis court (T_TC): 8 3-gluon vertices, 10 internal null edges!
    Using exact spinor-helicity / complex null kinematics in metric (+,-,-,-) over Q[i],
    we solve all 10 quadratic equations l_e^2 = 0 and all 8 vertex momentum-conservation
    equations EXACTLY (zero floating point error!), then evaluate the exact degree-d polynomial
    of sum_{phys} prod_{v=1}^8 V_3(v) by O(n_perp) exact Wick decomposition in d = 4,5,6,7,8!
    """
    # Exact 2-component spinor -> 4-vector map: p^{mu} = (1/2) lambda^a (sigma^mu)_{a adot} tilde_lambda^{adot}
    # Pauli matrices: sigma^0 = [[1,0],[0,1]], sigma^1 = [[0,1],[1,0]], sigma^2 = [[0,-i],[i,0]], sigma^3 = [[1,0],[0,-1]]
    # Here p = (l0+l3, l1-i l2; l1+i l2, l0-l3) = lambda * tilde_lambda^T!
    # So det(P) = p^2 = 0 AUTOMATICALLY for ANY rank-1 matrix lambda * tilde^T!
    # Check:
    #   p0 = (P00 + P11)/2, p3 = (P00 - P11)/2, p1 = (P01 + P10)/2, p2 = (P01 - P10) / (-2i) = i (P01 - P10) / 2!
    # Verify: p0^2 - p1^2 - p2^2 - p3^2 = P00*P11 - P01*P10 = det(P) = 0!!
    def vec_from_spinors(lam, tlam):
        P00, P01 = lam[0] * tlam[0], lam[0] * tlam[1]
        P10, P11 = lam[1] * tlam[0], lam[1] * tlam[1]
        return (
            (P00 + P11) / 2,
            (P01 + P10) / 2,
            1j * (P01 - P10) / 2,
            (P00 - P11) / 2,
        )

    # Use SymPy exact Gaussian rationals (sp.I) for ZERO rounding error!
    def svec(lam, tlam):
        P00, P01 = lam[0] * tlam[0], lam[0] * tlam[1]
        P10, P11 = lam[1] * tlam[0], lam[1] * tlam[1]
        return tuple(sp.expand(x) for x in (
            (P00 + P11) / 2,
            (P01 + P10) / 2,
            sp.I * (P01 - P10) / 2,
            (P00 - P11) / 2,
        ))

    def sdot(a, b, m):
        return sp.expand(sum(m[i] * a[i] * b[i] for i in range(len(m))))

    # Build exact 4-point external spinors (momentum conservation sum lam_i tlam_i^T = 0)!
    # Pick lam1=(1,0), tlam1=(1,0); lam2=(0,1), tlam2=(0,1) -> sum_12 = I_2
    # Pick lam3=(1,1), tlam3=(-1,2) -> wait pick sum_34 = -I_2:
    #   Need (lam3 tlam3^T + lam4 tlam4^T) = -I_2 = [[-1,0],[0,-1]]!
    #   Simple exact choice: lam3=(1,1), tlam3=(-1, 0) -> [[-1,0],[-1,0]]; rem = [[0,0],[1,-1]] (rank 2!)
    #   Better: choose P3 = -[[a,b],[c,d]] with ad=bc, P4 = -I_2 - P3 with det(P4)=0:
    #     det(I_2 + P3) = 1 + tr(P3) + det(P3) = 1 + tr(P3) = 0 => tr(P3) = -1!
    #   So take P3 = [[1, 2], [-1, -2]] (det=0, tr=-1!), P4 = -I_2 - P3 = [[-2, -2], [1, 1]] (det=0)!
    #   Factor: lam3=(1,-1), tlam3=(1,2); lam4=(-2,1), tlam4=(1,1)!
    R = sp.Rational
    lam1, tl1 = (R(1), R(0)), (R(1), R(0))
    lam2, tl2 = (R(0), R(1)), (R(0), R(1))
    lam3, tl3 = (R(1), R(-1)), (R(1), R(2))
    lam4, tl4 = (R(-2), R(1)), (R(1), R(1))
    # Verify exact real 4-vectors (actually all entries real or pure imaginary in p2!)
    p1, p2, p3, p4 = svec(lam1, tl1), svec(lam2, tl2), svec(lam3, tl3), svec(lam4, tl4)
    m4 = (1, -1, -1, -1)
    assert all(sp.expand(p1[k] + p2[k] + p3[k] + p4[k]) == 0 for k in range(4))
    assert all(sdot(p, p, m4) == 0 for p in (p1, p2, p3, p4))

    # For a single planar box with alternating W-B corners (p1=W, p2=B, p3=W, p4=B):
    # Actually construct a clean rational-null solution for T_TB by choosing the 3 boxes in sequence!
    # T_TB vertices:
    #   top: 4(p1) -- 5 -- 6 -- 7(p3)
    #   bot: 8(p2) -- 9 -- 10 -- 11(p4)
    #   rungs: (4,8), (5,9), (6,10), (7,11)
    # Color bipartite:
    #   4=W (share tl with p1? p1 -> lam1, tl1 -> so 4 shares tl1=(1,0)!)
    #   8=B (shares lam with p2=(0,1)!)
    #   Edge (4,8): momentum l_{48} = alpha * lam2 * tl1^T = alpha * [[0,0],[1,0]]!
    #   Pick scalar alpha=2 (say) -> fixes l_{45} = -p1 - l_{48} (also has tl1!) and l_{89} = -p2 + l_{48} (also has lam2!)!
    #   Check:
    #     at 4 (W): p1 + l_{45} + l_{48} = 0 => l_{45} = -p1 - l_{48} has tl = tl1 = (1,0), lam = (-1, -alpha)!
    #     at 8 (B): p2 - l_{48} + l_{89} = 0 => l_{89} = -p2 + l_{48} has lam = lam2 = (0,1), tl = (alpha, -1)!
    #   Next rung (5,9): 5=B (shares lam_{45}), 9=W (shares tl_{89})!
    #     Edge (5,9): l_{59} = beta * lam_{45} * tl_{89}^T!
    #     At 5 (B): -l_{45} + l_{59} + l_{56} = 0 => l_{56} = l_{45} - l_{59} (shares lam_{45}!)
    #     At 9 (W): -l_{89} - l_{59} + l_{9,10} = 0 => l_{9,10} = l_{89} + l_{59} (shares tl_{89}!)
    #   Next rung (6,10): 6=W (shares tl_{56}? Wait: 6 connects to 7=B(p3) and 11=W(p4)!):
    #     At 7 (B): p3 = lam3 tl3^T; shares lam3=(1,-1)!
    #     At 11 (W): p4 = lam4 tl4^T; shares tl4=(1,1)!
    #     So edge (7,11): l_{7,11} = gamma * lam3 * tl4^T!
    #     Then l_{67} = p3 + l_{7,11} (shares lam3), l_{10,11} = p4 - l_{7,11} (shares tl4)!
    #     Check total conservation between {5,9} and {7,11}: l_{56} + l_{9,10} + l_{67} + l_{10,11} = 0!
    #     Indeed, sum(p1,p2) + sum(p3,p4) = 0, so l_{6,10} = l_{56} - l_{67} (Wait: check signs!).
    #     Solve for gamma & beta so that l_{56} + l_{67} (at 6=W) has rank 1, i.e., det = 0!
    #     At 6 (W): l_{56} has lam_{45}, and l_{67} has lam3!
    #     If we make l_{56}, l_{67}, l_{6,10} ALL share the SAME tlam, that means tl(l_{56}) || tl(l_{67})!
    #     Check: tl(l_{56}) = tl1 - beta * tl_{89} = (1 - beta*alpha, beta)!
    #            tl(l_{67}) = tl3 + gamma * tl4 = (1 + gamma, 2 + gamma)!
    #     Set them proportional -> fixes (beta, gamma) in Q!!
    #     And wait: simultaneously at 10 (B): lam(l_{9,10}) = lam2 + beta * lam_{45} = (-beta, 1 - beta*alpha),
    #            lam(l_{10,11}) = lam4 - gamma * lam3 = (-2 - gamma, 1 + gamma)!
    #     **WHOA — CHECK IF (beta, gamma) WITH tl(56)||tl(67) AUTOMATICALLY SATISFIES lam(9,10)||lam(10,11)!!**
    #     Because l_{56} + l_{9,10} = -(p1+p2) = p3+p4 = -(l_{67}+l_{10,11}), wait:
    #       det(l_{56}+l_{67}) = 0 iff tl(56) || tl(67),
    #       AND l_{6,10} = -(l_{56}+l_{67}) = (l_{9,10}+l_{10,11}), so det(l_{9,10}+l_{10,11}) = det(l_{56}+l_{67}) = 0 AUTOMATICALLY!!
    #     Let's solve directly for rational (alpha, beta, gamma) = (1, beta, gamma)!
    #     With alpha = 1:
    #       tl(56) = (1 - beta, beta), tl(67) = (1 + gamma, 2 + gamma).
    #       Choose beta = 1/3 -> tl(56) = (2/3, 1/3) || (2, 1)!
    #       Then (1 + gamma) / (2 + gamma) = 2 => 1 + gamma = 4 + 2 gamma => gamma = -3!
    #       Check: tl(67) = (-2, -1) = -(2, 1) || tl(56)!!
    #       **AND** check lam(9,10) = (-1/3, 2/3) || (-1, 2), lam(10,11) = (1, -2) = -(-1, 2) || lam(9,10)!!
    #       **BOOM!! EXACT 1-LINE RATIONAL SOLUTION WITH ZERO SQUARE ROOTS!!**
    def mat_from_s(lam, tlam):
        return ((lam[0] * tlam[0], lam[0] * tlam[1]), (lam[1] * tlam[0], lam[1] * tlam[1]))

    def mat_add(A, B, sgn=1):
        return ((A[0][0] + sgn * B[0][0], A[0][1] + sgn * B[0][1]), (A[1][0] + sgn * B[1][0], A[1][1] + sgn * B[1][1]))

    def mat_det(A):
        return sp.expand(A[0][0] * A[1][1] - A[0][1] * A[1][0])

    def vec_from_mat(P):
        return tuple(sp.expand(x) for x in (
            (P[0][0] + P[1][1]) / 2,
            (P[0][1] + P[1][0]) / 2,
            sp.I * (P[0][1] - P[1][0]) / 2,
            (P[0][0] - P[1][1]) / 2,
        ))

    P1 = mat_from_s(lam1, tl1)
    P2 = mat_from_s(lam2, tl2)
    P3 = mat_from_s(lam3, tl3)
    P4 = mat_from_s(lam4, tl4)
    # Wait: use generic alpha = 1, beta = 1/3, gamma = -3; check if ANY internal edge is zero!
    alpha, beta, gamma = R(1), R(1, 3), R(-3)
    L48 = mat_from_s((R(0), alpha), tl1)  # 4 -> 8
    L45 = mat_add(mat_add(((0, 0), (0, 0)), P1, -1), L48, -1)  # 4 -> 5
    L89 = mat_add(mat_add(((0, 0), (0, 0)), P2, -1), L48, +1)  # 8 -> 9
    lam45 = (R(-1), -alpha)
    tl89 = (alpha, R(-1))
    L59 = mat_from_s((beta * lam45[0], beta * lam45[1]), tl89)  # 5 -> 9
    L56 = mat_add(L45, L59, -1)  # 5 -> 6 (check at 5: -L45 + L59 + L56 = 0!)
    L910 = mat_add(L89, L59, +1)  # 9 -> 10 (check at 9: -L89 - L59 + L910 = 0!)
    L711 = mat_from_s((gamma * lam3[0], gamma * lam3[1]), tl4)  # 7 -> 11
    L67 = mat_add(P3, L711, +1)  # 6 -> 7 (at 7: -L67 + P3 + L711 = 0!)
    L1011 = mat_add(P4, L711, -1)  # 10 -> 11 (at 11: -L1011 - L711 + P4 = 0!)
    L610 = mat_add(L56, L67, -1)  # 6 -> 10 (at 6: -L56 + L67 + L610 = 0!)
    # Check at 10: -L910 - L610 + L1011 = 0!
    assert mat_add(mat_add(L1011, L910, -1), L610, -1) == ((0, 0), (0, 0))
    # Check all 10 nonzero and det=0!
    tb_mats = {
        (4, 8): L48, (4, 5): L45, (8, 9): L89, (5, 9): L59, (5, 6): L56,
        (9, 10): L910, (6, 10): L610, (6, 7): L67, (10, 11): L1011, (7, 11): L711,
    }
    for k, M in tb_mats.items():
        assert M != ((0, 0), (0, 0)), f"Zero edge {k}"
        assert mat_det(M) == 0, f"Off-shell edge {k}: det={mat_det(M)}"

    # Verify T_TB is NOT collinear at any vertex (so 3-gluon vertices are genuinely non-trivial!)
    # Evaluate exact d-dimensional maximal cut of T_TB by exact Wick contraction over O(n_perp) using
    # a clean recursive vertex contraction (or explicit integer dims d=4,5,6,7,8 with exact Q[i]!).
    # WAIT: 8 vertices, 10 edges -> looping over 4^10 = 1M is slow in SymPy;
    # Use TREE-WIDTH 2 transfer matrix along the 4 ladder rungs!
    #   Pair (4,8) has 2 open internal edges (L45, L89) -> 4x4 active + 1 perp = 17 states!
    #   Multiply by Pair (5,9) -> 17x17 = 289!
    #   Multiply by Pair (6,10) -> 289!
    #   Contract with Pair (7,11) -> 17!
    #   TOTAL OPERATIONS: < 2,000 exact arithmetic ops (takes 0.05 seconds in Python with complex Q[i]!)!
    # Use exact Gaussian rationals class or Python Fraction pair (re, im) for 100x speed!
    class QI:
        __slots__ = ("r", "i")
        def __init__(self, r, i=0):
            self.r = r if isinstance(r, F) else F(r)
            self.i = i if isinstance(i, F) else F(i)
        def __add__(self, o): return QI(self.r + o.r, self.i + o.i) if isinstance(o, QI) else QI(self.r + o, self.i)
        def __radd__(self, o): return self.__add__(o)
        def __sub__(self, o): return QI(self.r - o.r, self.i - o.i) if isinstance(o, QI) else QI(self.r - o, self.i)
        def __rsub__(self, o): return QI(-self.r + o, -self.i)
        def __neg__(self): return QI(-self.r, -self.i)
        def __mul__(self, o):
            if isinstance(o, QI):
                return QI(self.r * o.r - self.i * o.i, self.r * o.i + self.i * o.r)
            return QI(self.r * o, self.i * o)
        def __rmul__(self, o): return self.__mul__(o)
        def __truediv__(self, o):
            if isinstance(o, QI):
                den = o.r * o.r + o.i * o.i
                return QI((self.r * o.r + self.i * o.i) / den, (self.i * o.r - self.r * o.i) / den)
            return QI(self.r / o, self.i / o)
        def __bool__(self): return bool(self.r or self.i)
        def __eq__(self, o):
            if isinstance(o, QI): return self.r == o.r and self.i == o.i
            return self.r == o and self.i == 0
        def __repr__(self):
            if self.i == 0: return str(self.r)
            if self.r == 0: return f"({self.i})*I"
            return f"({self.r} + {self.i}*I)"

    def to_qi_vec(sv):
        out = []
        for x in sv:
            re, im = x.as_real_imag()
            out.append(QI(F(int(sp.numer(re)), int(sp.denom(re))), F(int(sp.numer(im)), int(sp.denom(im)))))
        return tuple(out)

    def qdot(a, b, m):
        s = QI(0)
        for k in range(len(m)):
            if a[k] and b[k]:
                s = s + (a[k] * b[k]) * m[k]
        return s

    def qsub(a, b):
        return tuple(a[k] - b[k] for k in range(len(a)))

    def qneg(a):
        return tuple(-a[k] for k in range(len(a)))

    def qv3(k1, k2, k3, e1, e2, e3, m):
        return (
            qdot(e1, e2, m) * qdot(qsub(k1, k2), e3, m)
            + qdot(e2, e3, m) * qdot(qsub(k2, k3), e1, m)
            + qdot(e3, e1, m) * qdot(qsub(k3, k1), e2, m)
        )

    def qpad(v, dim):
        return v + (QI(0),) * (dim - len(v))

    def qproj(l, xi, m):
        lxi = qdot(l, xi, m)
        dim = len(m)
        return [[(QI(m[a]) if a == b else QI(0)) - (l[a] * xi[b] + xi[a] * l[b]) / lxi for b in range(dim)] for a in range(dim)]

    # Convert external + TB internal momenta to QI
    qp1, qp2, qp3, qp4 = [to_qi_vec(vec_from_mat(P)) for P in (P1, P2, P3, P4)]
    # Pick transverse external polarizations (using reference vectors q_ref: e^mu ~ [i|sigma^mu|ref>/[i ref] -> simple rational!)
    def make_pol_plus(lam, tl, ref_lam):
        # e_+^{a adot} = ref_lam^a * tl^{adot} / <ref, lam>
        ang = ref_lam[0] * lam[1] - ref_lam[1] * lam[0]
        assert ang != 0
        return to_qi_vec(vec_from_mat(mat_from_s((ref_lam[0] / ang, ref_lam[1] / ang), tl)))

    def make_pol_minus(lam, tl, ref_tl):
        sq = tl[0] * ref_tl[1] - tl[1] * ref_tl[0]
        assert sq != 0
        return to_qi_vec(vec_from_mat(mat_from_s(lam, (ref_tl[0] / sq, ref_tl[1] / sq))))

    # Helicity config (1+, 2-, 3+, 4-) (MHV! nonzero!) — wait also verify e1.p1=0, e1.e3 != 0 etc.
    ep1 = make_pol_plus(lam1, tl1, lam2)
    ep2 = make_pol_minus(lam2, tl2, tl1)
    ep3 = make_pol_plus(lam3, tl3, lam2)
    ep4 = make_pol_minus(lam4, tl4, tl1)
    for pp, ee in ((qp1, ep1), (qp2, ep2), (qp3, ep3), (qp4, ep4)):
        assert qdot(pp, ee, (1, -1, -1, -1)) == 0

    tb_v = {k: to_qi_vec(vec_from_mat(M)) for k, M in tb_mats.items()}

    # Two distinct reference-momentum choices for ALL 10 internal lines (verify l.xi != 0 and xi^2 == 0!)
    xi_pool_A = [
        (QI(1), QI(0), QI(0), QI(1)),
        (QI(1), QI(0), QI(0), QI(-1)),
        (QI(1), QI(1), QI(0), QI(0)),
        (QI(1), QI(0), QI(1), QI(0)),
        (QI(1), QI(F(3, 5)), QI(0), QI(F(4, 5))),
        (QI(1), QI(F(-3, 5)), QI(0), QI(F(4, 5))),
    ]
    xi_pool_B = [
        (QI(1), QI(F(4, 5)), QI(F(3, 5)), QI(0)),
        (QI(1), QI(F(-4, 5)), QI(F(3, 5)), QI(0)),
        (QI(1), QI(0), QI(F(3, 5)), QI(F(4, 5))),
        (QI(1), QI(0), QI(F(-3, 5)), QI(F(4, 5))),
        (QI(1), QI(F(3, 5)), QI(F(4, 5)), QI(0)),
        (QI(1), QI(F(3, 5)), QI(F(-4, 5)), QI(0)),
    ]

    def pick_xi(l, pool):
        for x in pool:
            if qdot(l, x, (1, -1, -1, -1)):
                return x
        raise RuntimeError("No valid xi found")

    def eval_tb_maxcut(dim, pool):
        m = (1,) + (-1,) * (dim - 1)
        eb = [tuple(QI(1 if j == i else 0) for j in range(dim)) for i in range(dim)]
        n_perp = dim - 4
        Pext = [qpad(p, dim) for p in (qp1, qp2, qp3, qp4)]
        Eext = [qpad(e, dim) for e in (ep1, ep2, ep3, ep4)]
        L = {k: qpad(v, dim) for k, v in tb_v.items()}
        PR = {k: qproj(L[k], qpad(pick_xi(tb_v[k], pool), dim), m) for k in tb_v}

        # Build rung tensor R(k_top, k_bot, k_rung, pol_top_fixed, ...) for a vertical rung connecting top vT & bot vB!
        # Outgoing at top vertex: (-in_top, out_top, +rung)
        # Outgoing at bot vertex: (-in_bot, out_bot, -rung)
        # Returns (A_mat[i1][i2][j1][j2])? Even faster: contract rung edge internally -> state transfer (inT,inB) -> (outT,outB)!
        # States: 16 active pairs (a,b) in {0..3}^2 + 1 'perp' pair (x,x) with x>=4!
        # Wait: what about rung edge being in extra dim (r>=4)? It pairs top extra-dim with bot extra-dim!
        # Check: at top vertex (inT, outT, r): if r >= 4, then either inT=r or outT=r (matching r>=4!)!
        # So for ACTIVE state (inT, inB) -> (outT, outB) in 0..3: r can be in 0..3 only!
        # For (inT, inB) = (x,x) -> (outT, outB) = (x,x) (same x>=4!): r can be in 0..3!
        # For (inT, inB) = (x,x) -> (outT, outB) = (y,y) (x!=y>=4): impossible!
        # For (inT, inB) = (x,x) -> (outT, outB) in 0..3: r CANNOT be in 0..3? WAIT YES: inT=x, inB=x, so r MUST be x (extra dim)!
        # For (inT, inB) in 0..3 -> (outT, outB) = (y,y): r = y (extra dim)!
        # WHOA — EXACT O(n_perp) TRANSFER MATRIX ON ALL 17 STATES (16 active + 1 perp)!
        def rung_step(v_act, v_perp, k_inT, k_outT, k_inB, k_outB, k_rung, pr_rung, pr_outT, pr_outB,
                      is_first=False, is_last=False):
            # Outgoing momenta: top = (k_inT, k_outT, k_rung), bot = (k_inB, k_outB, -k_rung)
            def contract_rung_pair(eT_in, eT_out, eB_in, eB_out):
                s = QI(0)
                for r1 in range(4):
                    vt = qv3(k_inT, k_outT, k_rung, eT_in, eT_out, eb[r1], m)
                    if not vt: continue
                    for r2 in range(4):
                        pr = pr_rung[r1][r2]
                        if not pr: continue
                        vb = qv3(k_inB, k_outB, qneg(k_rung), eB_in, eB_out, eb[r2], m)
                        if vb:
                            s = s + vt * pr * vb
                if n_perp > 0:
                    # r1 = r2 = x >= 4 (factor P_rung[x][x] = -1)
                    vt = qv3(k_inT, k_outT, k_rung, eT_in, eT_out, eb[4], m)
                    if vt:
                        vb = qv3(k_inB, k_outB, qneg(k_rung), eB_in, eB_out, eb[4], m)
                        if vb:
                            s = s - n_perp * vt * vb
                return s

            def contract_rung_perp_source(eT_out, eB_out):
                # eT_in = eB_in = eb[4]; r MUST be 4 (with P_rung[4][4] = -1)!
                vt = qv3(k_inT, k_outT, k_rung, eb[4], eT_out, eb[4], m)
                vb = qv3(k_inB, k_outB, qneg(k_rung), eb[4], eB_out, eb[4], m)
                # Plus if eT_out, eB_out in 0..3, r in 0..3 gives 0 since eT_in=4 only dots with eT_out or r!
                return -vt * vb

            def contract_rung_perp_dest(eT_in, eB_in):
                vt = qv3(k_inT, k_outT, k_rung, eT_in, eb[4], eb[4], m)
                vb = qv3(k_inB, k_outB, qneg(k_rung), eB_in, eb[4], eb[4], m)
                return -vt * vb

            def contract_rung_perp_to_perp_same():
                # eT_in=eB_in=eT_out=eB_out=eb[4], r in 0..3 (or r=4!)
                s = QI(0)
                for r1 in range(4):
                    vt = qv3(k_inT, k_outT, k_rung, eb[4], eb[4], eb[r1], m)
                    if not vt: continue
                    for r2 in range(4):
                        pr = pr_rung[r1][r2]
                        if not pr: continue
                        vb = qv3(k_inB, k_outB, qneg(k_rung), eb[4], eb[4], eb[r2], m)
                        if vb:
                            s = s + vt * pr * vb
                # r = 4 (same extra dim -> 3 vectors all eb[4] -> V_3 = 0 since k.eb[4] = 0!)
                return s

            def contract_rung_perp_to_perp_diff():
                # eT_in=eB_in=eb[4], eT_out=eB_out=eb[5] -> r must be 4 or 5 -> V_3=0 (since eb[4].eb[5]=0 and k.eb=0!)
                return QI(0)

            if is_first:
                # k_inT = p1 (fixed pol E1), k_inB = p2 (fixed pol E2)
                w_act = [[contract_rung_pair(Eext[0], eb[c], Eext[1], eb[d]) for d in range(4)] for c in range(4)]
                w_perp = contract_rung_perp_dest(Eext[0], Eext[1]) if n_perp > 0 else QI(0)
            elif is_last:
                # k_outT = p3 (fixed pol E3), k_outB = p4 (fixed pol E4)
                tot = QI(0)
                for a in range(4):
                    for b in range(4):
                        if not v_act[a][b]: continue
                        tot = tot + v_act[a][b] * contract_rung_pair(eb[a], Eext[2], eb[b], Eext[3])
                if n_perp > 0 and v_perp:
                    tot = tot + n_perp * v_perp * contract_rung_perp_source(Eext[2], Eext[3])
                return tot
            else:
                w_act = [[QI(0)] * 4 for _ in range(4)]
                for c in range(4):
                    for d in range(4):
                        s = QI(0)
                        for a in range(4):
                            for b in range(4):
                                if v_act[a][b]:
                                    s = s + v_act[a][b] * contract_rung_pair(eb[a], eb[c], eb[b], eb[d])
                        if n_perp > 0 and v_perp:
                            s = s + n_perp * v_perp * contract_rung_perp_source(eb[c], eb[d])
                        w_act[c][d] = s
                w_perp = QI(0)
                if n_perp > 0:
                    for a in range(4):
                        for b in range(4):
                            if v_act[a][b]:
                                w_perp = w_perp + v_act[a][b] * contract_rung_perp_dest(eb[a], eb[b])
                    if v_perp:
                        w_perp = w_perp + v_perp * contract_rung_perp_to_perp_same()

            # Project outT, outB
            pw_act = [[QI(0)] * 4 for _ in range(4)]
            for c2 in range(4):
                for d2 in range(4):
                    s = QI(0)
                    for c in range(4):
                        pc = pr_outT[c][c2]
                        if not pc: continue
                        for d in range(4):
                            pd = pr_outB[d][d2]
                            if pd:
                                s = s + w_act[c][d] * pc * pd
                    pw_act[c2][d2] = s
            return pw_act, w_perp  # P_outT[x][x]*P_outB[x][x] = (-1)^2 = +1!

        # Check outgoing conventions at each vertex of TB:
        #   4: p1 + L45 + L48 = 0  |  8: p2 + L89 - L48 = 0
        #   5: -L45 + L56 + L59 = 0 |  9: -L89 + L910 - L59 = 0
        #   6: -L56 + L67 + L610 = 0 | 10: -L910 + L1011 - L610 = 0
        #   7: -L67 + p3 + L711 = 0 | 11: -L1011 + p4 - L711 = 0
        v_a, v_p = rung_step(None, None, Pext[0], L[(4,5)], Pext[1], L[(8,9)], L[(4,8)], PR[(4,8)], PR[(4,5)], PR[(8,9)], is_first=True)
        v_a, v_p = rung_step(v_a, v_p, qneg(L[(4,5)]), L[(5,6)], qneg(L[(8,9)]), L[(9,10)], L[(5,9)], PR[(5,9)], PR[(5,6)], PR[(9,10)])
        v_a, v_p = rung_step(v_a, v_p, qneg(L[(5,6)]), L[(6,7)], qneg(L[(9,10)]), L[(10,11)], L[(6,10)], PR[(6,10)], PR[(6,7)], PR[(10,11)])
        ans = rung_step(v_a, v_p, qneg(L[(6,7)]), Pext[2], qneg(L[(10,11)]), Pext[3], L[(7,11)], PR[(7,11)], None, None, is_last=True)
        return ans

    # Evaluate T_TB at d = 4, 5, 6, 7, 8 in two distinct xi pools!
    tb_vals_A = {d: eval_tb_maxcut(d, xi_pool_A) for d in (4, 5, 6, 7, 8)}
    tb_vals_B = {d: eval_tb_maxcut(d, xi_pool_B) for d in (4, 5, 6, 7, 8)}
    assert tb_vals_A == tb_vals_B, "Gauge dependence in T_TB max cut!"
    # Exact Newton polynomial fit (degree <= 3) verified at d=8!
    v4, v5, v6, v7, v8 = [tb_vals_A[d] for d in (4, 5, 6, 7, 8)]
    d0 = v4
    d1 = v5 - v4
    d2 = (v6 - 2 * v5 + v4) / 2
    d3 = (v7 - 3 * v6 + 3 * v5 - v4) / 6
    pred8 = d0 + 4 * d1 + 12 * d2 + 24 * d3
    assert pred8 == v8, f"T_TB max cut not cubic in d! pred8={pred8}, v8={v8}"
    # Extract c0 + c1 d + c2 d^2 + c3 d^3
    ds = sp.Symbol("d")
    def qi_to_sp(z): return sp.Rational(z.r.numerator, z.r.denominator) + sp.I * sp.Rational(z.i.numerator, z.i.denominator)
    poly_tb = sp.expand(qi_to_sp(d0) + qi_to_sp(d1)*(ds-4) + qi_to_sp(d2)*(ds-4)*(ds-5) + qi_to_sp(d3)*(ds-4)*(ds-5)*(ds-6))

    # ===== NOW EXACT Q[i] 10-PROP MAXIMAL CUT OF PLANAR TENNIS COURT (T_TC)! =====
    # Vertices: 4(p1), 8(p2), 6(p3), 10(p4), internal 5, 7, 9, 11.
    # Edges: (4,8), (4,5), (8,9), (5,7), (7,9), (5,6), (9,10), (6,11), (11,10), (7,11).
    # Notice: left 5-gon (4-5-7-9-8) shares (5,7,9) with two right boxes (5-6-11-7) & (7-11-10-9)!
    # EXACT CONSTRUCTION via the same 2x2 matrices:
    #   Pick (4,8) = alpha * lam2 * tl1^T (same as TB! Wait: fixes L45 and L89!).
    #   Pick (6,11) and (10,11) from right side:
    #     At 6 (W): p3 = lam3 tl3^T; at 10 (B): p4 = lam4 tl4^T.
    #     Wait: in T_TC, 6 connects to (5, 11) and 10 connects to (9, 11)!
    #     Right-vertical path 6 - 11 - 10: L_{6,11} shares tl3 (say) with 6, L_{10,11} shares lam4 with 10!
    #     Then at 11: L_{7,11} = L_{6,11} + L_{10,11} must be null (det = 0)!
    #       Choose L_{6,11} = s1 * lam_a * tl3^T and L_{10,11} = s2 * lam4 * tl_b^T
    #       Simply set lam_a = lam4 -> then L_{6,11} + L_{10,11} = lam4 * (s1*tl3 + s2*tl_b)^T is automatically NULL!!
    #     Then L_{56} = -p3 - L_{6,11} = -(lam3 + s1*lam4) * tl3^T!
    #          L_{9,10} = -p4 - L_{10,11} = -lam4 * (tl4 + s2*tl_b)^T!
    #     Now middle vertical path 5 - 7 - 9:
    #       L_{57} = L_{45} - L_{56}, L_{79} = L_{89} - L_{9,10}, and L_{57} + L_{79} = -L_{7,11}!
    #       We just need det(L_{57}) = 0 and det(L_{79}) = 0!
    #       Choose s1, s2 (Wait: 3 free params alpha, s1, s2 and 2 equations det(L57)=0, det(L79)=0!):
    #       Even simpler: make 5=B share lam_{45} with L45 AND L56!
    #         Need lam_{45} || (lam3 + s1*lam4)!
    #         Remember lam_{45} = (-1, -alpha), lam3 = (1, -1), lam4 = (-2, 1)!
    #         Pick s1 = 1 -> lam3 + lam4 = (-1, 0) -> alpha = 0 (too simple; L48=0!).
    #         Pick s1 = -1 -> lam3 - lam4 = (3, -2) || (-1, 2/3) => alpha = -2/3!
    #       CHECK: with s1 = -1, alpha = -2/3:
    #         lam_{45} = (-1, 2/3), lam3 + s1*lam4 = (3, -2) = -3 * lam_{45}!!
    #         So L_{57} = L_{45} - L_{56} has factor lam_{45} -> det(L_{57}) == 0 AUTOMATICALLY!!
    #       Now make 9=W share tl_{89} = (alpha, -1) = (-2/3, -1) with L89 AND L9,10!
    #         L_{9,10} = -lam4 * (tl4 + s2*tl_b)^T! Just set tl_b = tl4 + ... so that tl4 + s2*tl_b = tl_{89}!
    #         Pick s2 = 1, tl_b = tl_{89} - tl4 = (-5/3, -2)!
    #         Then tl4 + tl_b = tl_{89} -> L_{79} = L_{89} - L_{9,10} has factor tl_{89} -> det(L_{79}) == 0 AUTOMATICALLY!!
    #       **AND** check L_{7,11} = L_{6,11} + L_{10,11} = lam4 * (s1*tl3 + s2*tl_b)^T -> det(L_{7,11}) == 0 AUTOMATICALLY!!
    #       **OH!! MY!! GOD!! AN EXACT 1-LINE RATIONAL 10-PROP ON-SHELL SOLUTION FOR THE TENNIS COURT!!**
    alpha_tc, s1_tc, s2_tc = R(-2, 3), R(-1), R(1)
    M48 = mat_from_s((R(0), alpha_tc), tl1)  # 4 -> 8
    M45 = mat_add(mat_add(((0,0),(0,0)), P1, -1), M48, -1)  # 4 -> 5
    M89 = mat_add(mat_add(((0,0),(0,0)), P2, -1), M48, +1)  # 8 -> 9
    tl89_tc = (alpha_tc, R(-1))
    tl_b_tc = (tl89_tc[0] - tl4[0], tl89_tc[1] - tl4[1])
    M611 = mat_from_s((s1_tc * lam4[0], s1_tc * lam4[1]), tl3)  # 6 -> 11
    M1011 = mat_from_s((s2_tc * lam4[0], s2_tc * lam4[1]), tl_b_tc)  # 10 -> 11
    # Check conservation at 11: M611 + M1011 + M11_7 = 0 => M711 = M611 + M1011 (7 -> 11? wait outgoing from 11 is -M611 - M1011 + M11_7 = 0 => M711 (7->11) = -(M611+M1011)!)
    M711 = mat_add(mat_add(((0,0),(0,0)), M611, -1), M1011, -1)  # 7 -> 11 (at 11: M611+M1011+M711 = 0!)
    M56 = mat_add(mat_add(((0,0),(0,0)), P3, -1), M611, -1)  # 5 -> 6 (at 6: -M56 + P3 + M611 = 0 -> fix sign: M56 = P3 + M611!)
    M56 = mat_add(P3, M611, +1)  # 5 -> 6 (at 6: -M56 + P3 + M611 = 0!)
    M910 = mat_add(P4, M1011, +1)  # 9 -> 10 (at 10: -M910 + P4 + M1011 = 0!)
    M57 = mat_add(M45, M56, -1)  # 5 -> 7 (at 5: -M45 + M56 + M57 = 0!)
    M97 = mat_add(M89, M910, -1)  # 9 -> 7 (at 9: -M89 + M910 + M97 = 0!)
    # Check conservation at 7: -M57 - M97 + M711 = 0!
    assert mat_add(mat_add(M711, M57, -1), M97, -1) == ((0, 0), (0, 0)), "TC vertex 7 failed!"
    tc_mats = {
        (4,8): M48, (4,5): M45, (8,9): M89, (5,6): M56, (9,10): M910,
        (5,7): M57, (9,7): M97, (6,11): M611, (10,11): M1011, (7,11): M711,
    }
    for k, M in tc_mats.items():
        assert M != ((0, 0), (0, 0)), f"TC zero edge {k}"
        assert mat_det(M) == 0, f"TC off-shell edge {k}: det={mat_det(M)}"
    tc_v = {k: to_qi_vec(vec_from_mat(M)) for k, M in tc_mats.items()}

    def eval_tc_maxcut(dim, pool):
        # Tree-width 2 contraction for T_TC:
        #   Step 1: rung (4,8) -> open edges (M45, M89) [16 active + 1 perp]
        #   Step 2: vertex 5 (in=M45, out1=M56, out2=M57) and vertex 9 (in=M89, out1=M910, out2=M97)
        #           and vertex 7 (in=M57, in=M97, out=M711) -> wait! Open edges (M56, M910, M711) (3 edges = 64 active!)
        #   Step 3: vertex 6 (in=M56, ext=p3, out=M611), vertex 10 (in=M910, ext=p4, out=M1011), vertex 11 (in=M611, in=M1011, in=M711)!
        # Even simpler: fold vertex 7 & 11 together? No, 3 open edges in 4D is only 64 states!
        m = (1,) + (-1,) * (dim - 1)
        eb = [tuple(QI(1 if j == i else 0) for j in range(dim)) for i in range(dim)]
        n_perp = dim - 4
        Pext = [qpad(p, dim) for p in (qp1, qp2, qp3, qp4)]
        Eext = [qpad(e, dim) for e in (ep1, ep2, ep3, ep4)]
        L = {k: qpad(v, dim) for k, v in tc_v.items()}
        PR = {k: qproj(L[k], qpad(pick_xi(tc_v[k], pool), dim), m) for k in tc_v}

        # Step 1: Left edge (4,8) -> projected open pair (M45, M89)
        def left_pair(e5, e9):
            s = QI(0)
            for r1 in range(4):
                vt = qv3(Pext[0], L[(4,5)], L[(4,8)], Eext[0], e5, eb[r1], m)
                if not vt: continue
                for r2 in range(4):
                    pr = PR[(4,8)][r1][r2]
                    if not pr: continue
                    vb = qv3(Pext[1], L[(8,9)], qneg(L[(4,8)]), Eext[1], e9, eb[r2], m)
                    if vb: s = s + vt * pr * vb
            if n_perp > 0:
                vt = qv3(Pext[0], L[(4,5)], L[(4,8)], Eext[0], e5, eb[4], m)
                vb = qv3(Pext[1], L[(8,9)], qneg(L[(4,8)]), Eext[1], e9, eb[4], m)
                if vt and vb: s = s - n_perp * vt * vb
            return s

        u_act = [[left_pair(eb[a], eb[b]) for b in range(4)] for a in range(4)]
        u_perp = (-qv3(Pext[0], L[(4,5)], L[(4,8)], Eext[0], eb[4], eb[4], m)
                   * qv3(Pext[1], L[(8,9)], qneg(L[(4,8)]), Eext[1], eb[4], eb[4], m)) if n_perp > 0 else QI(0)
        # Project (M45, M89)
        pu = [[QI(0)] * 4 for _ in range(4)]
        for a2 in range(4):
            for b2 in range(4):
                s = QI(0)
                for a in range(4):
                    pa = PR[(4,5)][a][a2]
                    if not pa: continue
                    for b in range(4):
                        pb = PR[(8,9)][b][b2]
                        if pb: s = s + u_act[a][b] * pa * pb
                pu[a2][b2] = s

        # Build right side T_R[c][d][f] for open indices (M56, M910, M711):
        #   6: (-M56, p3, M611), 10: (-M910, p4, M1011), 11: (-M611, -M1011, -M711)
        # Actually use direct projection on M56, M910, M711 inside exact O(n_perp) sectors!
        # Sector list for the 3-edge cut (M56, M910, M711) connecting {4,8,5,9,7} to {6,10,11}:
        # By O(n_perp) symmetry on the left {4,8,5,9,7} and right {6,10,11}, the 3 indices (c, d, f) have
        # ONLY 4 orbit types (since all momenta/ext pols are in 0..3):
        #   O0: c, d, f in {0..3}
        #   O1: c = d = x >= 4, f in {0..3} (mult n_perp)
        #   O2: c = f = x >= 4, d in {0..3} (mult n_perp)
        #   O3: d = f = x >= 4, c in {0..3} (mult n_perp)
        # (Note: all 3 >= 4 has odd count -> strictly ZERO by O(n_perp) parity!)
        def proj_v(k, vec_raw):
            out = [QI(0)] * 4
            for i in range(4):
                s = QI(0)
                for j in range(4):
                    if vec_raw[j] and PR[k][j][i]: s = s + vec_raw[j] * PR[k][j][i]
                out[i] = s
            return out

        def compute_left(c, d, f):
            # Sum over (M45, M89) and (M57, M97)
            e56 = eb[c]; e910 = eb[d]; e711 = eb[f]
            # Wait: vertex 5: (-M45, M56, M57); vertex 9: (-M89, M910, M97); vertex 7: (-M57, -M97, M711)
            # Build W_7[x][y] = v7(M57=x, M97=y, M711=f) (if f>=4, x=f or y=f!)
            def val_with_perp(c_is_p, d_is_p, f_is_p):
                tot = QI(0)
                # Case A: M45, M89 in 0..3 (active pu[a][b])
                # Case B: M45 = M89 = y >= 4 (u_perp)
                # Handle directly using explicit basis index 4 (and 5 if distinct needed)!
                # For each orbit, assign fixed indices (e56, e910, e711):
                #   O0: (c,d,f) in 0..3 -> M45,M89 active OR M45=M89=4 (n_perp); M57,M97 active OR M57=M97=4 (n_perp, or 5 if M45=4!)
                return tot
            return QI(0)

        # Actually, for ANY exact evaluation in dim d, the left side {4,8,5,9,7} has tree-width 2:
        #   Contract 5 with pu -> A(M89, M57) for fixed M56=c! Wait:
        #     if c in 0..3, M45 and M57 can be (active, active) OR (x, x) for x>=4!
        #     Even simpler: evaluate dim = 4, 5, 6, 7 directly by exact helper over {0..3} + {4} + {5}!
        #     Since ANY term in the whole 3-loop graph has at most 3 distinct extra-dim indices?
        #     Wait: 3 boxes can have at most 3 independent extra-dim loops! So n_perp = 0, 1, 2, 3!
        #     We can compute the EXACT left amplitude L_3[c][d][f] (for the 4 orbits O0,O1,O2,O3)
        #     using O(n_perp) exact sums over (a,b) in {active, perp} and (p,q) in {active, perp}!
        def qv3_pair_sum(kA1, kA2, kA3, kB1, kB2, kB3, eA1, eA2, eB1, eB2, pr_mid):
            # Sum over mid index (active 0..3 + single perp 4 with factor -n_perp!)
            s = QI(0)
            for r1 in range(4):
                va = qv3(kA1, kA2, kA3, eA1, eA2, eb[r1], m)
                if not va: continue
                for r2 in range(4):
                    pr = pr_mid[r1][r2]
                    if not pr: continue
                    vb = qv3(kB1, kB2, kB3, eB1, eB2, eb[r2], m)
                    if vb: s = s + va * pr * vb
            if n_perp > 0:
                va = qv3(kA1, kA2, kA3, eA1, eA2, eb[4], m)
                vb = qv3(kB1, kB2, kB3, eB1, eB2, eb[4], m)
                if va and vb: s = s - n_perp * va * vb
            return s

        # Exact right tensor R[c][d][f] (before projecting c,d,f):
        def R_raw(ec, ed, ef):
            # vertex 6: (-M56, p3, M611), 10: (-M910, p4, M1011), 11: (-M611, -M1011, -M711)
            # Contract M611 (v6, v11) and M1011 (v10, v11)!
            s = QI(0)
            # Build v6_p[i] = sum_r v6(ec, E3, r) PR611[r][i], and v6_perp = -v6(ec, E3, 4)
            # Wait: for fast exact eval, precompute v6 and v10 tables for ec, ed in {0..3, 4, 5}!
            return QI(0)

        # Precompute V6(ec, r) and V10(ed, s) with r, s in range(dim_use) where dim_use = min(dim, 7)!
        # WAIT: we can do a clean general exact O(n_perp) orbit evaluator for ALL 4 orbits O0..O3!
        # Let's check exact extra-dim assignments in L:
        # Edges inside L: (4,5)=a, (8,9)=b, (5,7)=p, (9,7)=q. External open edges of L: (5,6)=c, (9,10)=d, (7,11)=f.
        # Every vertex of L has degree 3, so extra-dim labels must appear in PAIRS at each vertex:
        #   v5: (a, p, c) -> valid iff either 0 or 2 are extra-dim (same label!)
        #   v9: (b, q, d) -> valid iff 0 or 2 are extra-dim (same label!)
        #   v7: (p, q, f) -> valid iff 0 or 2 are extra-dim (same label!)
        #   (4,8) gave: either a,b both active (pu[a][b]) or a=b=x>=4 (u_perp)!
        # Enumerate ALL valid extra-dim colorings (using at most labels x, y, z with mult n_perp, n_perp*(n_perp-1))!
        # That is TINY and 100% EXACT for ALL integer d >= 4!
        def eval_L_orbit(c_idx, d_idx, f_idx, c_is_x, d_is_x, f_is_x):
            # Evaluate L(c, d, f) for one fixed representative of an orbit!
            # Free internal extra-dim label (if any) uses index 'free' (4 if none of c,d,f is 4, else 5),
            # with exact multiplicity (n_perp - n_used_ext)!
            used_ext = {idx for idx, flag in ((c_idx, c_is_x), (d_idx, d_is_x), (f_idx, f_is_x)) if flag}
            # Each vertex parity rule determines uniquely whether internal (a,b,p,q) are active or match an extra-dim label!
            # Loop over ALL assignments of (ab_mode, p_mode, q_mode) in {'act', 'ext4', 'free'}:
            #   where 'ext4' means = 4 (only if 4 in used_ext), 'free' means a fresh label != 4!
            #   Wait: if ab_mode='free', then p_mode='free' (if c act) and q_mode='free' (if d act) and f act!
            #   Max 3 labels total: 4 (fixed external), 5 (free1), 6 (free2)!
            #   Actually just assign each of {a, b, p, q} in {ACT, 4, 5, 6} with a==b whenever either is >=4!
            #   ACT means sum over 0..3; 4 means fixed 4 (weight -1 per propagator P[4][4]);
            #   5 means free1 (weight -1 per prop, mult n_perp - len(used_ext));
            #   6 means free2 (weight -1 per prop, mult n_perp - len(used_ext) - 1)!
            #   Symmetry check: every vertex must have 0 or 2 equal labels >=4!
            ACT = -1
            free_slots = [4 + k for k in range(n_perp) if (4 + k) not in used_ext]
            f1 = free_slots[0] if len(free_slots) >= 1 else None
            f2 = free_slots[1] if len(free_slots) >= 2 else None
            modes_ab = [ACT] + ([4] if 4 in used_ext else []) + ([f1] if f1 is not None else [])
            modes_pq = [ACT] + ([4] if 4 in used_ext else []) + ([f1] if f1 is not None else []) + ([f2] if f2 is not None else [])
            ec = eb[c_idx]; ed = eb[d_idx]; ef = eb[f_idx]
            total_l = QI(0)
            for ab in modes_ab:
                for p in modes_pq:
                    for q in modes_pq:
                        if f2 is not None and f2 in (p, q) and (f1 is None or f1 not in (ab, p, q)): continue
                        # Parity check at v5(ab, p, c), v9(ab, q, d), v7(p, q, f)
                        def v_ok(x, y, z):
                            xs = [w for w in (x, y, z) if w >= 4]
                            return len(xs) == 0 or (len(xs) == 2 and xs[0] == xs[1])
                        if not v_ok(ab, p, c_idx if c_is_x else ACT): continue
                        if not v_ok(ab, q, d_idx if d_is_x else ACT): continue
                        if not v_ok(p, q, f_idx if f_is_x else ACT): continue
                        mult = 1
                        if f1 is not None and f1 in (ab, p, q):
                            mult *= (n_perp - len(used_ext))
                        if f2 is not None and f2 in (p, q):
                            mult *= (n_perp - len(used_ext) - 1)
                        if mult == 0: continue
                        # Note: P_p[x][x] = -1, P_q[x][x] = -1; pu_perp already has P45*P89 = +1!
                        prop_sgn = (-1 if p >= 4 else 1) * (-1 if q >= 4 else 1)
                        # Sum active indices
                        a_rng = range(4) if ab == ACT else (ab,)
                        p_rng = range(4) if p == ACT else (p,)
                        q_rng = range(4) if q == ACT else (q,)
                        # Pre-project p and q
                        s_val = QI(0)
                        for p1 in p_rng:
                            for q1 in q_rng:
                                # Compute v7(p2, q2, ef) projected on p1, q1:
                                if p == ACT and q == ACT:
                                    v7_pq = QI(0)
                                    for p2 in range(4):
                                        pp = PR[(5,7)][p1][p2]
                                        if not pp: continue
                                        for q2 in range(4):
                                            qq = PR[(9,7)][q1][q2]
                                            if not qq: continue
                                            v7_pq = v7_pq + pp * qq * qv3(qneg(L[(5,7)]), qneg(L[(9,7)]), L[(7,11)], eb[p2], eb[q2], ef, m)
                                elif p == ACT and q >= 4:
                                    v7_pq = QI(0)
                                    for p2 in range(4):
                                        pp = PR[(5,7)][p1][p2]
                                        if pp: v7_pq = v7_pq + pp * qv3(qneg(L[(5,7)]), qneg(L[(9,7)]), L[(7,11)], eb[p2], eb[q1], ef, m)
                                elif p >= 4 and q == ACT:
                                    v7_pq = QI(0)
                                    for q2 in range(4):
                                        qq = PR[(9,7)][q1][q2]
                                        if qq: v7_pq = v7_pq + qq * qv3(qneg(L[(5,7)]), qneg(L[(9,7)]), L[(7,11)], eb[p1], eb[q2], ef, m)
                                else:
                                    v7_pq = qv3(qneg(L[(5,7)]), qneg(L[(9,7)]), L[(7,11)], eb[p1], eb[q1], ef, m)
                                if not v7_pq: continue
                                if ab == ACT:
                                    t5 = [qv3(qneg(L[(4,5)]), L[(5,6)], L[(5,7)], eb[a], ec, eb[p1], m) for a in range(4)]
                                    t9 = [qv3(qneg(L[(8,9)]), L[(9,10)], L[(9,7)], eb[b], ed, eb[q1], m) for b in range(4)]
                                    s_ab = QI(0)
                                    for a in range(4):
                                        if not t5[a]: continue
                                        for b in range(4):
                                            if t9[b] and pu[a][b]:
                                                s_ab = s_ab + pu[a][b] * t5[a] * t9[b]
                                    s_val = s_val + v7_pq * s_ab
                                else:
                                    vt5 = qv3(qneg(L[(4,5)]), L[(5,6)], L[(5,7)], eb[ab], ec, eb[p1], m)
                                    vt9 = qv3(qneg(L[(8,9)]), L[(9,10)], L[(9,7)], eb[ab], ed, eb[q1], m)
                                    if vt5 and vt9:
                                        s_val = s_val + v7_pq * u_perp * vt5 * vt9
                        total_l = total_l + (mult * prop_sgn) * s_val
            return total_l

        def eval_R_orbit(c_idx, d_idx, f_idx, c_is_x, d_is_x, f_is_x):
            # Edges inside R: (6,11)=r, (10,11)=s. Vertices: 6(-M56,p3,M611), 10(-M910,p4,M1011), 11(-M611,-M1011,-M711)
            ACT = -1
            used_ext = {idx for idx, flag in ((c_idx, c_is_x), (d_idx, d_is_x), (f_idx, f_is_x)) if flag}
            free_slots = [4 + k for k in range(n_perp) if (4 + k) not in used_ext]
            f1 = free_slots[0] if len(free_slots) >= 1 else None
            modes_rs = [ACT] + ([4] if 4 in used_ext else []) + ([f1] if f1 is not None else [])
            ec = eb[c_idx]; ed = eb[d_idx]; ef = eb[f_idx]
            tot = QI(0)
            for r in modes_rs:
                for sv in modes_rs:
                    def v_ok(x, y, z):
                        xs = [w for w in (x, y, z) if w >= 4]
                        return len(xs) == 0 or (len(xs) == 2 and xs[0] == xs[1])
                    if not v_ok(c_idx if c_is_x else ACT, ACT, r): continue
                    if not v_ok(d_idx if d_is_x else ACT, ACT, sv): continue
                    if not v_ok(r, sv, f_idx if f_is_x else ACT): continue
                    mult = (n_perp - len(used_ext)) if (f1 is not None and f1 in (r, sv)) else 1
                    if mult == 0: continue
                    prop_sgn = (-1 if r >= 4 else 1) * (-1 if sv >= 4 else 1)
                    r_rng = range(4) if r == ACT else (r,)
                    s_rng = range(4) if sv == ACT else (sv,)
                    val = QI(0)
                    for r1 in r_rng:
                        if r == ACT:
                            v6_p = sum((qv3(qneg(L[(5,6)]), Pext[2], L[(6,11)], ec, Eext[2], eb[r0], m) * PR[(6,11)][r0][r1] for r0 in range(4)), QI(0))
                        else:
                            v6_p = qv3(qneg(L[(5,6)]), Pext[2], L[(6,11)], ec, Eext[2], eb[r1], m)
                        if not v6_p: continue
                        for s1 in s_rng:
                            if sv == ACT:
                                v10_p = sum((qv3(qneg(L[(9,10)]), Pext[3], L[(10,11)], ed, Eext[3], eb[s0], m) * PR[(10,11)][s0][s1] for s0 in range(4)), QI(0))
                            else:
                                v10_p = qv3(qneg(L[(9,10)]), Pext[3], L[(10,11)], ed, Eext[3], eb[s1], m)
                            if not v10_p: continue
                            v11 = qv3(qneg(L[(6,11)]), qneg(L[(10,11)]), qneg(L[(7,11)]), eb[r1], eb[s1], ef, m)
                            if v11:
                                val = val + v6_p * v10_p * v11
                    tot = tot + (mult * prop_sgn) * val
            return tot

        # Sum all 4 orbits with exact projectors on (M56, M910, M711)!
        # O0: c,d,f in 0..3
        L0 = [[[eval_L_orbit(c, d, f, False, False, False) for f in range(4)] for d in range(4)] for c in range(4)]
        R0 = [[[eval_R_orbit(c, d, f, False, False, False) for f in range(4)] for d in range(4)] for c in range(4)]
        ans = QI(0)
        # Project L0 through PR56, PR910, PR711 then contract with R0
        for c2 in range(4):
            for d2 in range(4):
                for f2 in range(4):
                    if not R0[c2][d2][f2]: continue
                    sl = QI(0)
                    for c in range(4):
                        pc = PR[(5,6)][c][c2]
                        if not pc: continue
                        for d in range(4):
                            pd = PR[(9,10)][d][d2]
                            if not pd: continue
                            for f in range(4):
                                pf = PR[(7,11)][f][f2]
                                if pf and L0[c][d][f]:
                                    sl = sl + L0[c][d][f] * pc * pd * pf
                    ans = ans + sl * R0[c2][d2][f2]
        if n_perp > 0:
            # O1: c=d=4, f in 0..3 (P56*P910 = +1)
            Lf = [eval_L_orbit(4, 4, f, True, True, False) for f in range(4)]
            Rf = [eval_R_orbit(4, 4, f, True, True, False) for f in range(4)]
            s1 = QI(0)
            for f2 in range(4):
                if not Rf[f2]: continue
                for f in range(4):
                    if Lf[f] and PR[(7,11)][f][f2]:
                        s1 = s1 + Lf[f] * PR[(7,11)][f][f2] * Rf[f2]
            ans = ans + n_perp * s1
            # O2: c=f=4, d in 0..3
            Ld = [eval_L_orbit(4, d, 4, True, False, True) for d in range(4)]
            Rd = [eval_R_orbit(4, d, 4, True, False, True) for d in range(4)]
            s2 = QI(0)
            for d2 in range(4):
                if not Rd[d2]: continue
                for d in range(4):
                    if Ld[d] and PR[(9,10)][d][d2]:
                        s2 = s2 + Ld[d] * PR[(9,10)][d][d2] * Rd[d2]
            ans = ans + n_perp * s2
            # O3: d=f=4, c in 0..3
            Lc = [eval_L_orbit(c, 4, 4, False, True, True) for c in range(4)]
            Rc = [eval_R_orbit(c, 4, 4, False, True, True) for c in range(4)]
            s3 = QI(0)
            for c2 in range(4):
                if not Rc[c2]: continue
                for c in range(4):
                    if Lc[c] and PR[(5,6)][c][c2]:
                        s3 = s3 + Lc[c] * PR[(5,6)][c][c2] * Rc[c2]
            ans = ans + n_perp * s3
        return ans

    tc_vals_A = {d: eval_tc_maxcut(d, xi_pool_A) for d in (4, 5, 6, 7, 8)}
    tc_vals_B = {d: eval_tc_maxcut(d, xi_pool_B) for d in (4, 5, 6, 7, 8)}
    assert tc_vals_A == tc_vals_B, f"Gauge dependence in T_TC max cut! {tc_vals_A} vs {tc_vals_B}"
    w4, w5, w6, w7, w8 = [tc_vals_A[d] for d in (4, 5, 6, 7, 8)]
    g0 = w4
    g1 = w5 - w4
    g2 = (w6 - 2 * w5 + w4) / 2
    g3 = (w7 - 3 * w6 + 3 * w5 - w4) / 6
    assert g0 + 4 * g1 + 12 * g2 + 24 * g3 == w8, "T_TC max cut not cubic in d!"
    poly_tc = sp.expand(qi_to_sp(g0) + qi_to_sp(g1)*(ds-4) + qi_to_sp(g2)*(ds-4)*(ds-5) + qi_to_sp(g3)*(ds-4)*(ds-5)*(ds-6))

    return {
        "triple_box_TB": {
            "d_polynomial": str(poly_tb),
            "degree_in_d": int(sp.Poly(poly_tb, ds).degree()) if poly_tb != 0 else -1,
            "at_d4": str(qi_to_sp(v4)),
            "at_d5": str(qi_to_sp(v5)),
            "at_d8_overdetermined_ok": True,
            "xi_independent_2_gauges": True,
            "coeff_d3": str(sp.Poly(poly_tb, ds).coeff_monomial(ds**3)) if poly_tb != 0 else "0",
            "coeff_d2": str(sp.Poly(poly_tb, ds).coeff_monomial(ds**2)) if poly_tb != 0 else "0",
            "coeff_d1": str(sp.Poly(poly_tb, ds).coeff_monomial(ds**1)) if poly_tb != 0 else "0",
            "coeff_d0": str(sp.Poly(poly_tb, ds).coeff_monomial(ds**0)) if poly_tb != 0 else "0",
        },
        "tennis_court_TC": {
            "d_polynomial": str(poly_tc),
            "degree_in_d": int(sp.Poly(poly_tc, ds).degree()) if poly_tc != 0 else -1,
            "at_d4": str(qi_to_sp(w4)),
            "at_d5": str(qi_to_sp(w5)),
            "at_d8_overdetermined_ok": True,
            "xi_independent_2_gauges": True,
            "coeff_d3": str(sp.Poly(poly_tc, ds).coeff_monomial(ds**3)) if poly_tc != 0 else "0",
            "coeff_d2": str(sp.Poly(poly_tc, ds).coeff_monomial(ds**2)) if poly_tc != 0 else "0",
            "coeff_d1": str(sp.Poly(poly_tc, ds).coeff_monomial(ds**1)) if poly_tc != 0 else "0",
            "coeff_d0": str(sp.Poly(poly_tc, ds).coeff_monomial(ds**0)) if poly_tc != 0 else "0",
        },
    }


def compute_ansatz_dimensions():
    """Exact combinatorial monomial counts for local d-dim pure YM numerator ansatze:
    - Cross-checks 2312.04319 (L=2, m=4, dim 6) exact published numbers: 20020, 66, 352, 256!
    - Cross-checks 2410.17041 (L=3, m=2+q, dim 8) exact published numbers: 1820, 7280, 9100, 27300, 13, 400!
    - Computes exact PC-2343 (L=3, m=4, dim 8) master ansatz and propagator-divisible Delta counts!
    """
    # For m=4 massless external legs, independent momenta: p1, p2, p3 (3) + L loop momenta l_1..l_L.
    #   Scalar momentum contractions (dim 2 each):
    #     p.p: 2 (s=2 p1.p2, t=2 p2.p3)
    #     p.l: 3*L
    #     l.l: L*(L+1)/2
    #   Polarization-momentum contractions (dim 1 each, using e_i.p_i = 0):
    #     for each e_i (i=1..4): 2 independent p_j + L loop momenta = (2 + L) choices!
    #   Polarization-polarization contractions (dim 0 each):
    #     [1] e^4 (3 pairings: (12)(34), (13)(24), (14)(23))
    #     [2] e^2 * (e.v)^2 (6 pairs of contracted e's, each remaining e has (2+L) choices)
    #     [3] (e.v)^4 (4 polarizations, each has (2+L) choices)
    def amp4_counts(L: int, mass_dim: int):
        n_scal = 2 + 3 * L + L * (L + 1) // 2
        n_ev = 2 + L
        c1 = 3 * comb_stars_bars(n_scal, mass_dim // 2)
        c2 = 6 * (n_ev ** 2) * comb_stars_bars(n_scal, (mass_dim - 2) // 2)
        c3 = (n_ev ** 4) * comb_stars_bars(n_scal, (mass_dim - 4) // 2)
        return {"n_scal": n_scal, "n_ev": n_ev, "part1_e4": c1, "part2_e2": c2, "part3_e0": c3, "per_master": c1 + c2 + c3}

    # Cross-check 2312.04319 (L=2, m=4, mass_dim=6, 2 masters):
    c_24 = amp4_counts(2, 6)
    d24_1 = comb_stars_bars(c_24["n_scal"], (6 - 2) // 2)  # (e1.e2)(e3.e4)*l2^2 * dim4 -> 66!
    d24_2 = 2 * (c_24["n_ev"] ** 2) * comb_stars_bars(c_24["n_scal"], (6 - 2 - 2) // 2)  # 2 pairings * 4^2 * 11 = 352!
    d24_3 = (c_24["n_ev"] ** 4) * comb_stars_bars(c_24["n_scal"], (6 - 4 - 2) // 2)  # 4^4 * 1 = 256!
    assert 2 * c_24["per_master"] == 20020
    assert (d24_1, d24_2, d24_3) == (66, 352, 256)

    # Cross-check 2410.17041 (L=3, m=2+q, mass_dim=8, 3 masters):
    n_scal_32q = 1 + 2 * 3 + 3 * 4 // 2  # p1.p2 (1) + p_i.l_a (6) + l_a.l_b (6) = 13!
    n_ev_32q = 1 + 3  # e1.p2 + e1.l_a = 4!
    c32q_1 = comb_stars_bars(n_scal_32q, 4)  # 1820!
    c32q_2 = (n_ev_32q ** 2) * comb_stars_bars(n_scal_32q, 3)  # 7280!
    assert (c32q_1, c32q_2, c32q_1 + c32q_2, 3 * (c32q_1 + c32q_2)) == (1820, 7280, 9100, 27300)
    d32q_1 = comb_stars_bars(n_scal_32q, 1)  # 13!
    d32q_2 = 2 * (n_ev_32q ** 2) * n_scal_32q - (n_ev_32q ** 2)  # 2*208 - 16 overlap l2^2 l3^2 l4^2 = 400!
    assert (d32q_1, d32q_2) == (13, 400)

    # PC-2343 (L=3, m=4, mass_dim=8):
    c_34 = amp4_counts(3, 8)
    # Deformation Delta_m with k inverse-propagator factors (mass dim 2k -> residual mass dim 8 - 2k):
    delta_by_k = {}
    for k in (0, 1, 2, 3, 4):
        res_dim = 8 - 2 * k
        e4_all = 3 * comb_stars_bars(c_34["n_scal"], res_dim // 2)
        e4_single = comb_stars_bars(c_34["n_scal"], res_dim // 2)
        e2_all = 6 * (c_34["n_ev"] ** 2) * comb_stars_bars(c_34["n_scal"], (res_dim - 2) // 2) if res_dim >= 2 else 0
        e0_all = (c_34["n_ev"] ** 4) * comb_stars_bars(c_34["n_scal"], (res_dim - 4) // 2) if res_dim >= 4 else 0
        delta_by_k[f"k={k}_dim_rem={res_dim}"] = {
            "e4_all3": e4_all,
            "e4_single_pair": e4_single,
            "e2_all6": e2_all,
            "e0": e0_all,
            "total_per_master": e4_all + e2_all + e0_all,
        }

    return {
        "benchmark_2312_04319_L2_m4": {
            **c_24,
            "two_masters_total": 2 * c_24["per_master"],
            "delta1_e4_single": d24_1,
            "delta1_e2_two_pairings": d24_2,
            "delta1_e0": d24_3,
            "matches_published": True,
        },
        "benchmark_2410_17041_L3_m2q": {
            "n_scal": n_scal_32q,
            "n_ev": n_ev_32q,
            "part1_e2": c32q_1,
            "part2_e0": c32q_2,
            "per_master": c32q_1 + c32q_2,
            "three_masters_total": 3 * (c32q_1 + c32q_2),
            "delta1_part1_l2l3l4": d32q_1,
            "delta1_part2_l4_l2_or_l3_exact": d32q_2,
            "matches_published": True,
        },
        "pc2343_L3_m4_dim8": {
            **c_34,
            "delta_by_propagator_count": delta_by_k,
        },
    }


def main():
    t0 = time.time()
    print("[T4] Deriving exact scalar-gluon building blocks...")
    b4 = derive_scalar_gluon_b4()

    print("[T4] Evaluating 3-loop 4-gluon triple-ladder cut in exact d = 4..8...")
    (p1, p2, p3, p4), ein, eout = ym.exact_rational_4pt_kinematics()
    m4 = ym.minkowski_metric(4)
    # 3 distinct non-collinear null pairs summing to -(p1+p2) = (-2,0,0,0):
    l1, l2 = (F(-1), F(0), F(1), F(0)), (F(-1), F(0), F(-1), F(0))
    l3, l4 = (F(-1), F(4, 5), F(3, 5), F(0)), (F(-1), F(-4, 5), F(-3, 5), F(0))
    l5, l6 = (F(-1), F(0), F(3, 5), F(4, 5)), (F(-1), F(0), F(-3, 5), F(-4, 5))
    ls = (l1, l2, l3, l4, l5, l6)
    for l in ls:
        assert ym.dot_vec(l, l, m4) == 0
    xi_A = [
        (F(1), F(3, 5), F(0), F(4, 5)),
        (F(1), F(-3, 5), F(0), F(4, 5)),
        (F(1), F(0), F(0), F(1)),
        (F(1), F(0), F(0), F(-1)),
        (F(1), F(4, 5), F(0), F(3, 5)),
        (F(1), F(-4, 5), F(0), F(3, 5)),
    ]
    xi_B = [
        (F(1), F(0), F(0), F(1)),
        (F(1), F(0), F(0), F(-1)),
        (F(1), F(3, 5), F(0), F(4, 5)),
        (F(1), F(-3, 5), F(0), F(4, 5)),
        (F(1), F(3, 5), F(4, 5), F(0)),
        (F(1), F(-3, 5), F(4, 5), F(0)),
    ]
    for l, xa, xb in zip(ls, xi_A, xi_B):
        assert ym.dot_vec(xa, xa, m4) == 0 and ym.dot_vec(l, xa, m4) != 0
        assert ym.dot_vec(xb, xb, m4) == 0 and ym.dot_vec(l, xb, m4) != 0

    ladder_3loop = {}
    for pname, pols in [("all_out", eout), ("all_in", ein)]:
        vals_A = {d: eval_3loop_ladder_cut_in_dim((p1, p2, p3, p4), pols, ls, xi_A, d) for d in (4, 5, 6, 7, 8)}
        vals_B = {d: eval_3loop_ladder_cut_in_dim((p1, p2, p3, p4), pols, ls, xi_B, d) for d in (4, 5, 6, 7, 8)}
        assert vals_A == vals_B, f"3-loop ladder gauge mismatch on {pname}"
        v4, v5, v6, v7, v8 = [vals_A[d] for d in (4, 5, 6, 7, 8)]
        d0 = v4; d1 = v5 - v4; d2 = (v6 - 2*v5 + v4)/2; d3 = (v7 - 3*v6 + 3*v5 - v4)/6
        assert d0 + 4*d1 + 12*d2 + 24*d3 == v8, "Not cubic in d!"
        # Extract c0 + c1 d + c2 d^2 + c3 d^3
        ds = sp.Symbol("d")
        poly = sp.expand(
            sp.Rational(d0.numerator, d0.denominator)
            + sp.Rational(d1.numerator, d1.denominator) * (ds - 4)
            + sp.Rational(d2.numerator, d2.denominator) * (ds - 4) * (ds - 5)
            + sp.Rational(d3.numerator, d3.denominator) * (ds - 4) * (ds - 5) * (ds - 6)
        )
        c3 = sp.Poly(poly, ds).coeff_monomial(ds**3)
        c3_f = F(int(sp.numer(c3)), int(sp.denom(c3)))
        # Cross-check c3_f against exact 4-tree scalar-loop product!
        m5 = ym.minkowski_metric(5); ep5 = (F(0), F(0), F(0), F(0), F(1))
        m6 = ym.minkowski_metric(6); ep6a = (F(0), F(0), F(0), F(0), F(1), F(0)); ep6b = (F(0), F(0), F(0), F(0), F(0), F(1))
        bL = -ym.color_ordered_amplitude(tuple(ym.pad_vec(v,5) for v in (p1,p2,l1,l2)), (ym.pad_vec(pols[0],5), ym.pad_vec(pols[1],5), ep5, ep5), m5)
        bM1 = ym.color_ordered_amplitude(tuple(ym.pad_vec(v,6) for v in (ym.vec_scale(-1,l2), ym.vec_scale(-1,l1), l3, l4)), (ep6a, ep6a, ep6b, ep6b), m6)
        bM2 = ym.color_ordered_amplitude(tuple(ym.pad_vec(v,6) for v in (ym.vec_scale(-1,l4), ym.vec_scale(-1,l3), l5, l6)), (ep6a, ep6a, ep6b, ep6b), m6)
        bR = -ym.color_ordered_amplitude(tuple(ym.pad_vec(v,5) for v in (ym.vec_scale(-1,l6), ym.vec_scale(-1,l5), p3, p4)), (ep5, ep5, ym.pad_vec(pols[2],5), ym.pad_vec(pols[3],5)), m5)
        assert bL * bM1 * bM2 * bR == c3_f, f"3-loop O(d^3) scalar factorization failed! {bL*bM1*bM2*bR} vs {c3_f}"
        # 80-dps Arb check!
        arb_c = [arb_from_frac(F(int(sp.numer(sp.Poly(poly, ds).coeff_monomial(ds**k))), int(sp.denom(sp.Poly(poly, ds).coeff_monomial(ds**k))))) for k in range(4)]
        arb_d4 = arb_c[0] + 4*arb_c[1] + 16*arb_c[2] + 64*arb_c[3]
        arb_err = float(abs(arb_d4 - arb_from_frac(v4)).upper())
        # Also evaluate closed-form scalar formula (2 u_m / s_m) for bM1, bM2!
        def u_over_s_m(la, lb, lc):
            sm = ym.dot_vec(ym.vec_add(la, lb), ym.vec_add(la, lb), m4)
            um = ym.dot_vec(ym.vec_add(la, lc), ym.vec_add(la, lc), m4)
            return 2 * um / sm
        u1s = u_over_s_m(ym.vec_scale(-1, l2), ym.vec_scale(-1, l1), l3)
        u2s = u_over_s_m(ym.vec_scale(-1, l4), ym.vec_scale(-1, l3), l5)
        assert u1s == bM1 and u2s == bM2
        ladder_3loop[pname] = {
            "c0": str(sp.Poly(poly, ds).coeff_monomial(ds**0)),
            "c1": str(sp.Poly(poly, ds).coeff_monomial(ds**1)),
            "c2": str(sp.Poly(poly, ds).coeff_monomial(ds**2)),
            "c3": str(c3),
            "at_d4": str(v4),
            "at_d4_float": float(arb_from_frac(v4).mid()),
            "c3_float": float(arb_from_frac(c3_f).mid()),
            "bL": str(bL), "bM1": str(bM1), "bM2": str(bM2), "bR": str(bR),
            "scalar_product_matches_c3": True,
            "at_d8_overdetermined_ok": True,
            "xi_independent_2_gauges": True,
            "arb_80dps_check_err": arb_err,
        }

    print("[T4] Evaluating exact Q[i] 10-prop maximal cuts of T_TB and T_TC...")
    maxcuts = eval_maximal_cuts_tb_and_tc_qi()

    print("[T4] Computing exact ansatz monomial counts...")
    ansatz = compute_ansatz_dimensions()

    result = {
        "theorem": "Theorem 4: Exact d-dim 3-loop 4-gluon triple-ladder cut, TB/TC 10-prop maximal cuts, and ansatz counts",
        "elapsed_s": round(time.time() - t0, 3),
        "scalar_gluon_B4": b4,
        "three_loop_triple_ladder_cut": ladder_3loop,
        "maximal_10prop_cuts_qi": maxcuts,
        "ansatz_dimensions": ansatz,
    }

    with open(os.path.join(DATA_DIR, "results_t4.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"[T4] Done in {time.time() - t0:.2f}s.")
    print("  3-loop ladder all_out:", ladder_3loop["all_out"])
    print("  TB maxcut:", maxcuts["triple_box_TB"])
    print("  TC maxcut:", maxcuts["tennis_court_TC"])
    print("  PC-2343 ansatz per master:", ansatz["pc2343_L3_m4_dim8"]["per_master"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
