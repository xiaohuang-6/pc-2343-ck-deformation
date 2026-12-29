# Proofs and Certified Results for PC-2343

**Problem:** Minimal color–kinematics deformation for three-loop four-gluon scattering (`PC-2343` / `PC-002343`, pure nonsupersymmetric Yang–Mills theory in $d$ spacetime dimensions).

**Scope statement:** This is a **partial result**. We do **not** construct the complete off-shell $d$-dimensional local integrand $N_i = n_i + \Delta_i$ for all $95$ topologies across all external helicities (a dim-8 local ansatz has $255{,}510$ monomials per master topology and $24{,}273{,}450$ across all $95$ topologies without CK reduction), and we do **not** resolve whether the **planar triple box** ($T_{\mathrm{TB}}$) and the **planar tennis court** ($T_{\mathrm{TC}}$) can serve as the two independent master deformations conjectured in Fig. 23 of Li, Yang & Zhu (`arXiv:2410.17041`, *JHEP* **02** (2025) 011): **no script determines deformation coefficients $\Delta_{\mathrm{TB}}, \Delta_{\mathrm{TC}}$ from any unitarity cut**, so whether these two masters can restore the spanning cuts is **not tested** and remains open. Instead, we establish exact graph-theoretic, color-group, **topology-level cut-safe Jacobi-triple propagation**, $d$-dimensional unitarity-cut, maximal-cut, and ansatz-complexity results for the $(3,4)$ system.

All rational evaluations use exact arbitrary-precision arithmetic (`fractions.Fraction`, `SymPy 1.14.0`, and `__int128` rationals in ISO C++17), and floating-point comparisons use 80-dps `python-flint 0.9.0` Arb interval arithmetic.

---

## Theorem 1 — Complete Cubic Topology, Planarity, Symmetry, and $\mathrm{SU}(N_c)$ Color Classification

**Script:** `scripts/prove_theorem_1.py` | **Output:** `data/results_t1.json`, `data/topologies_catalog.json`

We enumerate all connected cubic (trivalent) multigraphs excluding self-loops, tadpole bridges (0 external legs on one side), and massless external-leg self-energy bridges (1 massless external leg plus $\ge 1$ loop on one side). External vertex classes are kept strictly ordered before internal vertices during canonicalization (`graph_lib.py`).

### Benchmarks verified

| Family $(L, m)$ | Clean count | 1PI | Amp-planar | $S_{\mathrm{full}}$ match | Zero-color (aut / $\mathrm{SU}(N_c)$) | Clean Jacobi triples (missing) | $\mathrm{SU}(N_c)$ color Jacobi (failed) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| $(1, 4)$ | `3` | — | — | `[4, 8, 16]` | `0` / `0` | `8` (`0`) | — |
| $(2, 4)$ (`2312.04319`) | `14` | `4` | `12` | Exact (`True`) | `1` / `1` | `71` (`0`) | `71` (`0`) |
| $(3, 2+q)$ (`2410.17041`) | `58` | `35` | `47` | Exact (`True`) | `6` / — | `374` (`0`) | — |
| $(3, 4)$ (`PC-2343`) | `95` | `34` | `69` | Exact C++17 (`True`) | `8` / `11` | `739` (`0`) | `153/153` first 20 (`0`) |

### Exact classification of $\mathcal{G}_{3,4}$ (`95` clean topologies)

1. **Completeness cross-check:** Generating raw 3-loop 4-point cubic multigraphs via loop insertion from $(L=2, m=4)$ and via leg attachment from $(L=3, m=3)$ both yield exactly `162` identical canonical raw multigraphs (`two_generator_routes_exact_match: true`). Filtering forbidden bridges leaves **`95`** clean topologies. All `739` directed clean Jacobi triples (`229` unique undirected triples; `211` triples excluded because they hit tadpole/external-bubble graphs) close within $\mathcal{G}_{3,4}$ with **`0` missing**.
2. **Planarity (exact Demoucron–Malgrange–Pertuiset test, verified rejecting $K_5$ and $K_{3,3}$):** `69` topologies are amplitude-planar (all 4 external legs on a common outer face), `26` are amplitude-non-planar, and all `95` are graph-planar.
3. **1PI, bubble, and triangle breakdown:** `34` 1PI and `61` 1PR-massive (bridge carrying $s$, $t$, or $u$). Bubble-count histogram: `0`: `45`, `1`: `36`, `2`: `13`, `3`: `1`. Bubble-free 1PI count: `20`. Bubble- and triangle-free (`NBT`) count: **`16`** (`10` 1PI + `6` 1PR-massive; only `3` amplitude-planar: `#14`, `TB = #60`, `TC = #87`).
4. **Master candidates:**
   - **Planar triple box** $T_{\mathrm{TB}} = \#60$: $S_{\mathrm{int}} = 1$, $S_{\mathrm{full}} = 4$, 1PI, amplitude-planar.
   - **Planar tennis court** $T_{\mathrm{TC}} = \#87$: $S_{\mathrm{int}} = 1$, $S_{\mathrm{full}} = 2$, 1PI, amplitude-planar.
5. **Exact $\mathrm{SU}(N_c)$ color structure:** Using $\tilde{f}^{abc} = \mathrm{tr}([T^a, T^b]T^c)$ and Fierz completeness (exact cancellation of $1/N_c$ in adjoint commutators), all `9` trace structures ($6$ single + $3$ double traces) appear with $N_c$ powers $\{0, 1, 2, 3\}$. On the `16` `NBT` topologies (`48` distinct color vectors), the rank is `8` over $\mathbb{Q}[N_c]$ monomials, `6` at $N_c = 3, 4, 7$, and `3` in $\mathrm{SU}(2)$ (`138` labeled graphs). On the $(2,4)$ family, all `71/71` color Jacobi identities hold with `0` failures; on the first `20` graphs of $(3,4)$, all `153/153` hold with `0` failures.

---

## Theorem 2 — Global and Cut-Safe Dual Jacobi Master Algebra

**Script:** `scripts/prove_theorem_2.py` | **Output:** `data/results_t2.json`

Using exact greedy closed-form dual-Jacobi rewrite spanning (a triple $(a,b,c)$ determines $x$ iff $x$ appears exactly once and the other two entries are known) restricted to triples contained wholly inside the target topology set $\mathcal{T}$:

1. **Benchmark $(2,4)$ (`arXiv:2312.04319`):** Exact global minimum masters $= 2$ (`{#9, #10}`, double box and triangle partner / equivalent basis). Among spanning cuts, cut-`(a)` (`A4(2e)==A4(0e)==A4(2e)`, edge multiplicities `[2,2]`) hits exactly **`6`** topologies, has exact minimum deformation master count **`1`** (`{#9}`, planar double box), and requires a single propagator factor $l_2^2$ (mass dim `2`) to vanish on cuts `(b)` and `(c)`.
2. **Benchmark $(3,2+q)$ (`arXiv:2410.17041`):** Exact bubble-free 3-master basis exists (`[2, 23, 46]`, matching Fig. 4). At pure topology-rewrite level (ignoring graph-symmetry constraints), greedy spanning finds a 2-master set `[23, 46]` (details audited in Theorem 5).
3. **PC-2343 $(3,4)$ global system:** `95` topologies, `229` unique clean undirected Jacobi triples (`739` raw). Global closure of $\{T_{\mathrm{TB}}\}$ covers `18`, $\{T_{\mathrm{TC}}\}$ covers `11`, $\{T_{\mathrm{TB}}, T_{\mathrm{TC}}\}$ covers `36`; both are globally independent. A 2-master global basis exists: `[87, 56]` (and `2` masters also suffice inside both the `45`-graph bubble-free and `34`-graph 1PI subsectors).
4. **PC-2343 spanning cuts ($E_{\mathrm{cut}} \le 6$, all blobs $\ge 4$-point):** There are **`22`** spanning cuts (`3` at $E=4, B=2$; `11` at $E=5, B=3$; `8` at $E=6, B=4$). The pure triple-ladder cut $\mathcal{L} = \text{E6\_B4}[\text{A4(0e)+A4(2e)+A4(2e)+A4(0e)} \mid 0\text{-}1{\times}2,\,0\text{-}3{\times}2,\,2\text{-}3{\times}2]$ hits **`10`** topologies (all `10` planar, $T_{\mathrm{TB}} \in \mathcal{L}$, $T_{\mathrm{TC}} \notin \mathcal{L}$).
5. **All $13$ minimal pairs $\mathcal{L} \cup C_{\mathrm{TC}}$:** For **every single** one of the `13` spanning cuts $C_{\mathrm{TC}} \neq \mathcal{L}$ hitting $T_{\mathrm{TC}}$:
   - $T_{\mathrm{TB}}$ (`#60`) and $T_{\mathrm{TC}}$ (`#87`) are **strictly independent** (`preferred_independent_strict = {'60': True, '87': True}` in `13/13` pairs). Under $\Delta_{\mathrm{np}} = 0$, they **remain mutually independent** in only **`3/13`** pairs (the two $E=6$ 4-tree pairs $|\mathcal{T}|=24, 37$, plus `E5_B3[A4(0e)+A4(1e)+A6(3e)|0-1x2,0-2x2,1-2x1]` with $|\mathcal{T}|=52$ and `np_forced=7`), and only **`2/13`** pairs satisfy mutual independence under $\Delta_{\mathrm{np}}=0$ together with `np_forced = 0`.
   - Under $\Delta_{\mathrm{np}} = 0$ (zeroing non-planar deformations, as in `arXiv:2410.17041` Eq. (4.8)), $\{T_{\mathrm{TB}}, T_{\mathrm{TC}}\}$ generates **all planar topologies** (`pl_miss_np0 = 0`, `greedy_pl_np0 = 2`).
   - Without setting $\Delta_{\mathrm{np}} = 0$, strict closure leaves **`9` to `34`** planar topologies ungenerated (`pl_miss_strict > 0` in all `13/13` pairs), and `15`–`18` other spanning cuts are touched by topologies in the closure.

| Pair $\mathcal{L} \cup C_{\mathrm{TC}}$ (selected $E=4,5,6$) | $\|\mathcal{T}\|$ (pl / np) | Strict cl. | Planar miss (strict / $\Delta_{\mathrm{np}}=0$) | Indep (strict / $\Delta_{\mathrm{np}}=0$) | np forced | Greedy all | Leak cuts |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| $\mathcal{L} + \text{E6\_B4[A4(0)+A4(1)+A4(2)+A4(1)\|0-1}\!\times\!2,0\text{-}3\!\times\!2,1\text{-}2,2\text{-}3]$ | `24` (`22`/`2`) | `12` | `10` / `0` | `T` / `T` | `0` | `3` | `15` |
| $\mathcal{L} + \text{E6\_B4[A4(0)+A4(1)+A4(1)+A4(2)\|0-1,0-2}\!\times\!2,0\text{-}3,1\text{-}2,1\text{-}3]$ | `37` (`25`/`12`) | `12` | `13` / `0` | `T` / `T` | `0` | `4` | `15` |
| $\mathcal{L} + \text{E5\_B3[A4(0)+A4(1)+A6(3)\|0-1}\!\times\!2,0\text{-}2\!\times\!2,1\text{-}2]$ | `52` (`37`/`15`) | `19` | `25` / `0` | `T` / `T` | `7` | `3` | `16` |
| $\mathcal{L} + \text{E5\_B3[A5(0)+A4(2)+A5(2)\|0-1}\!\times\!2,0\text{-}2\!\times\!3]$ | `36` (`27`/`9`) | `18` | `9` / `0` | `T` / `F` | `0` | `2` | `15` |
| $\mathcal{L} + \text{E5\_B3[A4(0)+A5(2)+A5(2)\|0-1}\!\times\!2,0\text{-}2\!\times\!2,1\text{-}2]$ | `48` (`32`/`16`) | `23` | `15` / `0` | `T` / `F` | `6` | `2` | `16` |
| $\mathcal{L} + \text{E4\_B2[A6(2)+A6(2)\|0-1}\!\times\!4]$ | `72` (`48`/`24`) | `28` | `29` / `0` | `T` / `F` | `9` | `2` | `18` |

---

## Theorem 3 — Exact $d$-Dimensional Pure YM Trees, 1-/2-Loop Cuts, and Published Deformation Symmetry Checks

**Script:** `scripts/prove_theorem_3.py` | **Output:** `data/results_t3.json`

Using exact rational Berends–Giele recursion (`ym_tree_lib.py`, metric $(+,-,\ldots,-)$) and exact $O(d-4)$ orbit summation:

1. **Tree amplitudes:** $A_4^{(0)}(1,2,3,4) = 91/5$ in $d = 4, 5, 6$ satisfies all on-shell Ward, Kleiss–Kuijf, and BCJ identities ($s A_{1234} = u A_{1324}$, $t A_{1234} = u A_{1243}$, exact zero). $A_5^{(0)}(1,2,3,4,5) = 704/735$ in $d = 5$ satisfies all `5` Ward, KK, and fundamental BCJ identities (exact zero). Form factors $F_2^{(0)}$ and $F_3^{(0)}$ satisfy all Ward identities (exact zero).
2. **One-loop $s$-channel double cut:** Exact linear polynomial in $d$, independent of $3$ distinct null reference vectors $\xi^\mu$:
   - `all_out` and `all_in`: $C_1(d) = \frac{114}{25} + d$ ($C_1(4) = \frac{214}{25}$); `mixed`: $\frac{286}{25} - d$.
3. **Two-loop cut-`(a)` (`2312.04319`):** Exact quadratic polynomial in $d$ (overdetermined verification at $d=7$), independent of $2$ distinct $\xi^\mu$ gauges:
   - `all_out` and `all_in`: $C_2(d) = \frac{194692}{1625} + \frac{4658}{1625} d + \frac{248}{1625} d^2$ ($C_2(4) = \frac{217292}{1625}$, 80-dps Arb error $1.24\times 10^{-78}$).
   - Exact scalar-loop factorization of $[d^2]$: $c_2 = B_L B_M B_R = (-1)(-\frac{8}{5})(\frac{31}{325}) = \frac{248}{1625}$, with $B_4(\phi_1,\phi_2,\phi_3,\phi_4) = \frac{u_m - t_m}{s_m} - 1 = \frac{2u_m}{s_m} = -\frac{8}{5}$.
   - `e12_e34_mixed`: $c_2 = -\frac{248}{1625}$, $C_2(4) = \frac{282708}{1625}$ (Arb error $1.37\times 10^{-78}$).
4. **Published deformation symmetry audits:**
   - `arXiv:2312.04319v2` Eq. (5.2) ($\Delta_1^{[1]}, \Delta_1^{[2]}, \Delta_1^{[3]}$): all three parts satisfy exact horizontal and vertical flip symmetries (Eq. (3.6)) in SymPy with `0` residual terms.
   - `arXiv:2410.17041v1` Eq. (5.3) & App. B Eq. (B.1): all `31/31` basis elements $S_1^{[2]}\ldots S_{31}^{[2]}$ satisfy exact vertical-flip symmetry and carry $l_2^2$ or $l_3^2$ (`coeff_gcd = 1`, $\ell_1$-norm $= 340$).

---

## Theorem 4 — Exact $d$-Dim 3-Loop Triple-Ladder Cut, $\mathbb{Q}[i]$ Maximal Cuts of $T_{\mathrm{TB}}/T_{\mathrm{TC}}$, and Ansatz Dimensions

**Script:** `scripts/prove_theorem_4.py` | **Output:** `data/results_t4.json`

1. **Exact closed-form scalar-gluon building blocks (SymPy):**
   $$B_4(1^g,2^g;3^\phi,4^\phi) = -2(\varepsilon_1\cdot\varepsilon_2)\!\left(1+\frac{t}{s}\right) + \frac{4(\varepsilon_1\cdot p_2)(\varepsilon_2\cdot p_3)}{t} + \frac{4(\varepsilon_1\cdot p_2)(\varepsilon_2\cdot p_3)}{s} - \frac{4(\varepsilon_1\cdot p_3)(\varepsilon_2\cdot p_1)}{s} + \frac{4(\varepsilon_1\cdot p_3)(\varepsilon_2\cdot p_3)}{t},$$
   with both Ward identities identically zero and $[\varepsilon_1\cdot\varepsilon_2]\,B_4(1^g,2^g;3^\phi,4^\phi) = B_4(1^\phi,2^\phi,3^\phi,4^\phi) = 2u/s$.
2. **Exact 3-loop 4-gluon triple-ladder cut (`d = 4..8`):** Overdetermined cubic polynomiality verified at $d=8$ and exact independence across $2$ distinct $\xi^\mu$ gauges:
   $$C_3(d) = \frac{43355569}{28125} - \frac{2008007}{56250} d - \frac{123142}{28125} d^2 + \frac{2448}{3125} d^3, \qquad C_3(4) = \frac{38779331}{28125} \approx 1378.820658,$$
   with 80-dps Arb error $1.34\times 10^{-77}$ and exact scalar-loop factorization $[d^3] C_3 = b_L b_{M1} b_{M2} b_R = (-1)(-\frac{8}{5})(-\frac{34}{25})(-\frac{9}{25}) = \frac{2448}{3125}$ (`bM1 = 2u_1/s_1`, `bM2 = 2u_2/s_2`). Independently confirmed in ISO C++17 (`crosscheck.cpp`).
3. **Exact $\mathbb{Q}[i]$ 10-propagator maximal cuts (spinor-helicity null kinematics, 2-gauge $\xi$-independent, overdetermined at $d=8$):** At the exact MHV-like rational kinematics $(1^+, 2^-, 3^+, 4^-)$ constructed in `prove_theorem_4.py`:
   - **Planar triple box $T_{\mathrm{TB}}$:** $\mathcal{C}_{\max}(T_{\mathrm{TB}}; d) = 36d - 72 = 36(d - 2)$ (exact degree **`1`** in $d$, vanishing at $d=2$; $\mathcal{C}_{\max}(4) = 72$, $\mathcal{C}_{\max}(5) = 108$).
   - **Planar tennis court $T_{\mathrm{TC}}$:** $\mathcal{C}_{\max}(T_{\mathrm{TC}}; d) = -\frac{128}{3}$ (exact degree **`0`** in $d$ at this kinematic point).
4. **Exact combinatorial local ansatz dimensions (stars-and-bars):**
   - Benchmark `2312.04319` ($L=2, m=4$, dim `6`): `10,010`/master (`20,020` total), $\Delta_1^{[1]}=66$, $\Delta_1^{[2]}=352$, $\Delta_1^{[3]}=256$ — exact match.
   - Benchmark `2410.17041` ($L=3, m=2+q$, dim `8`): `1,820` + `7,280` = `9,100`/master (`27,300` total), $\Delta_1^{[1]}=13$, $\Delta_1^{[2]} = 2\times 208 - 16 = 400$ (exact overlap subtraction of $16$ terms divisible by $l_2^2 l_3^2 l_4^2$).
   - **PC-2343** ($L=3, m=4$, dim `8`, `17` scalar invariants, `5` $\varepsilon\cdot v$ choices):
     - Per master ($k=0$): `14,535` ($\varepsilon^4$) + `145,350` ($\varepsilon^2$) + `95,625` ($\varepsilon^0$) = **`255,510`**.
     - `2` masters ($k=0$): **`511,020`** vs naive `95`-topology cut-only ansatz **`24,273,450`** (**`47.5×`** reduction).
     - With propagator factors: $k=1 \to 36{,}482$, $k=2 \to 3{,}634$, $k=3 \to 201$, $k=4 \to 3$ raw monomials/master.

---

## Theorem 5 — Cut-Safe Jacobi-Triple Propagation for $T_{\mathrm{TB}}$ and $T_{\mathrm{TC}}$ (No Cut-Fitting Ansatz)

**Script:** `scripts/prove_theorem_5.py` | **Output:** `data/results_t5.json`

1. **`NBT` (`16`) and BCJ `9`-graph recovery:** Of the `16` bubble- and triangle-free topologies, `10` are 1PI (`9` nonzero $\mathrm{SU}(N_c)$ color — exact match to the `9` topologies of `arXiv:0808.4112` and `arXiv:1004.0476` — plus `1` automorphism zero-color graph `#71`) and `6` are 1PR-massive (`#8, #28, #43` zero-color, `#14, #17, #51` nonzero).
2. **Origin of the 3 non-automorphism $\mathrm{SU}(N_c)$ zero-color graphs:** `#12`, `#13`, and `#48` have `color_zero_sun = true` despite `zero_color_aut = false`. Explicit contraction proves all three are 1-loop dressings of the unique 2-loop zero-color topology `L2 #2`: `#12` and `#48` by internal bubble insertion on `[10,11]`, and `#13` by internal triangle insertion on `[9,10,11]`.
3. **2-loop $\to$ 3-loop cut inheritance (`2410.17041` Fig. 20–21 analogue):** Among the `22` no-$A_3$, $E \le 6$ spanning cuts, **only `1`** ($\mathcal{L}$, `|T|=10`) contains an embedded 2-loop cut-`(a)` sub-chain; the other **`21`** cuts (including every cut hitting $T_{\mathrm{TC}}$) are genuinely 3-loop cuts.
4. **Exact Jacobi-triple propagation analysis of the canonical disjoint pair $\mathcal{L} \cup C_{\mathrm{TC}}$:** *(Strictly a property of topology-level cut-safe Jacobi-triple rewrite propagation only; no deformation coefficients $\Delta_{\mathrm{TB}}, \Delta_{\mathrm{TC}}$ are solved from any unitarity cut, so whether these two masters restore the spanning cuts is not tested.)*
   - $\mathcal{L}$ (`10` planar, $T_{\mathrm{TB}} \in \mathcal{L}$) and $C_{\mathrm{TC}} = \text{E6\_B4}[\text{A4(0e)+A4(1e)+A4(2e)+A4(1e)} \mid 0\text{-}1{\times}2,\,0\text{-}3{\times}2,\,1\text{-}2,\,2\text{-}3]$ (`14` topologies: `12` planar + `2` non-planar `{#17, #90}`, $T_{\mathrm{TC}} \in C_{\mathrm{TC}}$) have **zero overlap** ($|\mathcal{T}| = 24$) and `37` cut-safe off-shell Jacobi triples.
   - **Disjoint components:** The `37` triples partition into **two completely disconnected components**: Component 1 (`10` planar graphs, containing $T_{\mathrm{TB}} = \#60$) and Component 2 (`14` graphs: `12` planar + `{#17, #90}`, containing $T_{\mathrm{TC}} = \#87$). Zero allowed triples link the two components.
   - **Conditional YES — Jacobi-triple propagation only ($\Delta_{17} = \Delta_{90} = 0$):** $\{T_{\mathrm{TB}}, T_{\mathrm{TC}}\}$ spans all **`22/22`** planar topologies in `20` explicit DAG derivation steps with **`0`** forced non-planar collisions and remains mutually independent under $\Delta_{\mathrm{np}}=0$. On the full $6$-cut $B=4, E=6$ union (`68` topologies: `46` planar + `22` non-planar), $\{T_{\mathrm{TB}}, T_{\mathrm{TC}}\}$ still covers all `46` planar graphs with `np_forced = 0` under $\Delta_{\mathrm{np}} = 0$ (`strict_indep = True/True`), **but** mutual independence fails once $\Delta_{\mathrm{np}} = 0$ (`np0_indep = False/False`). On the full `17`-cut union (`95` topologies), zeroing all `26` non-planar topologies likewise destroys mutual independence (`np0_indep = False/False`) and $T_{\mathrm{TC}}$'s strict closure forces `9` non-planar graphs (`#12, #13, #48` $\mathrm{SU}(N_c)$ zero-color dressings of `L2 #2`, plus `6` 1PI nonzero-$\mathrm{SU}(N_c)$-color graphs `#62, #63, #64, #78, #92, #93`).
   - **Strict NO — Jacobi-triple propagation only (without $\Delta_{\mathrm{np}} = 0$):** Strict rewrite closure of $\{T_{\mathrm{TB}}, T_{\mathrm{TC}}\}$ covers only `12/24` topologies (`10` planar + `2` non-planar missing). Exact minimum rewrite-spanning master count is **`3`**, e.g. $\{#60, #87, #90\}$ (or $\{#60, #87, #56\}$); adding `#17` covers only `18/24`, missing `[56, 57, 80, 81, 89, 90]`.
5. **Cut-leakage propagator divisibility:**
   - $T_{\mathrm{TB}} = \#60$: edges `[8,9]` and `[10,11]` ($k=2$, mass dim `4`) vanish on all `35` witness realizations of all `20` other spanning cuts (leaving `3,634` raw dim-4 monomials).
   - $T_{\mathrm{TC}} = \#87$: **no** subset of its `4` non-always-cut internal edges hits all `47` witness realizations of all `20` other cuts (`min_hitting_set_size = None`); restricting to the `4` other $E=6$ 4-tree cuts admits single edge `[10,11]` ($k=1$, mass dim `2`).
6. **Audit of `2410.17041` master count:** Our greedy rewrite engine finds `2` global masters `[23, 46]` (vs `3` published in Fig. 4); both are bubble-free 1PI graphs, reflecting that imposing bubble-free planar/non-planar symmetry conventions yields a `3`-master basis (e.g. `[2, 23, 46]`).
7. **80-dps `python-flint` Arb loop-order $(d-2)^L$ scaling (`all_out` ladder cuts at $d=4$):**
   - $L=1$: $c_1 = 1$, $C_1(4) = 214/25 = 8.56$, $(d-2)^1 c_1 / C_1(4) = 0.233645$ (Arb rad $7.24\times 10^{-82}$).
   - $L=2$: $c_2 = 248/1625$, $C_2(4) = 217292/1625 \approx 133.718$, $(d-2)^2 c_2 / C_2(4) = 0.004565$ (Arb rad $2.53\times 10^{-83}$).
   - $L=3$: $c_3 = 2448/3125$, $C_3(4) = 38779331/28125 \approx 1378.821$, $(d-2)^3 c_3 / C_3(4) = 0.004545$ (Arb rad $2.15\times 10^{-83}$).

---

## Dynamic Primary-Source Printed-PDF Audit

**Script:** `scripts/audit_literature.py` | **Output:** `data/audit_report.json`

Contains **`12`** dynamically calculated checks (zero hardcoded verification booleans; AST-enforced by tamper test `T28`) and **`16`** manual-reading entries (`MAN-01`–`MAN-15` spanning **`17`** verified primary arXiv PDFs, none redistributed, plus `MAN-16` recording the deleted unrelated hit `arXiv:0708.2473`). **`1`** entry is dynamically flagged:

- **`AUD-12` (flagged):** Reading `arXiv:2312.04319v2` footnote 4 (*"more than millions of parameters"*) strictly against a 2-master dim-8 minimal-deformation ansatz yields `2 * 255,510 = 511,020 < 1,000,000`, whereas the naive `95`-topology cut-only ansatz (`1510.03448` style) genuinely equals `24,273,450` parameters.
- All `11` remaining checks (`AUD-01`–`AUD-11`) match exactly with `0` discrepancy, including `14` / `58` topology counts, all `14` and `58` published `symmetryfactors`, all published ansatz counts (`20020, 66, 352, 256` and `1820, 7280, 9100, 27300, 13, 400`), exact symmetry of `2312.04319` Eq. (5.2) and `2410.17041` Eq. (5.3) / App. B (`31/31`), and exact Python vs ISO C++17 agreement (`AUD-10`).
