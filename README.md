# PC-2343 — Minimal color–kinematics deformation for three-loop four-gluon scattering

This repository contains a certified **partial result** toward OpenRSI Physics Commons problem **`PC-2343`** (`PC-002343`): [*Minimal color–kinematics deformation for three-loop four-gluon scattering*](https://openrsi.foundation/openrsi-physics/commons/p/PC-002343/).

## Scope (honest partial result)

The full construction of local, $d$-dimensionally covariant numerators $N_i = n_i + \Delta_i$ for the three-loop four-gluon pure, nonsupersymmetric Yang–Mills amplitude across all helicities and all lower powers of $(d-2)$ (a linear system with $255{,}510$ raw dim-8 monomials per master topology, or $24{,}273{,}450$ across all $95$ topologies without CK reduction) remains **open**.

This package does **not** resolve the two-master deformation question conjectured in Fig. 23 of Li, Yang & Zhu (`arXiv:2410.17041`, *JHEP* **02** (2025) 011) (*whether the planar triple box ($T_{\mathrm{TB}}$) and the planar tennis court ($T_{\mathrm{TC}}$) can serve as the two independent master deformations that restore the spanning cuts*): **no script in this repository constructs a deformation ansatz or determines deformation coefficients $\Delta_{\mathrm{TB}}, \Delta_{\mathrm{TC}}$ from any unitarity cut**, so whether these two masters can restore the cuts is **not tested** and remains open. Instead, this package provides five certified combinatorial, color-group, **topology-level Jacobi-triple propagation**, exact-cut, and ansatz-complexity theorems, backed by an independent zero-dependency ISO C++17 cross-check, 80-dps `python-flint` Arb interval certifications, a dynamic primary-source printed-PDF audit, and 30 adversarial tamper tests.

## Headline Jacobi-propagation result (rewrite spanning only)

*The Conditional YES / Strict NO below are strictly properties of **cut-safe Jacobi-triple propagation** (topology-level rewrite spanning) only. They do **not** test whether deformation coefficients on $T_{\mathrm{TB}}$ and $T_{\mathrm{TC}}$ can restore any spanning unitarity cut.*

- **Conditional YES — Jacobi-triple propagation only (planar sector under $\Delta_{\mathrm{np}} = 0$, strictly qualified):** In **all $13/13$** minimal pairs $\mathcal{L} \cup C_{\mathrm{TC}}$ combining the triple-ladder cut $\mathcal{L}$ (`A4==A4==A4==A4`, `10` planar topologies) with any no-$A_3$, $E_{\mathrm{cut}} \le 6$ spanning cut hitting $T_{\mathrm{TC}}$, the planar triple box (`#60`, $S_{\mathrm{full}}=4$) and planar tennis court (`#87`, $S_{\mathrm{full}}=2$) are strictly independent under rewrite closure (`preferred_independent_strict = True/True`) and span **100% of all planar topologies** once non-planar deformations are set to zero (`pl_miss_np0 = 0`, mirroring `arXiv:2410.17041` Eq. (4.8)). However, **under** $\Delta_{\mathrm{np}} = 0$, $T_{\mathrm{TB}}$ and $T_{\mathrm{TC}}$ remain mutually independent in only **$3/13$** pairs, and only **$2/13$** pairs (both $E=6$ 4-tree pairs: $|\mathcal{T}|=24$ and $|\mathcal{T}|=37$) simultaneously achieve mutual independence under $\Delta_{\mathrm{np}}=0$, full planar coverage, and zero forced non-planar collisions (`np_forced = 0`). On the canonical disjoint pair $\mathcal{L} \cup C_{\mathrm{TC}}$ ($|\mathcal{T}| = 24 = 10 + 14$: $22$ planar + $2$ non-planar `{#17, #90}`, $37$ cut-safe Jacobi triples), $T_{\mathrm{TB}}$ and $T_{\mathrm{TC}}$ lie in **two completely disjoint connected components** of the cut-safe Jacobi graph (sizes $10$ and $14$).
- **Strict NO — Jacobi-triple propagation only (without $\Delta_{\mathrm{np}} = 0$):** Without setting the non-planar deformations to zero, $\{T_{\mathrm{TB}}, T_{\mathrm{TC}}\}$ spans only $12/24$ topologies via cut-safe Jacobi triples ($10$ planar and $2$ non-planar missing); the exact minimum full-set rewrite-spanning master count is **$3$**, e.g. $\{T_{\mathrm{TB}}, T_{\mathrm{TC}}, \#90\}$ (whereas adding `#17` covers only $18/24$). Moreover, on the full $17$-cut union ($|\mathcal{T}|=95$), setting all $26$ non-planar topologies to zero destroys mutual independence of $T_{\mathrm{TB}}$ and $T_{\mathrm{TC}}$ (`np0_indep = False/False`) and forces $9$ non-planar collisions (`#12, #13, #48` $\mathrm{SU}(N_c)$ zero-color + $6$ 1PI nonzero-color graphs `#62, #63, #64, #78, #92, #93`), and cut-leakage propagator divisibility requires $k=2$ inverse propagators ($\mathrm{dim}=4$, leaving $3{,}634$ raw monomials) on $T_{\mathrm{TB}}$ across all $20$ remaining cuts, while **no** propagator subset on $T_{\mathrm{TC}}$ kills all $20$ lower-$E$ cuts simultaneously ($k=1$, $\mathrm{dim}=2$ suffices against the other $E=6$ 4-tree cuts only).

## Summary of contents

| File | Description |
| --- | --- |
| `proof.md` | Full mathematical proofs and tables for Theorems 1–5 and dynamic PDF audit |
| `log.md` | Chronological log including all caught and fixed bugs |
| `scripts/graph_lib.py` | Cubic-graph generator, canonicalizer, DMP planarity, symmetry factors, cut enumerator |
| `scripts/ym_tree_lib.py` | Exact $d$-dim pure YM Berends–Giele recursion, `tr(F^2)` form factors, state-sum projector |
| `scripts/prove_theorem_1.py` | Theorem 1: Complete $(1,4),(2,4),(3,2+q),(3,4)$ topology & `SU(N_c)` color classification |
| `scripts/prove_theorem_2.py` | Theorem 2: Global & cut-safe dual Jacobi master algebra and all $13$ $\mathcal{L}+C_{\mathrm{TC}}$ pairs |
| `scripts/prove_theorem_3.py` | Theorem 3: Exact Ward/KK/BCJ, 1-/2-loop cuts, and `2312.04319`/`2410.17041` symmetry audits |
| `scripts/prove_theorem_4.py` | Theorem 4: Scalar-gluon $B_4$, 3-loop ladder cut, `Q[i]` $T_{\mathrm{TB}}/T_{\mathrm{TC}}$ maximal cuts, ansatz counts |
| `scripts/prove_theorem_5.py` | Theorem 5: Cut-safe Jacobi-triple propagation on $\mathcal{L}\cup C_{\mathrm{TC}}$, `L2 #2` zero-color dressings, 80-dps scaling |
| `scripts/crosscheck.cpp` | Zero-dependency ISO C++17 (`-O2 -Wall -Wextra -Werror`) independent cross-check |
| `scripts/audit_literature.py` | Dynamic primary-source printed-PDF audit (`12` calculated, `1` flagged, `16` manual) |
| `scripts/check_all.py` | Master verifier (`-O`/`PYTHONOPTIMIZE` refusal, SHA-256 manifest, `30` tamper tests) |
| `scripts/build_manifest.py` | SHA-256 `manifest.json` builder and verifier |
| `data/*.json` | Generated theorem outputs, topology catalog, C++17 cross-check, and audit report |
| `trace/events.jsonl` | Redacted `pc-trace/1` provenance log |
| `verify.sh` | Reproducible entrypoint (`export PYTHONDONTWRITEBYTECODE=1; python3 -B scripts/check_all.py`) |

## Verification

Requires Python 3.13 with `SymPy 1.14.0`, `python-flint 0.9.0`, and `g++` supporting ISO C++17. Run:

```bash
./verify.sh
```

Verified with: `CHECK_ALL=PASS`, `30/30` adversarial tamper tests rejected, `manifest.json` SHA-256 integrity verified, zero-warning `g++ -std=c++17 -O2 -Wall -Wextra -Werror` exact agreement, `PYC_COUNT=0`, `python3 -O` and `PYTHONOPTIMIZE=1` refused.

## Licensing & provenance

Apache-2.0 for code; CC BY 4.0 for text and data (see `LICENSE`). No third-party PDFs, LaTeX sources, or ancillary files are redistributed in this repository.
