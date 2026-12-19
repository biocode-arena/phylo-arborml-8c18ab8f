# ArborML

## Algorithm
ArborML (`version 0.1.0`) is an original pure C++17 maximum-likelihood phylogenetic
inference program for unrooted DNA and protein trees on CPU, with no pretrained weights,
no externally fitted substitution matrices (no LG, WAG, JTT, Dayhoff, PAM, or BLOSUM
tables), and no external phylogenetic dependencies.

### Input Representation and Compression
- Case-sensitive taxon names are preserved verbatim (first whitespace-delimited token of
  each FASTA header); Newick labels are single-quoted only when required by Newick syntax.
- Sequence type (`dna` vs `protein`) is auto-detected from residue frequencies across the
  alignment (with `U` mapped to `T`, lowercase normalized to uppercase, and IUPAC DNA
  codes or protein ambiguity codes `B`, `Z`, `J` represented via exact partial-likelihood
  masks; gaps and unknown symbols `-`, `?`, `.`, `N`, `X`, `*`, `U`/`O` in protein receive
  all-ones uncertainty).
- Strictly identical encoded sequences are deduplicated deterministically (keeping the
  lexicographically smallest taxon name as representative) and expanded back as zero-length
  sister leaves (pairs) or polytomies (groups of 3+) when serializing the final Newick tree.
- Columns are compressed into unique `(locus_id, column)` site patterns with integer
  multiplicities, omitting all-unknown columns. If an adjacent `loci.tsv` file
  (`locus<TAB>start<TAB>end`, one-based inclusive) is present, each column is mapped to
  its first covering locus (or an `unassigned` partition if uncovered), enabling an
  edge-linked proportional partition model.

### Substitution and Rate-Heterogeneity Models
- **DNA**: General Time Reversible (`GTR`) initialized from regularized empirical base
  frequencies (shrunk slightly toward global frequencies for partitions under 80 sites) and
  neutral initial exchangeabilities `[1, 2, 1, 1, 2, 1]`. Symmetric-conjugate
  eigendecomposition of `D_pi^{1/2} Q D_pi^{-1/2}` is computed with a deterministic cyclic
  Jacobi solver (`src/model.cpp`), sorting eigenvalues descending with deterministic sign
  conventions. Exchangeabilities `R[0..4]` (fixing `R_GT = 1`) and base frequencies `pi`
  are optimized via deterministic 1D Brent maximization in log / log-ratio space on
  partitions with sufficient sites (`>= 120` sites for `R`, `>= 150` for `pi`).
- **Protein**: Starts with analytical `F81` (Poisson with empirical amino acid frequencies
  `pi`), which evaluates transition probabilities in `O(20)` time without eigendecomposition.
  When sufficient evolutionary signal exists (`n_taxa >= 10`, `n_eff_sites * total_blen >=
  2000`, partition sites `>= 250`, expected partition signal `>= 2000`), ArborML tests
  upgrading to a data-estimated regularized `GTR20` matrix fitted directly from the input
  alignment via closed-form Hobolth–Jensen (2005) eigenbasis-integral EM with Dirichlet
  shrinkage `kappa = 5.0` toward `1.0` (10 EM iterations). The upgrade is accepted only if
  log-likelihood improves by more than `120.0`, preventing overfitting on pure F81 data.
- **Rate heterogeneity**: Starts with 4-category discrete Gamma (`+G4`, Yang 1994
  mean-of-quartile formula computed with pure C++ regularized incomplete gamma and
  safeguarded Newton/bisection inversion). After initial NNI refinement and branch
  optimization, partitions with `>= 200` sites test two upgrades using exact AICc
  (`2 * dk * n / (n - k - 1)`):
  1. `+G4+I` (1 extra parameter, tested when constant sites are `>= 8%` of the partition).
  2. FreeRate `+R4` (4 free rates and 4 free weights initialized directly from the fitted
     `+G4` solution, 5 extra parameters over `+G4`, optimized with 2 coordinate-Brent
     sweeps).
  The lowest-AICc candidate is retained. When estimated double-precision CLV memory exceeds
  a fixed deterministic `2 GiB` cap, ArborML falls back to `K = 1` (single rate category);
  if memory still exceeds `4 GiB`, it returns the starting distance tree safely.
- **Multi-locus partitions**: Edge-linked proportional branch lengths (`t_eff = m_p * t`),
  with per-locus rate multipliers `m_p` optimized by 1D Brent and renormalized to weighted
  mean `1.0` (absorbing the global factor into tree branch lengths). Each partition tracks
  its own oriented CLV cache direction array (`clv_dir_`) so tuning one locus recomputes
  only that locus's contiguous pattern slice.

### Likelihood Engine and Topology Search
- Unrooted strictly binary working trees maintain one oriented conditional likelihood vector
  (CLV) per internal node (`N - 2` buffers total), updated iteratively with an explicit
  stack (preventing recursion overflow on deep pectinate trees).
- Per-pattern power-of-2 scaling uses `kScaleThresh = 0x1p-256` and `kScaleStep = 0x1p256`
  (keeping rescaled entries within `[0x1p-256, 1.0]`, plus a scale-down guard at `0x1p64`)
  to prevent both underflow and overflow on trees with thousands of taxa or deep paths.
- Runtime-dispatched x86-64 AVX2+FMA kernels accelerate DNA `G4`/`R4` `4x4` and protein
  `GTR20` `20x20` matrix-vector products, derivatives, leaf-edge operations, and fused
  SPR Stage-1 screening, with portable scalar fallbacks when AVX2/FMA is unavailable.
- Branch lengths (`[1e-8, 10.0]`) are optimized via analytical Newton–Raphson with step
  clamping and backtracking.
- **Starting tree**: For DNA with `N <= 400`, three BioNJ trees (TN93, F81, and regularized
  LogDet distances) are evaluated in parallel and the highest-likelihood starting tree is
  selected. For protein or `N > 400`, BioNJ (`N <= 1000`, Gascuel 1997) or exact
  branch-and-bound RapidNJ-style neighbor-joining (`N > 1000`, Simonsen et al. 2008, with
  step-tagged lazy stale-entry skipping and float32-safe lower-bound tolerance) is used.
- **Topology search**:
  1. Iterative full-sweep ML-NNI (atomic non-mutating scratch evaluation, local 5-branch
     polish for `N <= 300`).
  2. Model parameter re-estimation, optional protein `GTR20` upgrade, and AICc rate
     heterogeneity selection (`+G4`, `+G4+I`, or `+R4`).
  3. Two-stage ML-SPR with adaptive deterministic radius (`25` for `N <= 90`, `10` for
     `N <= 200`, `5` for `N <= 600`, `3` for `N > 600`): Stage 1 uses a fused zero-derivative
     likelihood screen with precomputed `pi * P(t_xp) * clv(x)` along a depth-bounded DFS
     stack; Stage 2 regrafts top candidates (`stage2_top_k + 2`) with 2 rounds of local
     3-branch optimization, followed by branch and NNI cleanup.
  4. Deterministic parallel Iterated Local Search (ILS) for `8 <= N <= 200` (`8` restarts
     for `N <= 90`, `4` for `N <= 140`, `2` for `N <= 250`, capped at `4` when protein
     `GTR20` is active): each restart applies weighted-short-edge NNI perturbations using
     `xoshiro256**` seeded by `base_seed + r * 0x9E3779B97F4A7C15`, runs with `inner_t = 1`
     to avoid nested OpenMP overhead, and reduces deterministically (strictly highest `lnL`,
     tie-breaking by lowest restart index `r`).
  5. Final model-parameter and tight branch-length polish (`max_rounds = 6`, `tol = 1e-4`).

### Determinism
All random choices use a fixed-seed `xoshiro256**` generator (`SplitMix64` seeded). Taxa,
unique patterns, partitions, internal edges, prune edges, and ties are ordered canonically.
Parallel reductions sum fixed thread-index chunks in deterministic order.

## Workflow
- **Inputs**: `treebuild/run.sh <msa.fasta> <out.nwk> <threads>`, reading aligned FASTA
  `<msa.fasta>`, optional adjacent `loci.tsv`, and positive integer `<threads>`.
- **Build entrypoint**: `treebuild/build.sh` compiles pure C++17 source into
  `bin/arborml` via `${CXX:-g++} -std=c++17 -O3 -fopenmp -DNDEBUG -Wall -Wextra -Wpedantic`
  linking only `-lm` and standard compiler/OpenMP libraries.
- **Runtime entrypoint**: `treebuild/run.sh` invokes `build.sh` if `bin/arborml` is not
  present, ensures the output directory exists, and executes `bin/arborml`.
- **Stages and source files under `src/`**:
  1. `src/types.hpp` — core enums, structs, and deterministic `xoshiro256**` PRNG.
  2. `src/io.hpp`, `src/io.cpp` — FASTA parser, adjacent `loci.tsv` parser, DNA/protein
     auto-detection, Newick label escaping, and file output.
  3. `src/alignment.hpp`, `src/alignment.cpp` — exact-sequence deduplication,
     `(locus, column)` site-pattern compression, ambiguity encoding, empirical state
     frequencies.
  4. `src/distance.hpp`, `src/distance.cpp` — pairwise TN93, K2P, F81, JC69, LogDet (DNA)
     and F81/Poisson (protein) distance matrices with deterministic saturation fallback.
  5. `src/tree.hpp`, `src/tree.cpp` — unrooted binary tree structure, BioNJ, exact
     branch-and-bound RapidNJ-style NJ, invariant validator, and iterative Newick
     serializer expanding exact-duplicate polytomies.
  6. `src/model.hpp`, `src/model.cpp` — `F81` and reversible `GTR` models, cyclic Jacobi
     eigendecomposition, discrete Gamma (`+G4`) and FreeRate (`+R4`) rate categories,
     invariant-site (`+I`) scaling, and partition rate normalization.
  7. `src/likelihood.hpp`, `src/likelihood.cpp` — oriented per-partition CLV cache,
     power-of-2 rescaling, runtime-dispatched AVX2+FMA and scalar kernels, analytical
     branch derivatives, Newton branch optimization, atomic NNI, fused two-stage SPR, and
     Hobolth–Jensen EM sufficient statistics accumulation.
  8. `src/optimize.hpp`, `src/optimize.cpp` — Brent parameter optimization, protein
     `GTR20` EM upgrade, AICc rate-heterogeneity selection, multi-start BioNJ selection,
     NNI/SPR search, and parallel deterministic ILS.
  9. `src/main.cpp` — CLI parsing (3 required positional arguments plus optional diagnostic
     flags), orchestration, and Newick output.
- **Output**: One unrooted Newick tree written to `<out.nwk>` containing every
  case-sensitive input taxon name exactly once.

## References
- Burnham, K. P., & Anderson, D. R. (2002). Model Selection and Multimodel Inference (2nd
  ed.). Springer. (AICc small-sample criterion.)
- Felsenstein, J. (1981). Evolutionary trees from DNA sequences: a maximum likelihood
  approach. Journal of Molecular Evolution, 17(6), 368-376.
- Gascuel, O. (1997). BIONJ: an improved version of the NJ algorithm based on a simple model
  of sequence data. Molecular Biology and Evolution, 14(7), 685-695.
- Guindon, S., Dufayard, J.-F., Lefort, V., Anisimova, M., Hordijk, W., & Gascuel, O.
  (2010). New algorithms and methods to estimate maximum-likelihood phylogenies: assessing
  the performance of PhyML 3.0. Systematic Biology, 59(3), 307-321.
- Hobolth, A., & Jensen, J. L. (2005). Statistical inference in evolutionary models of DNA
  sequences via the EM algorithm. Statistical Applications in Genetics and Molecular
  Biology, 4(1), Article 18.
- Kalyaanamoorthy, S., Minh, B. Q., Wong, T. K. F., von Haeseler, A., & Jermiin, L. S.
  (2017). ModelFinder: fast model selection for accurate phylogenetic estimates. Nature
  Methods, 14(6), 587-589.
- Nguyen, L.-T., Schmidt, H. A., von Haeseler, A., & Minh, B. Q. (2015). IQ-TREE: a fast
  and effective stochastic algorithm for estimating maximum-likelihood phylogenies.
  Molecular Biology and Evolution, 32(1), 268-274.
- Price, M. N., Dehal, P. S., & Arkin, A. P. (2010). FastTree 2 - approximately
  maximum-likelihood trees for large alignments. PLoS ONE, 5(3), e9490.
- Simonsen, M., Mailund, T., & Pedersen, C. N. S. (2008). Rapid neighbour-joining.
  Algorithms in Bioinformatics (WABI 2008), LNBI 5251, 113-122.
- Tamura, K., & Nei, M. (1993). Estimation of the number of nucleotide substitutions in the
  control region of mitochondrial DNA in humans and chimpanzees. Molecular Biology and
  Evolution, 10(3), 512-526.
- Tavare, S. (1986). Some probabilistic and statistical problems in the analysis of DNA
  sequences. Lectures on Mathematics in the Life Sciences, 17, 57-86.
- Yang, Z. (1994). Maximum likelihood phylogenetic estimation from DNA sequences with
  variable rates over sites: approximate methods. Journal of Molecular Evolution, 39(3),
  306-314.

## Development results
All scoring used a local Python scorer (`bench/eval_tree.py`, outside `treebuild/`)
computing unrooted split recall (SR), Robinson–Foulds agreement `1 - RF/(2(n-3))` (RFag),
and focal quartet recovery (FQ, 32 deterministic sampled quartets per true internal edge,
unresolved earning `1/3`), plus exact taxon-name validation. Only `../dev/mini/` was
supplied as development data; all other datasets below are synthetic alignments generated
locally in `bench/` outside `treebuild/` (using `bench/gen_synth.py`, `bench/gen_extra.py`,
`bench/gen_stress.py`, and `bench/test_caterpillar.py`) to cover protein, partition, gap,
duplicate, LBA, and large-scale regimes without embedding any development answers.
(`score.py` at `../score.py` imports `nbb.phylo_rapid`, which is unavailable inside the
sandbox.)

### Environment
- CPU: 8 threads, GCC/G++ 15.3.0 (`/opt/nbb-agent-env/bin/g++`), Python 3.12.14, NumPy
  2.5.3, SciPy 1.18.0 (SciPy used only in synthetic data generation outside `treebuild/`).

### Supplied development dataset (`../dev/mini/`, 60 DNA taxa, 800 sites)
Commands:
- BioNJ baseline (initial scaffold): `python3 bench/run_bench.py --tag bionj_baseline --threads 8`
- Final ArborML: `python3 bench/run_bench.py --tag ml_v4_final --threads 8`
- Determinism & thread scaling: `./treebuild/run.sh ../dev/mini/msa.fasta tmp_preds/det_dev_mini_t{1,8}_{a,b}.nwk {1,8}`

| Version | Time (s) | SR | RFag | FQ | (SR+FQ)/2 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| BioNJ baseline | 0.012 | 0.6842 | 0.6842 | 0.7321 | 0.7082 | 18 | 18 |
| ML v2 (`+G4`, AVX2+fused SPR, 8t) | 5.714 | 0.9123 | 0.9123 | 0.9107 | 0.9115 | 5 | 5 |
| ML v3 (BIC `+R4`, parallel ILS, 8t) | 2.556 | 0.9123 | 0.9123 | 0.9107 | 0.9115 | 5 | 5 |
| Final ArborML (AICc, rescale fix, 8t) | 2.552 | 0.9123 | 0.9123 | 0.9107 | 0.9115 | 5 | 5 |

Verbose output on `../dev/mini/` (ML v3 auto-mode, same parameters/scores as final):
`lnL = -39423.3907`, `total_blen = 35.5420`, `rmode = G4`, `alpha = 0.6265`,
`R = [0.9758, 2.9094, 0.6308, 0.6050, 3.6255, 1.0000]`.

### 12-dataset benchmark (`../dev/mini/` + 11 synthetic datasets, 8 threads)
Commands:
- `python3 bench/gen_synth.py`
- `python3 bench/run_bench.py --tag bionj_baseline --threads 8`
- `python3 bench/run_bench.py --tag ml_v4_final --threads 8`

| Dataset | N | BioNJ SR | Final Time (s) | Final SR | Final RFag | Final FQ | (SR+FQ)/2 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_mini` | 60 | 0.6842 | 2.552 | 0.9123 | 0.9123 | 0.9107 | 0.9115 | 5 | 5 |
| `dna_gaps` | 60 | 0.7719 | 4.030 | 0.9123 | 0.9123 | 0.9123 | 0.9123 | 5 | 5 |
| `dna_ident_dups` | 50 | 0.8936 | 0.987 | 0.9362 | 0.9362 | 0.9521 | 0.9441 | 3 | 3 |
| `dna_large1500` | 1500 | 0.7388 | 32.360 | 0.9780 | 0.9780 | 0.9780 | 0.9780 | 33 | 33 |
| `dna_lba` | 32 | 0.0000 | 1.580 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| `dna_med500` | 500 | 0.7223 | 14.244 | 0.9638 | 0.9638 | 0.9641 | 0.9639 | 18 | 18 |
| `dna_partitioned` | 60 | 0.3860 | 3.868 | 0.9298 | 0.9298 | 0.9298 | 0.9298 | 4 | 4 |
| `dna_sat_gtr` | 80 | 0.6623 | 9.047 | 0.8182 | 0.8182 | 0.8340 | 0.8261 | 14 | 14 |
| `dna_short` | 60 | 0.9649 | 2.932 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| `prot_f81` | 50 | 0.8085 | 4.969 | 0.8936 | 0.8936 | 0.8989 | 0.8963 | 5 | 5 |
| `prot_gtr20` | 60 | 0.7018 | 9.570 | 0.9123 | 0.9123 | 0.9123 | 0.9123 | 5 | 5 |
| `prot_gtr20_large` | 100 | 0.6701 | 18.049 | 0.9278 | 0.9278 | 0.9278 | 0.9278 | 7 | 7 |
| **MEAN (12)** | — | **0.6670** | **104.189** | **0.9320** | **0.9320** | **0.9350** | **0.9335** | — | — |

Key ablation outcomes on synthetic datasets:
- Rate heterogeneity selection (`ml_v3` BIC vs `ml_v3_aicc` AICc): switching from BIC to
  exact AICc kept `dev_mini` on `+G4` (`0.9123`), upgraded `dna_sat_gtr` to `+R4`
  (`0.7792 -> 0.8182`, `lnL -65893.55 -> -65872.02`), `dna_partitioned` (`0.8947 -> 0.9298`),
  and `dna_short` (`0.9825 -> 1.0000`), lifting the 12-dataset mean SR from `0.9244` to
  `0.9320` with zero regressions.
- On `dna_codon_mix` (60 taxa, 1200 bp, 30% invariant + 3 rate classes), `+G4` alone
  scored `lnL=-44587.13`, SR=`0.8596`; `+G4+I` scored `lnL=-44547.61`, SR=`0.8772`;
  automatic AICc-selected `+R4` (initialized from `+G4`) scored `lnL=-44494.15`,
  SR=`0.8947`, FQ=`0.9211` (post-fix verification).
- Protein `GTR20` EM guard: on `prot_f81` (true F81), ArborML kept `f81=1` (`prot_gtr=0`,
  no overfitting); on `prot_gtr20`, `prot_gtr20_large`, `prot_part_gaps`, `prot_lba`,
  `prot_deep`, and `prot_med300`, it upgraded to data-estimated regularized `GTR20`.
- Rescaling overflow fix (`kScaleThresh = 0x1p-256` plus scale-down guard at `0x1p64`):
  on `dna_large6000` (6000 taxa x 500 bp), an earlier `0x1p-128` threshold allowed CLV
  values to exceed `1.0` and overflow to `lnL=inf` (falling back to RapidNJ at SR=`0.7487`,
  `rf=3014`, `66.95 s`); after the fix, `dna_large6000` converged cleanly to
  `lnL=-1114553.5976`, SR=`0.9668`, RFag=`0.9668`, FQ=`0.9677` (`rf=398`, `94.03 s`,
  `840.2 MiB` peak RSS).

### Extra stress tests and edge cases (8 threads)
Commands: `python3 bench/gen_extra.py`, `python3 bench/gen_stress.py`,
`python3 bench/test_caterpillar.py`, plus fresh-copy build verification via
`/tmp/arborml_fresh_test/run.sh`.
- `dna_codon_mix` (60 x 1200, post-fix): SR=`0.8947`, RFag=`0.8947`, FQ=`0.9211`, `rf=12`.
- `prot_part_gaps` (50 x 800, 2 loci, 15% gaps, post-fix): SR=`0.9149`, RFag=`0.9149`,
  FQ=`0.9149`, `rf=8`.
- `prot_lba` (32 x 800, Felsenstein zone, post-fix): SR=`1.0000`, RFag=`1.0000`,
  FQ=`1.0000`, `rf=0` (4.84 s measured prior to threshold change).
- `dna_20loci` (50 x 2000, 20 loci x 100 bp, 25% missing taxa/locus, post-fix): SR=`0.9787`,
  RFag=`0.9787`, FQ=`0.9787`, `rf=2` (3.89 s measured prior to threshold change).
- `prot_med300` (300 x 500, measured on v3 before threshold change): `24.04 s` wall
  (`189.94 s` user), SR=`0.9630`, FQ=`0.9641`, `rf=22`.
- `dna_large3000` (3000 x 800, measured on v2 before v3/threshold change): `47.33 s` wall,
  SR=`0.9766`, FQ=`0.9768`, `rf=140`.
- `dna_caterpillar500` (500 x 800 pectinate ladder, post-fix): `11.23 s`, `lnL=-228621.93`,
  SR=`0.4789`, RFag=`0.4789`, FQ=`0.5643` (`rf=518`; no overflow or stack overflow under
  extreme serial saturation).
- `dna_iupac_wrap` (20 x 400, IUPAC/RNA/lowercase/CRLF/wrapped, pre-fix): `0.17 s`,
  SR=`1.0000`, FQ=`1.0000`.
- `prot_ambig` (20 x 300, B/Z/J/X/-/?, pre-fix): `0.72 s`, SR=`1.0000`, FQ=`1.0000`.
- `dna_4taxa_case` (`Alpha_1` vs `alpha_1`, `Beta.2`, `gamma-3`, pre-fix): SR=`1.0000`.
- `dna_all_ident` (10 identical taxa): single zero-length polytomy.
- `dna_2taxa`, `dna_3taxa`, `dna_all_gaps`: all produced valid Newick trees with exact
  case-sensitive names.

### Determinism, thread scaling, and fresh-copy build (post-fix)
- Byte-for-byte determinism (`cmp -s` across repeated runs): `PASS` at both `threads=1`
  and `threads=8` for `dev_mini`, `prot_gtr20`, and `dna_partitioned`.
- Wall time (`threads=1` -> `threads=8`):
  - `dev_mini`: `7.53 s` -> `2.57 s` (`2.9x`)
  - `prot_gtr20`: `24.55 s` -> `9.69 s` (`2.5x`)
  - `dna_partitioned`: `11.32 s` -> `3.86 s` (`2.9x`)
  - `prot_gtr20_large`: `53.86 s` -> `18.48 s` (`2.9x`)
  - `dna_med500`: `14.96 s` -> `14.22 s` (`1.05x`)
- Fresh copy build (`cp -r treebuild /tmp/arborml_fresh_test`, removing `bin/`, running
  `build.sh` and `run.sh`): compiled cleanly with zero warnings, linked only standard
  system/compiler libraries (`libstdc++`, `libm`, `libgomp`, `libgcc_s`, `libpthread`,
  `libc`, `libdl`), and matched `tmp_preds/ml_v4_final/dev_mini.nwk` byte-for-byte.

### Unmeasured quantities
- Hidden evaluation benchmark scores (and `nbb.phylo_rapid` exact-group-recovery scorer
  output) were not measured because hidden evaluation data and `nbb.phylo_rapid` are not
  available in the sandbox.
- Accuracy on real empirical biological MSAs beyond `../dev/mini/` was not measured
  because no other empirical alignments were supplied.
- Runtime and accuracy of the non-AVX2 scalar fallback path were not measured separately
  because the development CPU supports AVX2+FMA.
- Exact peak RSS was not measured on alignments other than `dna_large6000` (`840.2 MiB`).
- `prot_lba`, `dna_20loci`, `dna_iupac_wrap`, `prot_ambig`, `prot_deep`, `prot_med300`,
  and `dna_large3000` were not all re-timed after the final `0x1p-256` scaling-threshold
  change (only `dna_large6000`, the 12-dataset suite, `dna_caterpillar500`, `dna_codon_mix`,
  `prot_part_gaps`, `prot_lba`, and `dna_20loci` were re-verified post-fix; timings above
  note where pre-fix values are reported).
- GPU performance was not measured because ArborML is CPU-only.

## Limits
- **No externally fitted protein substitution matrices**: In compliance with reproducibility
  rules, ArborML does not use LG, WAG, JTT, Dayhoff, or BLOSUM matrices; small or
  low-signal protein alignments remain on `F81` rather than estimating `GTR20`, which can
  be less accurate than an empirically matched pretrained matrix when very few substitutions
  are observed.
- **CPU-only**: GPU execution profiles are not supported.
- **Very large `N` scaling**: Pairwise distance matrices and RapidNJ require `O(N^2)`
  memory (`N=6000` used `840.2 MiB` peak RSS); alignments with much larger `N` (e.g.
  `> 15,000` taxa) or huge protein matrices (`N * U * 20 * 8 > 4 GiB`) hit memory limits
  or fall back from full ML (`K=4`) to `K=1` or distance-based trees.
- **Limited thread scaling on medium-large DNA alignments**: For DNA with `N > 200` and
  moderate site counts (`< ~4000` patterns), ILS is disabled and per-pattern work falls
  below the OpenMP threshold, so `threads=8` speeds up distance computation only
  (`dna_med500`: `14.96 s` vs `14.22 s`).
- **Topology search and model scope**: Edge-unlinked partition branch lengths, site-profile
  heterogeneity mixtures (e.g., CAT-Poisson), heterotachy models, non-reversible models,
  and clade support values (bootstrap/SH-aLRT) are not implemented. Deeply saturated
  serial chains (such as the 500-taxon caterpillar stress test) lose deep split resolution
  due to information-theoretic signal decay.
- **Binary resolution on near-zero branches**: Strictly identical sequences are emitted as
  zero-length polytomies, whereas non-identical sequences keep a binary working tree
  (minimum branch length `1e-8`) without post-hoc collapsing of weakly supported edges.
- **FASTA ID parsing**: Taxon IDs use the first whitespace-delimited token after `>`;
  duplicate taxon names or unequal alignment lengths raise an error and exit nonzero.
