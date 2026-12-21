# Quillwort 0.1.0 — consistency-based protein multiple sequence aligner

## Algorithm

Quillwort is a progressive, consistency-based protein aligner in the family of
probabilistic-consistency methods (ProbCons-style). Everything is implemented
from scratch in one C++17 file, `src/msa.cpp`, with only the C++ standard
library (std::thread for parallelism). No external aligner, library, or
published substitution matrix is used.

### Default ("full") mode

1. **Pair-HMM posteriors.** Every pair of sequences goes through a five-state
   pair HMM: one match state, plus short and long insert states for each
   sequence (two geometric gap-length regimes). Forward and backward run in
   linear space with per-row scaling. Match emissions are odds
   p(a,b)/(q(a)q(b)) and insert emissions are 1, so the background cancels.
   The result is the posterior probability P(x_i ~ y_j) for every residue
   pair. Entries of at least 0.01 are kept in sparse row-compressed matrices.
   Characters outside the 20 standard amino acids get a neutral odds of 1.
2. **Distances and guide tree.** The expected accuracy of a pair is its
   maximum-expected-accuracy (MEA) path score (Needleman–Wunsch on the dense
   posteriors, gaps free) divided by the shorter length. UPGMA (average
   linkage, deterministic lowest-index tie-breaking) clusters 1 − accuracy
   to build the guide tree.
3. **Consistency transformation.** Two rounds of
   P'(x,y) = (2·P(x,y) + (N−2)/|Z'| · Σ_{z∈Z'} P(x,z)·P(z,y)) / N
   on the sparse matrices, cut at 0.01 again after each round. Z' is every
   other sequence, unless the estimated cost (pairs × mean length × 64)
   exceeds 1.2e10 multiply-adds per round. In that case Z is an evenly spaced
   subset of the guide-tree leaf order.
4. **Progressive alignment.** Profiles merge in guide-tree order. The score of
   a column pair is the weighted sum w_a·w_b·P'(a_i, b_j) over all residue
   pairs in the two columns. The sequence weights w are ClustalW-style: each
   guide-tree edge length (UPGMA merge heights) is shared equally among the
   leaves below it. Weights are normalized to mean 1 and clamped to
   [0.05, 5]. Needleman–Wunsch maximizes the summed score with no
   gap penalty. Ties prefer diagonal, then up, then left, so zero-score
   stretches are lined up instead of staggered.
5. **Iterative refinement.** A fixed-seed xorshift64 generator makes 100
   random bipartitions; the count is capped by a work budget of 6e9
   multiply-adds. Each half is extracted (all-gap columns removed) and the
   halves are realigned with the same MEA profile alignment. The current
   alignment is always a feasible path, so the cross-group posterior sum
   never decreases.

Score accumulation in profile alignment is split by blocks of profile-A
columns, so every cell is summed in the same order whatever the thread
count. Output is therefore identical for any thread count (verified below).

### Large-input ("fast") mode

Fast mode is used when N > 300, or when the all-pairs sum of DP cells exceeds
3e10, or when N·ΣL exceeds 3e7 (a proxy for sparse-matrix memory of about
2–3 GB). It works as follows:

- **Guide tree.** Each sequence is embedded by its expected-accuracy distance
  (same pair HMM) to m = 32 anchors (16 if N > 5000). Anchors are picked by
  farthest-point sampling on fractional common 2-mer distance. Then UPGMA,
  using the O(N²) nearest-neighbour-chain algorithm, runs on Euclidean
  embedding distance plus 0.01 × 2-mer distance.
- **Merges.** At each merge, up to 4 representatives per profile are chosen
  by greedy column coverage. Pair-HMM posteriors are computed for those
  representative pairs only and used as column-pair scores in the same MEA
  merge.
- **No consistency and no refinement.**
- **Very large inputs.** If N > 20000, the tree is replaced by sequential
  addition, longest sequence first.

### Parameters and their provenance

`src/hmm_params.h` holds all model constants. `tools/fit_hmm_params.py`
generated it from the supplied development references (`dev/mini`, 8
BAliBASE RV11 families) and nothing else:

- residue background frequencies from the unaligned `in.fasta` residues;
- the symmetric 20×20 joint match distribution, counted from the 18,101
  residue pairs that share a core (uppercase) reference column and smoothed
  with 1000 pseudocounts spread as q(a)q(b);
- from the 3,575 gap runs in pairwise projections of the references:
  - the gap-opening rate after a match (0.053);
  - a two-component geometric mixture of gap lengths, fitted by EM: 86.7% short
    runs with extension 0.68 and 13.3% long runs with extension 0.95;
  - the first-state distribution.

Runtime knobs (`--temp`, `--gapscale`, `--extscale`, `--cons`, `--refine`,
`--cutoff`, `--ens`, `--fast`, `--noweights`, `--consweights`, `--params`)
exist for development. The
defaults are temperature 1, scales 1, 2 consistency rounds, 100 refinement
iterations and cutoff 0.01, and `run.sh` passes none of these flags.

## Workflow

- **Inputs.** `run.sh <in.fasta> <out.afa> <threads>`. FASTA headers are kept
  verbatim. Within sequence lines, whitespace and the gap symbols `-.~+#` are
  dropped and every other character is kept as a residue, with its case
  unchanged.
- **Build.** `build.sh` compiles `src/msa.cpp` together with `src/hmm_params.h`
  into `bin/quillwort` (g++ -O3, static libstdc++). `run.sh` calls `build.sh`
  itself if the binary is missing.
- **Stages in `src/msa.cpp`.**
  1. `read_fasta`.
  2. Mode choice in `main`.
  3. Full mode:
     - `pair_posterior` (forward/backward, threaded over pairs);
     - `mea_score_dense` and `sparsify`;
     - `upgma` and `tree_weights`;
     - `leaf_order` (subset Z) and `consistency_round` (threaded over pairs);
     - `align_profiles` / `merge_with_scores` along the tree;
     - `refine`.
  4. Fast mode:
     - `kmer_distances` and `anchor_tree`;
     - `upgma_nnchain`;
     - `align_profiles_sampled` (calls `pick_reps`).
  5. `write_alignment`.
- **Output.** Aligned FASTA at `<out.afa>`, rows in input order, one line per
  sequence, `-` as the gap character, every row the same width.
- **Parameter provenance (not used at build or run time).**
  `tools/fit_hmm_params.py <dev_dir> <out.h|out.txt> [families...]`.

## References

- C. B. Do, M. S. P. Mahabhashyam, M. Brudno, S. Batzoglou (2005). ProbCons:
  Probabilistic consistency-based multiple sequence alignment. Genome Research
  15:330–340. The overall design comes from here: pair-HMM posteriors,
  consistency transformation, MEA progressive alignment and random-bipartition
  refinement.
- C. Notredame, D. G. Higgins, J. Heringa (2000). T-Coffee: a novel method for
  fast and accurate multiple sequence alignment. J. Mol. Biol. 302:205–217.
  Source of the consistency idea.
- Y. Liu, B. Schmidt, D. L. Maskell (2010). MSAProbs. Bioinformatics
  26:1958–1964. Source of the idea of combining posterior sources; tried as
  the `--ens` option and not enabled.
- R. Durbin, S. Eddy, A. Krogh, G. Mitchison (1998). Biological Sequence
  Analysis. Cambridge University Press. Source of pair-HMM forward/backward
  and posterior decoding.
- F. Murtagh (1983). A survey of recent advances in hierarchical clustering
  algorithms. Computer Journal 26:354–359. Source of the
  nearest-neighbour-chain UPGMA.
- F. Sievers et al. (2011). Clustal Omega. Mol. Syst. Biol. 7:539. Source of
  the idea of embedding sequences by distances to seed sequences (mBed); here
  it is used with expected-accuracy distances.
- J. D. Thompson, P. Koehl, R. Ripp, O. Poch (2005). BAliBASE 3.0. Proteins
  61:127–136. Format of the development data.

No code was copied from any of these tools. Parameters come only from the
supplied development data.

## Development results

### Setup

- **Data.** All measurements use the 8 supplied families in `../dev/mini`
  (BAliBASE RV11, BB11001–BB11008, 4–14 sequences, 52–540 residues), scored
  with `../score.py` (`score_run`).
- **Machine.** AMD EPYC 7543 node, 8 threads allotted.
- **Helpers.** The scripts live outside the tool directory, in `work/devtmp/`,
  and are not shipped.
  - `sync_build.sh` copies `align/` to a scratch copy and runs `build.sh`
    there.
  - `evaluate.py <dev> <outdir> <binary> <threads> [flags]` runs the binary
    on each family's `in.fasta`, writes `<outdir>/<fam>/out.afa`, times each
    run and calls `score.score_run`.
  - `loo_eval.py` does the same, but for each test family it first refits
    the parameters on the other 7 families
    (`python3 align/tools/fit_hmm_params.py ../dev/mini devtmp/loo/<fam>.txt
    <7 other families>`) and passes them with `--params`.

### Commands

```
bash devtmp/sync_build.sh
python3 devtmp/evaluate.py ../dev/mini devtmp/final_ins8 devtmp/tool/bin/quillwort 8
python3 devtmp/evaluate.py ../dev/mini devtmp/final_ins1 devtmp/tool/bin/quillwort 1
python3 devtmp/loo_eval.py ../dev/mini devtmp/final_loo devtmp/tool/bin/quillwort 8
python3 devtmp/loo_eval.py ../dev/mini devtmp/final_loo_nw devtmp/tool/bin/quillwort 8 --noweights
python3 devtmp/loo_eval.py ../dev/mini devtmp/final_fast devtmp/tool/bin/quillwort 8 --fast
python3 devtmp/loo_eval.py ../dev/mini devtmp/final_c0 devtmp/tool/bin/quillwort 8 --cons 0 --refine 0
```

### Results (final defaults)

| Setting | mean TC | mean SP | total wall time (8 families) |
|---|---|---|---|
| In-sample: shipped parameters, which were fitted on all 8 families; 8 threads | 0.521 | 0.752 | 0.37 s |
| In-sample, 1 thread (output byte-identical to 8 threads) | 0.521 | 0.752 | 0.82 s |
| Leave-one-family-out parameters, 8 threads (the honest estimate) | 0.513 | 0.738 | 0.36 s |
| Leave-one-out, without sequence weights (`--noweights`) | 0.511 | 0.732 | 0.37 s |
| Leave-one-out, no consistency, no refinement | 0.463 | 0.699 | 0.08 s |
| Leave-one-out, forced fast mode (no weights) | 0.427 | 0.655 | 0.19 s |

Per family (leave-one-out, TC / SP):

| Family | TC | SP |
|---|---|---|
| BB11001 | 1.000 | 1.000 |
| BB11002 | 0.000 | 0.750 |
| BB11003 | 0.595 | 0.718 |
| BB11004 | 0.440 | 0.622 |
| BB11005 | 0.216 | 0.611 |
| BB11006 | 0.479 | 0.565 |
| BB11007 | 0.662 | 0.851 |
| BB11008 | 0.714 | 0.786 |

The largest family, BB11005 (14 × ~400), takes 0.13 s with 8 threads and
0.43 s with 1 thread. Peak RSS is about 15 MB (`/usr/bin/time`).

### Development decisions (leave-one-out TC / SP)

All of these differences are within about ±0.01, which is noise for 8
families. Defaults were kept simple rather than tuned to the noise. Unless
marked otherwise, these scans used the earlier fit with emission
pseudocount 400 and were run before sequence weights were enabled.

- **Consistency rounds.**
  - 0 rounds: 0.478 / 0.722.
  - 1 round: 0.506 / 0.727.
  - 2 rounds: 0.509 / 0.727 (pseudocount 400).
  - 3 rounds: 0.502 / 0.714.
- **Refinement iterations.** 0 iterations: 0.509 / 0.725. 300 iterations:
  0.499 / 0.727.
- **Emission temperature.** 0.8: 0.505. 0.9: 0.510. 1.1: 0.506. 1.25: 0.490.
- **Gap-open scale.** 0.5: 0.462. 2: 0.498.
- **Extension scale.** 0.7: 0.502. 1.4: 0.513.
- **Sparse cutoff.** 0.005: 0.509. 0.02: 0.504.
- **Emission pseudocount mass.** 100: 0.506 / 0.726. 400: 0.509 / 0.727.
  1000: 0.511 / 0.732 (adopted). 3000: 0.516 / 0.730.
- **Counting all aligned pairs instead of core pairs only:** 0.511 / 0.719.
- **Guide tree from 2-mer distances instead of expected accuracy.** With
  consistency and refinement: 0.491 / 0.714. Without them it is much worse:
  0.236 / 0.545.
- **Fast-mode guide tree.** The anchor embedding raised forced fast mode from
  0.236 (plain 2-mer tree) to 0.435. With the final pseudocount-1000
  parameters it scores 0.427.
- **Sequence weights (pseudocount-1000 fit).** On: 0.513 / 0.738. Off:
  0.511 / 0.732. Enabled, because of the literature support for redundant
  subfamilies and the small gain on BB11005/BB11006.
- **Tree weights on the intermediate sequences in consistency
  (`--consweights`, weights on).** 0.514 / 0.737 against the default
  0.513 / 0.738, so it is not enabled.
- **Posterior ensemble with a second HMM variant (`--ens`, pseudocount-1000
  fit, weights off).** Results ranged from 0.500 to 0.516 TC at twice the HMM cost, so it
  is not enabled.

### Validity and determinism checks

These inputs were built only from subsets of BB11002. Each produced a valid
alignment according to the scorer's `_prediction` check:

- 1 sequence;
- 2 sequences;
- mixed lowercase;
- an empty sequence;
- a sequence of only `X B Z *`;
- inputs containing `-` and `.`;
- a duplicated sequence under another name.

Output md5 was identical for 1, 3 and 8 threads and across repeated runs, in
both full and fast mode.

### Not measured

The rules allow only supplied development inputs, and there is no large
family among them. So the following were **not measured**:

- runtime and memory on families larger than 14 sequences or longer than
  540 residues;
- fast mode on genuinely large inputs;
- the consistency-subset path;
- quality on other BAliBASE categories (RV12–RV50) or other benchmarks.

The following are estimates, not measurements:

- **Per-cell cost.** About 11 ns per DP cell for forward + backward + MEA on
  one thread, derived from BB11005.
- **N = 140 sequences of length 500:** roughly 15–40 s with 8 threads.
- **Full-mode memory:** about N² × mean length × 84 bytes.

## Limits

- **Scaling.** Full mode costs O(N² L²) time for the HMM, O(N² L) memory for
  the sparse posteriors and O(N³ L) for consistency (bounded by the subset
  budget). Inputs beyond about 300 sequences, or about 3e7 for N·ΣL, switch
  to fast mode, which has no consistency and no refinement. In development
  fast mode lost about 0.08 TC.
- **Parameters.** They were fitted on only 8 very divergent RV11 families
  (about 18k residue pairs). They may be sub-optimal for closely related
  sequences, and leave-one-out shows mild overfitting (TC 0.521 in-sample vs
  0.513 leave-one-out).
- **Over-alignment.** Gap-free MEA scoring plus diagonal tie-breaking deliberately
  aligns low-confidence regions. That favours SP/TC recall over precision in
  non-core regions.
- **Repeated domains.** The HMM is global and has no repeat awareness. In
  BB11002, 1ov3_A carries two SH3 domains. Quillwort aligned the first one
  with the family, while the reference uses the second, so every core column
  of that family fails (TC 0, SP 0.75).
- **Wildcards.** Non-standard residue letters get a neutral score.
  Nucleotide input is not supported.
- **Profiles.** Only one execution profile is declared: CPU, protein. There
  is no GPU path.
