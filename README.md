# CAIANIELLO-NET

**A Reproducible Binary Recurrent Neural Architecture for Exploratory Keyed Compression**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25010287.svg)](https://doi.org/10.5281/zenodo.25010287)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Linux reproducibility](https://github.com/EkodeckStephane/CAIANIELLO-NET/actions/workflows/replay.yml/badge.svg)](https://github.com/EkodeckStephane/CAIANIELLO-NET/actions/workflows/replay.yml)
[![Release](https://img.shields.io/github/v/release/EkodeckStephane/CAIANIELLO-NET)](https://github.com/EkodeckStephane/CAIANIELLO-NET/releases)

Research software and reproducibility package for CAIANIELLO-NET, version 1.0.0. The associated study investigates how driven binary Caianiello-type neurons can implement nonlinear transformations in a fixed-key compression heuristic. It combines exact integer arithmetic, a four-delay recurrent state, mathematical characterization, controlled ablations and reproducible experiments.

## Contents

- [Scientific objectives](#scientific-objectives)
- [Architecture and reference profile](#architecture-and-reference-profile)
- [Scientific contributions](#scientific-contributions)
- [Experimental design](#experimental-design)
- [Principal results](#principal-results)
- [Targeted supplementary analyses](#targeted-supplementary-analyses-current-manuscript)
- [Final matched-neuron and trajectory diagnostics](#final-matched-neuron-and-trajectory-diagnostics)
- [Repository map](#repository-map)
- [Installation and quick start](#installation-and-quick-start)
- [Full reproduction](#full-reproduction)
- [Result files and interpretation](#result-files-and-interpretation)
- [Validation and integrity](#validation-and-integrity)
- [Scientific scope and limitations](#scientific-scope-and-limitations)
- [Versioning, archiving and citation](#versioning-archiving-and-citation)
- [License and dependencies](#license-and-dependencies)
- [Support and contributions](#support-and-contributions)

## Scientific objectives

The central research question is how an explicit delayed neuronal recurrence contributes to the behavior of a deterministic 512-to-256-bit keyed compression mapping. The study characterizes the effect of recurrent memory on diffusion and Boolean interactions, the relationship between local threshold properties and integrated behavior, and the conditions for augmented-state coalescence.

The benchmark is a **single-block fixed-key mapping**, rather than a variable-length coding algorithm. The same key is held constant across messages in the message-avalanche and statistical-stream experiments; key sensitivity is investigated in a separate cohort. The mapping has a nominal input/output length ratio of 2:1. This is dimensional compression, not lossless source coding or a rate-distortion claim.

## Architecture and reference profile

| Parameter | Reference configuration |
|---|---|
| Message | 512 bits (64 bytes) |
| Key | 512 bits (64 bytes) |
| Output | 256 bits (32 bytes) |
| Driven binary neurons | 256 |
| Own delays per neuron | Four |
| Additional historical taps | Two nearest-neighbor taps from the most recent bank |
| Historical memory | 1,024 bits |
| Main state | Two 256-bit halves |
| Augmented state | 1,536 bits |
| Primary profile | Eight rounds |
| Extended analysis | Twelve and twenty-four rounds |
| Arithmetic | Exact integer and Boolean operations |
| Input convention | Bytes and bits MSB-first |

```mermaid
flowchart TD
    M["512-bit message M"] --> I["M XOR K"]
    K["512-bit fixed key K"] --> I
    K --> S["Deterministic parameter schedule"]
    I --> X["Main state: A and B"]
    I --> H["Four history banks"]
    X --> U["Permutation and linear mixing of B"]
    S --> U
    S --> N["256 driven threshold neurons"]
    U --> N
    H --> N
    N --> Y["Synchronous output y"]
    Y --> H2["Shift and update history"]
    Y --> T["Feistel-type state update"]
    X --> T
    H2 --> NEXT["Next round"]
    T --> NEXT
    NEXT --> P["At checkpoint R: state fold and message feedforward"]
    M --> P
    P --> L["Invertible linear output map"]
    L --> O["256-bit output"]
```

The initial main state is A || B = M XOR K. The four history banks are initialized to A, B, rot7(A), rot7(B). Each round derives a current drive from the permuted right half, its rotations by 1 and 7, and a key-dependent mask. The six historical coefficients are signed unit weights; the current drive has weight 3. Inputs are bipolarized as 2x-1 and the threshold is strictly positive. The weighted sum is odd and lies between -11 and +11, enabling exact deterministic evaluation. Outputs are computed synchronously before updating either state or memory.

The round swaps the halves and XORs the permuted neuronal output into the new right half. The history shifts by one bank. At the output, the two state halves are XORed with both message halves; the final map is W XOR rot168(W) XOR rot248(W). The memory is reset for each message. The key schedule derives all 24 rounds of parameters even for the primary eight-round profile. The message-processing rounds use the threshold network as their nonlinear component; the key schedule has its own specified byte substitution. Full bit ordering, permutation conventions, signs, biases, schedule transitions and encoding are defined in [docs/SPECIFICATION.md](docs/SPECIFICATION.md).

## Scientific contributions

1. An exactly specified binary recurrent compression heuristic with independent reference and accelerated implementations.
2. A characterization of the joint fourth-order Boolean interaction of the four own delays, including its relation to admissible affine message restrictions at the initial checkpoint.
3. Controlled measurements of the contribution of recurrent history updates, alongside shallow, frozen, parity, alternative nonlinear and memoryless controls.
4. An analysis of the trade-off between local temporal interaction, current-input influence and integrated diffusion.
5. A characterization of augmented-state coalescence and its persistent effect on output differences, complemented by full message and key sensitivity matrices.
6. A reproducibility protocol with deterministic fixtures, frozen numerical summaries, array fingerprints and official NIST STS cross-validation.

## Experimental design

| Campaign | Design | Main artifacts |
|---|---|---|
| Message sensitivity (SAC) | 16 fixed keys; 128 messages/key; all 512 message-bit flips; checkpoints 8, 12, 24 | `sac_*.npz`, summaries |
| Key sensitivity | 16 separate reference keys; 128 messages/key; all 512 key-bit flips; complete schedule regeneration | `key_*.npz`, summaries |
| Structured messages | 16 further keys; 2,048 messages: equal/complementary halves, one- and two-bit sparse messages | Structured summary |
| Temporal interactions | Eight fresh keys; 128 messages; 64 sampled bit pairs/message; affine cubes and conditional interventions | Q04 summary |
| Local temporal sensitivity | Eight confirmation keys; controlled current-input weights and history readouts | Temporal-tradeoff summaries |
| SPN comparison | Matched production cohorts, corrected full-width SPN with and without neuronal feedback | SPN comparison and runtime |
| Output statistics | Four fixed keys; 100 sequences of 1,000,000 bits per key | 400 million bits, official STS results |

The two primary cohorts each comprise 1,048,576 single-bit perturbations per architecture plus 2,048 baseline evaluations. Six configurations are evaluated under common fixtures: the reference Caianiello network, frozen memory, shallow memory, alternative nonlinear recurrence, memoryless threshold rule and linear parity recurrence. The separate SPN study uses matched keys and messages. The harness uses domain-separated SHAKE256 fixtures and SHA-256 for artifact integrity; these tools are external to the compression mapping.

## Principal results

### Full message and key sensitivity

| Reference checkpoint | Mean changed message-output bits | Mean changed key-output bits | Message SAC MAE per key |
|---|---:|---:|---:|
| R8 | 49.9719% | 49.9946% | 3.5200% |
| R12 | 49.9844% | 50.0002% | 3.5219% |
| R24 | 49.9849% | 50.0033% | 3.5218% |

For 128 independent Bernoulli(0.5) observations per cell, the expected absolute sampling deviation is approximately 3.5193 percentage points. This is a finite-sample reference, not a cryptographic guarantee. Full matrices of 512 input positions by 256 output positions and Hamming-weight distributions complement these averages. See [results/summary.csv](results/summary.csv).

### Recurrent memory and temporal interactions

The independent eight-key replication compares the reference network with an otherwise matched frozen-memory control. At eight rounds, mean mixed-derivative error is 2.5687% versus 27.109% (about 90.5% relative reduction). Other nonlinear controls achieve similar errors; the experiment identifies the contribution of history updating within the reference design.

The four own delays can contribute jointly to a fourth-order Boolean derivative. The local threshold result follows from established Boolean threshold-function theory. The integrated analysis examines its manifestation in the compressed output and distinguishes admissible message cubes from interventions on internal state. After four complete memory updates, the conditional experiment observes joint interactions in 128/192 contexts at R5 and 124/192 at R8 for the reference rule, versus zero for the tested shallow and alternative nonlinear rules. These are conditional observations, not a universal separation from all recurrent networks.

The weight/readout study documents the trade-off between stronger local temporal interactions and sensitivity to the current input. See [results/summary_Q04.json](results/summary_Q04.json) and [results/temporal_tradeoff/](results/temporal_tradeoff/).

### Trajectory coalescence and comparisons

The augmented-state analysis characterizes equality of the main state and the last four neuronal outputs. In the single-bit message perturbation experiments, 230 of 1,048,576 uniform-message cases and 224 of 1,048,576 structured-message cases coalesce internally. The linear message feedforward retains a Hamming-weight-three output difference after coalescence. These cases persist at extended checkpoints and are distinct from output collisions.

The matched nonlinear recurrence, memoryless control and corrected SPN provide reference comparisons. Their observed low-weight tails and diffusion rates are included in the released numerical summaries. The median NumPy processing times at R8 for batches of 512 messages were approximately 11.03 ms for the reference and 11.20 ms for the full corrected SPN on the measured Linux platform, excluding parameter generation. These timings are descriptive and depend on the environment.

### NIST SP 800-22 statistical assessment

Four separate fixed-key streams contain 400 sequences of one million bits in total. Both an independent implementation and the supplied NIST STS 2.1.2 software were executed. All fifteen test families are represented.

| Measure | Observed |
|---|---:|
| Key/subtest assessments | 752 |
| Assessments meeting both nominal criteria | 735 |
| Proportion flags | 17 |
| Uniformity flags | 0 |
| Applicable individual decisions compared | 71,638 |
| Individual decision disagreements at alpha = 0.01 | 0 |

The two implementations differ numerically for overlapping-template probabilities. Random-excursions applicability is handled separately. The flags are reported in full, accounting for the number of assessments and nominal thresholds. These results describe output statistics and support reproducibility; cryptographic security requires separate analysis. See [official summary](results/nist/summary_official.json) and [all per-subtest results](results/nist/per_subtest_official.csv).

## Targeted supplementary analyses (current manuscript)

The primary eight-round construction remains unchanged. The following post hoc diagnostics extend the published v1.0.0 research artifact without moving the archived release tag.

| Diagnostic | Result |
|---|---|
| Local Walsh nonlinearity, biases -2/0/+2 | a=1: 29/44/29; a=3: 23/14/23; a=5: 7/2/7 |
| Factorial temporal diagnostic | 16 fresh keys, 32 messages, 3 weights, 2 readouts; 10,000 key-cluster bootstrap resamples |
| Exact first-round equality expectation | 957.706 versus 908 observed (uniform cohort) |
| Intersection of first-round survival through Y3 and R8 low-weight output sets | 258 uniform, 244 structured |
| Corresponding-position double perturbations | 1,048,576 pairs; zero identical outputs at R8/R12/R24 |
| NIST nominal flag expectation | 12.908 versus 17 observed; independent-indicator reference tail 0.1560 |

The targeted double-perturbation screening is finite. NIST flag dependence limits the interpretation of the reference tail. The temporal factorial study characterizes the profile rather than selecting a replacement.

See [S2 protocol](results/targeted/PROTOCOL.md), [frozen result fingerprints](results/targeted/S2_EXPECTED.sha256), [targeted script](experiments/targeted.py), and [reproduction instructions](docs/REPRODUCE.md#targeted-supplementary-diagnostics). The diagnostic workflow checks seven deterministic JSON outputs byte-for-byte and verifies the NIST expectation counts exactly and floating-point quantities within absolute tolerance 1e-12. The original NIST JSON is preserved and the independently replayed values are published separately; all eight original S2 fingerprints are checked before publication. The original versioned release and its DOI are retained; a new archival release will follow the editorial process.

## Final matched-neuron and trajectory diagnostics

The reference architecture is unchanged. Post hoc matched replacements on 16 new key clusters compare the threshold, a copy of the current drive, XOR, two independently permuted balance-matched seven-input LUTs, and the earlier controls at R2/R4/R6/R8/R12/R24. Copy and parity have identically zero higher-order message derivatives at fixed key; first-order weight deviations nevertheless approach the independent fair-vector reference of 2.4909555%. At R8 the reference order-1/2/4 errors are 2.511/2.612/2.415%; Frozen gives 2.502/26.770/49.824%. Other nonlinear rules attain comparable or better global errors. Paired key-cluster intervals distinguish nonlinear processing and history renewal from general first-order diffusion.

The equal-half trajectory extension samples eight additional half-mask weights across the two original cohorts: 921,600 pairs, zero identical outputs at R8/R12/R24. The two screens total 1,970,176 pairs. These are finite-sample observations. A separate paired contrast of coefficients 3 and 5 reuses the original factorial data.

See the [protocol](results/final_diagnostics/PROTOCOL.md), [control results](results/final_diagnostics/controls_summary.json), [stratified results](results/final_diagnostics/stratified_summary.json), [paired coefficient contrasts](results/final_diagnostics/coefficient_contrasts.json) and [reproduction instructions](docs/REPRODUCE.md#final-matched-neuron-and-stratified-diagnostics). The dedicated workflow regenerates the five numerical files and verifies their fingerprints before publication. No new release or tag change is intended.

## Repository map

| Location | Function |
|---|---|
| `src/dseed.py` | Exact scalar reference, key schedule, trace and compression |
| `src/dseed_batch.py` | NumPy batch implementation |
| `tests/test_vectors.py` | Automated reference tests |
| `tests/vectors.json` | 32 fixed key/message vectors with up to 24 round outputs |
| `tests/verify_arrays.py` | Shape, dtype and SHA-256 checks on regenerated arrays |
| `experiments/engine.cpp` | C++17 bitsliced engine |
| `experiments/production.py` | Main experiments and deterministic fixture generation |
| `experiments/structured.py` | Structured-message cohort |
| `experiments/summarize.py`, `tail_audit.py` | Aggregation and low-weight diagnostics |
| `experiments/q04.py`, `summarize_q04.py` | Recurrent memory and interaction study |
| `experiments/check_merge_theorem.py` | Coalescence analysis |
| `experiments/temporal_sensitivity.py` | Replay of controlled local and integrated temporal experiments |
| `experiments/figures.py`, `paper_figures.py` | Figure regeneration and per-key tables |
| `experiments/spn/` | Corrected SPN comparators and runtime study |
| `nist/` | Independent test implementation and official STS orchestration |
| `results/` | Frozen summaries, array digests and stream fingerprints |
| `docs/SPECIFICATION.md` | Exact mathematical and algorithmic specification |
| `docs/REPRODUCE.md` | Detailed reproduction commands |
| `.github/workflows/replay.yml` | Linux automated reference validation |
| `MANIFEST.sha256` | Integrity of committed research files |
| `CITATION.cff` | Software citation metadata |
| `LICENSE` | MIT license |
| `RELEASE_NOTES.md` | Versioned release description |

Large raw arrays, streams, compiled binaries and regenerated figures belong in local generated directories. Deterministic scripts and content hashes are supplied instead of bundling these large outputs. Editorial correspondence, reviewer reports, signed authorship forms and manuscript revision records are kept separately.

## Installation and quick start

Reference environment: Linux x86-64, little-endian, Python 3.13 and a C++17 compiler (GCC or Clang). The scalar implementation uses the Python standard library; the full experiments use pinned numerical dependencies.

```bash
git clone https://github.com/EkodeckStephane/CAIANIELLO-NET.git
cd CAIANIELLO-NET
git checkout v1.0.0
sha256sum -c MANIFEST.sha256
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/test_vectors.py -v
PYTHONPATH=src python -c 'from dseed import compress; print(compress(bytes(64), bytes(64)).hex())'
```

Expected output for the all-zero 64-byte key and message at eight rounds:

```text
56b94d9ddb567351bd0ed483b10f8159e381b04cb5a580a7c503be95286897ee
```

For the accelerated validation:

```bash
g++ -O3 -std=c++17 -shared -fPIC experiments/engine.cpp -o experiments/engine.so
python experiments/production.py validate
```

Expected validation output includes 8 schedule checks, 96 scalar comparisons and 1,536 NumPy comparisons. The automated reference suite contains four tests.

## Full reproduction

See [the complete reproduction guide](docs/REPRODUCE.md) for prerequisites, run order and output paths. Commands below assume the repository root and activated environment unless indicated. Run one cohort or key subset first for a quick diagnostic; full campaigns consume substantially more CPU time and disk space. Preserve the published fixtures, comparison definitions and checkpoint counts when reproducing reported results.

### Stage 1 — Main sensitivity cohorts

```bash
python experiments/production.py sac $(seq 0 15)
python experiments/production.py key $(seq 0 15)
python experiments/structured.py
python experiments/summarize.py
python experiments/tail_audit.py
```

### Stage 2 — Temporal and structural analysis

```bash
python experiments/q04.py old
python experiments/q04.py fresh
python experiments/q04.py cubes
python experiments/summarize_q04.py
python experiments/check_merge_theorem.py
python experiments/temporal_sensitivity.py
```

### Stage 3 — SPN comparisons and timing

```bash
cd experiments/spn
python spn.py $(seq 0 15)
g++ -O3 -std=c++17 -shared -fPIC spn_native.cpp -o spn_native.so
python key_spn.py $(seq 0 15)
python summarize_spn.py
python runtime_final.py
cd ../..
```

### Stage 4 — Statistical-stream generation and NIST assessment

```bash
python experiments/production.py nist 0 1 2 3
(cd generated && sha256sum -c ../results/nist/streams.sha256)
g++ -O3 -std=c++17 -shared -fPIC nist/core.cpp -o nist/core.so
python nist/run.py
for k in 0 1 2 3; do python nist/run.py "$k" generated; done
python nist/summarize.py
```

Obtain the NIST STS 2.1.2 source separately from the [official NIST documentation and software page](https://csrc.nist.gov/projects/random-bit-generation/documentation-and-software). Compare the archive fingerprint with [source_zip.sha256](results/nist/source_zip.sha256). Follow the layout and build instructions in [docs/REPRODUCE.md](docs/REPRODUCE.md), validate the Appendix B reference sequences and execute the official suite using the provided orchestration:

```bash
for a in $(seq 0 10 90); do python nist/run_batch.py "$a" 10; done
python nist/aggregate.py
```

The NIST source archive is an external dependency. Its own terms and notices apply.

### Stage 5 — Figures, tables and integrity of regenerated arrays

```bash
python experiments/paper_figures.py
python tests/verify_arrays.py --require-all
sha256sum -c MANIFEST.sha256
```

The manuscript figure script writes 14 numerical figures and 96 per-key/checkpoint rows to `generated/paper/`. The architecture schematic is determined by the specification. Compare deterministic array contents rather than compressed archive bytes, since ZIP metadata can differ. Runtime measurements are platform-dependent and should be reported separately.

## Result files and interpretation

- `results/summary.csv`: main SAC and key-sensitivity aggregates, row/column ranges, maximum bias, Hamming-weight summaries and paired comparisons.
- `results/array_digests.json`: expected shape, dtype and SHA-256 for deterministic raw arrays.
- `results/structured_summary.json`: diagnostics for structured messages.
- `results/tail_audit.json`, `results/tail_cases.csv`: individual low-weight cases.
- `results/summary_Q04.json`: replicated mixed-derivative and temporal interaction results.
- `results/merge_summary.json`, `results/general_merge_check.json`: trajectory and coalescence analyses.
- `results/comparison.json`, `results/key_spn_summary.json`, `results/runtime_final.json`: SPN comparison and timing.
- `results/temporal_tradeoff/`: local enumeration and integrated weight/readout comparison.
- `results/nist/`: official per-subtest assessments, independent validation summary and input fingerprints.

A SAC cell estimates the fraction of reference messages for which an output bit changes after a single input-bit flip. The reported mean absolute error (MAE) measures deviation from 0.5. Hamming-weight summaries characterize whole-output differences. Mixed Boolean derivatives measure joint effects of bit perturbations; their MAE is a distinct statistic. Key-sensitivity experiments regenerate the entire key schedule for each key perturbation. The term "fixed key" refers to the message cohort and statistical streams, not the separate key-perturbation experiment.

## Validation and integrity

The reference code, NumPy batches and C++ engine are cross-checked on deterministic fixtures. The Linux workflow runs the reference suite, compiles the engine and checks selected scalar and batch outputs. The manifest verifies the committed file contents. The full campaigns and their frozen outputs are independently replayable using the commands above; the routine CI workflow is a smoke test rather than a re-execution of all production campaigns.

For complete regeneration, `tests/verify_arrays.py --require-all` fails on missing or mismatched arrays. Without the flag, missing archives are listed separately so partial diagnostic runs can be inspected. Use the official stream hashes to verify binary input before NIST STS.

## Scientific scope and limitations

CAIANIELLO-NET is an exploratory compression heuristic for research into binary recurrent dynamics. The study establishes the feasibility of its exact transform and characterizes the observed effects of history. The comparison set is explicit and finite. The reported results include the faster alternative recurrences, coalescence cases, and statistical flags. The state-transition and local interaction results have precisely stated hypotheses; the conditional intervention results do not establish reachability of every modified state. The statistical tests and mean avalanche behavior do not establish collision resistance, preimage resistance, or pseudorandomness of the key schedule. Deployment as a cryptographic primitive requires separate security evaluation.

## Versioning, archiving and citation

The software release [v1.0.0](https://github.com/EkodeckStephane/CAIANIELLO-NET/releases/tag/v1.0.0) corresponds to the eight-round reference profile and the extended comparison checkpoints presented in the study. The tagged source archive and manifest are the reproducibility reference. Archive identifier for this release: [10.5281/zenodo.25010287](https://doi.org/10.5281/zenodo.25010287). Cite this DOI and the release tag when reporting reproduced results. The software citation metadata is in [CITATION.cff](CITATION.cff). The associated manuscript is under editorial consideration.

Software citation:

> CAIANIELLO-NET: A Reproducible Binary Recurrent Neural Architecture for Exploratory Keyed Compression. Version 1.0.0 (2026). Zenodo. https://doi.org/10.5281/zenodo.25010287

See [NIST SP 800-22 Rev. 1a](https://doi.org/10.6028/NIST.SP.800-22r1a) for statistical test definitions and [Caianiello (1961)](https://doi.org/10.1016/0022-5193(61)90046-7) for the historical neuronal equations.

## License and dependencies

The original software and associated documentation are distributed under the [MIT License](LICENSE). Preserve the copyright and license notice in copies and substantial portions. Third-party dependencies, externally supplied NIST software, publications and other material owned by third parties remain subject to their respective terms. The license permits academic and commercial reuse and provides the software as-is. The license does not imply security certification or editorial endorsement.

Pinned Python dependencies are listed in [requirements.txt](requirements.txt). The reference module itself relies on the standard library. NumPy, SciPy, Matplotlib and mpmath are used by the analysis and visualization scripts. The official NIST suite is obtained separately as described above.

## Support and contributions

Use [GitHub Issues](https://github.com/EkodeckStephane/CAIANIELLO-NET/issues) to report reproduction discrepancies. Include the release tag or commit, operating system, Python and compiler versions, exact command, key/fixture identifiers and relevant logs. Report observed and expected values; avoid submitting real secret keys or confidential editorial documents. Contributions should retain the reference behavior and pass the Linux tests. Changes to the algorithm or fixture design belong in separately identified versions.
