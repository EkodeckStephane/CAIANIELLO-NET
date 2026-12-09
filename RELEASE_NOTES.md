# CAIANIELLO-NET v1.0.0

First versioned research-software release for the exploratory keyed compression study.

- Exact 512-bit message / 512-bit key / 256-bit output reference profile.
- 256 driven binary threshold neurons, four own delays, exact integer computation.
- Scalar Python, NumPy and C++17 bitsliced implementations.
- Fixed reference vectors; message and key sensitivity, structured-message and temporal interaction experiments; SPN comparators.
- NIST SP 800-22 statistical results, official STS 2.1.2 cross-validation and deterministic stream fingerprints.
- Reproduction guide, paper-figure generation, frozen numerical summaries and content digests.
- MIT license for original software and documentation.

The release preserves the evaluated eight-round reference and extended checkpoints at 12 and 24 rounds. The study includes both favorable results and structural limitations, including coalescing trajectories and low-weight output differences. See README.md for interpretation and docs/REPRODUCE.md for the full procedure.

## Reproduce

Extract the release source archive, check MANIFEST.sha256 and follow the Linux installation and validation commands. Large arrays and binary streams are regenerated locally; the official NIST source is obtained separately. The release is a research artifact rather than a security certification. Zenodo DOI metadata will be added when issued.
