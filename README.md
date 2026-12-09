# CAIANIELLO-NET

**Reproducible binary recurrent neural architecture for exploratory keyed compression (v1.0)**

CAIANIELLO-NET maps a 512-bit message and a fixed 512-bit key to a 256-bit output. Its 256 driven Caianiello-type threshold units use four explicit history banks, synchronous updates and exact integer arithmetic. Eight rounds define the primary experimental profile; extended checkpoints at 12 and 24 rounds characterize integrated dynamics. The work studies neuronal compression as an engineering application; deployment as a cryptographic primitive would require separate security analysis.

## Quick start (Linux)

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tests/test_vectors.py -v
PYTHONPATH=src python -c 'from dseed import compress; print(compress(bytes(64), bytes(64)).hex())'
```

Expected zero-key/zero-message output at R8: `56b94d9ddb567351bd0ed483b10f8159e381b04cb5a580a7c503be95286897ee`.

## Repository structure

| Path | Purpose |
|---|---|
| `src/` | Exact Python reference and NumPy implementation |
| `tests/` | 32 fixed key/message vectors, 24 checkpoints, automated checks |
| `experiments/` | C++17 bitsliced engine, production fixture generator, matrix and temporal diagnostics, SPN comparator |
| `nist/` | Independent SP 800-22 implementation and official STS orchestration |
| `results/` | Frozen summaries, raw-array checksums, NIST per-subtest assessments and stream fingerprints |
| `docs/` | Complete specification, protocol, and instructions |

See [reproduction instructions](docs/REPRODUCE.md) and [the exact specification](docs/SPECIFICATION.md). The expanded manuscript figures and per-key tables are regenerated with `experiments/paper_figures.py`; the controlled temporal-sensitivity experiment is replayed with `experiments/temporal_sensitivity.py`. Large raw arrays and 400 million output bits can be regenerated from deterministic fixtures. Archive metadata and elapsed time may differ; compare raw-array contents and stream hashes. The official NIST software is obtained directly from NIST; the upstream ZIP is not redistributed here. The historical editorial records, private reports and authorship forms are excluded from this research repository.

## Citation

Versioned release and Zenodo DOI are pending. Cite the archived release once its DOI is issued. See `CITATION.cff` for provisional software metadata. The repository does not imply publication or editorial acceptance of the associated article.

## Reuse

License selection and final release metadata are reserved for the repository owner and co-authors. Until a license is explicitly approved, ordinary copyright applies.
