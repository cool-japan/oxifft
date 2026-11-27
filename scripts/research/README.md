# Research reference scripts

These scripts are the executable reference for
[`docs/design_logarithmic_exponent.md`](../../docs/design_logarithmic_exponent.md), the √log N
Fourier-exponent research track in `TODO.md`. They re-check, in exact arithmetic, every golden
value in design §9 and every entry of the parameter table in design §3.1. The planned Rust port
(`oxifft-research`, TODO items `rs-golden-data` and `rs-params`) must reproduce the same values
bit for bit.

They are not part of the Cargo build, the test suite or any published crate, and no CI job runs
them.

## Requirements

Python 3.8 or newer, standard library only. There is nothing to install.

## Usage

From the repository root:

```sh
python3 -I -B scripts/research/sqrtlog_proto.py
python3 -I -B scripts/research/lemma62_wht_check.py
```

* Success: each script ends with `ALL CHECKS PASSED` and exits with status 0.
* Failure: a failed check prints `CHECK FAILED: …` to stderr and exits with status 1.
* The checks do not use `assert`, so running under `python3 -O` does not switch them off.
* `-I` keeps user site-packages and `PYTHON*` environment variables out of the run.
* `-B` stops Python from writing `__pycache__`.
* Both scripts can also be run directly (`./scripts/research/sqrtlog_proto.py`). The
  `.gitattributes` in this directory keeps them LF, so the shebang still works with
  `core.autocrlf=true`.
* Seeds are fixed, so every run is identical.
* Measured on CPython 3.10: about 11 s for `sqrtlog_proto.py` and 0.1 s for `lemma62_wht_check.py`.

## What each script checks

| Script | Design | Checks | Arithmetic |
|---|---|---|---|
| `sqrtlog_proto.py` | §9 T1–T6 | The Lemma 4.2 predictor, Lemma 4.3 pencils and Lemma 4.4 repair. Theorem 4.1 end to end: the batch output equals `F·X` exactly. The §5.1 quadratic-query kernel. The closed forms of T1, and `n`, `W`, `s` and the §7.9 counters of every toy run. | mod 998244353; mod `2⁶⁴ − 2³² + 1` for ℓ = 3 |
| `sqrtlog_proto.py` | §3.1, §9 T9 | All rows of the §3.1 table. The first non-trivial window. The break-even `m`, scanned up to 10⁶ for ℓ = 2 and ℓ = 3. | integers |
| `lemma62_wht_check.py` | §6.2, §9 T7 | The Lemma 6.2 factorisation, the explicit inverse Toeplitz, the compact `V⁻¹` and the ICZT round trip. | mod 998244353 |
| `lemma62_wht_check.py` | §6.1, §9 T8 | WHT sequency and Paley orderings. | integers |

## When design §3.1 or §9 changes

* The expected values sit in the `EXPECTED_*` constants at the top of `sqrtlog_proto.py`.
  T7 and T8 are fixed by the loops in `lemma62_wht_check.py`'s `main()`.
* Change those values together with the design doc, then re-run both scripts.
* The toy runs choose their window `[u, v]` explicitly. The paper's own window is trivial below
  `m = 60` (ℓ = 2), and its batch grows as `W ≥ ℓ^m · b^h` (design §3.2).
