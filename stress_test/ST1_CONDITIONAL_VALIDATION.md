# ST1 false rejection after non-null entry

The analysis reuses the 16 causal histories reserved for validation in the
frozen synthetic benchmark. Each history has 240 Gaussian realizations.
History indices start at zero, in seed-70234 draw order. One execution
reconstructs the noise streams `validation-causal-0` through
`validation-causal-15`. It uses the fitting banks and full-precision nominal
cuts in the archived benchmark.

## Reproduce the counts

Run from the repository root or the root of the extracted validation archive.
The archived counts were generated with Python 3.9.6, NumPy 2.0.2 and
Matplotlib 3.9.4.

```sh
python3 -m pip install -r requirements.txt
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 stress_test/run_st1_conditional_validation.py
```

The runner loads `reproducibility.zip` and writes
`stress_test/st1_conditional_validation_results.json`. Each row gives the
marginal ST1 rejection count, the number passing the non-null entry cut,
and the number rejected by ST1 among those entrants. The runner verifies that
the scalar and vectorized decisions agree and reproduces the archived
marginal ST1 range.

History 11 has 15 ST1 false rejections among 240 entrants (6.25%, pointwise
95% Wilson interval 3.82–10.05%). Histories 1 and 8 have 0/237 and 0/133.
The other 13 histories have 0/240. The intervals describe Monte Carlo
uncertainty for individual histories at the fixed cuts.

Code is covered by `LICENSE`. The documentation and numerical results
are covered by `LICENSE-CONTENT`.
