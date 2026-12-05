# Noiseless ST2 diagnostic for a matter-tracking amplitude

This diagnostic uses the frozen ST1–ST2 benchmark, finite banks, nuisance
projection, covariance, and full-precision archived cuts. It uses no random
draws or recalibration. The physical scale is constant in all 12 tracking
injections and in all 12 corresponding controls.

In each tracking injection the amplitude is
`S(a) * B * Omega_m(a) / Omega_m(0.5)`, with the frozen activation `S(a)` and
the benchmark matter fraction `Omega_m(a)`. The controls use `S(a) * B`.
The injected values are the original ST2 calibration pairs with
`B = 0.012, 0.024, 0.040, 0.064` and `m = 0.055, 0.105, 0.175` in `h/Mpc`.
The script checks the hashes of the benchmark and its results file and reads
the cuts from that file. It reports the distances to the finite banks and
the residual of a continuous fit with amplitude history `S(a) * beta`.
Each continuous fit starts at the selected constant-scale grid point and
varies `beta` and `log(m)` using Nelder–Mead.

Ten tracking injections reach ST2. At `B = 0.064`, the two lowest injected
masses cross the raw ST2 cut of approximately 5.587, with statistics 13.247
and 6.208. For these cases the amplitude grid accounts for most of the
constant-bank residual, and the continuous fits bring that residual below
the cut. The diagnostic concerns deterministic distances for the sampled
injections. A false-rejection probability for the tracking history requires
calibration with noisy injections that follow it.

## Reproduction

Run from the root of the repository or the extracted archive. The reference
environment uses Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4.

```bash
python3 -m pip install -r requirements.txt scipy==1.13.1
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 stress_test/omega_m_tracking_noiseless.py > reproduced.txt
diff -u stress_test/omega_m_tracking_noiseless.txt reproduced.txt
```

The rounded reference values are in `stress_test/omega_m_tracking_noiseless.txt`.
Numerical libraries can differ in their formatting of near-zero residuals.
The labels emitted by the benchmark classify raw threshold crossings.
