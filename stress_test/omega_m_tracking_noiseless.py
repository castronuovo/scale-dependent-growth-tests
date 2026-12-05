"""Reproduce the noiseless ST2 diagnostic for a matter-tracking amplitude."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


BENCHMARK_HASH = "8dd1363cc468d6198208c58e4bbf0d6f7c19d976087b708e7cf5c8459da7d9e9"
RESULTS_HASH = "0e0569687e1c91ffbc838abba2ff968e03ab4bebb2f7860500be024e3b4483b7"
BETAS = [0.004, 0.012, 0.024, 0.040, 0.048, 0.064, 0.080, 0.100, 0.140, 0.180, 0.220]
MASSES = [0.040, 0.045, 0.055, 0.080, 0.105, 0.140, 0.175, 0.195, 0.220]
POWERS = [0.50, 0.75, 1.0, 1.25, 1.50, 2.0]
CALIBRATION_BETAS = [0.012, 0.024, 0.040, 0.064]
CALIBRATION_MASSES = [0.055, 0.105, 0.175]
PIVOT = 0.5


def checked_input(path, expected):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for frozen input {path}")
    return contents


def best_one_label(index):
    bank_size = len(BETAS) * len(MASSES) * len(POWERS)
    if index >= bank_size:
        return f"causal#{index - bank_size}"
    beta_index, remainder = divmod(index, len(MASSES) * len(POWERS))
    mass_index, power_index = divmod(remainder, len(POWERS))
    return f"({BETAS[beta_index]},{MASSES[mass_index]},p={POWERS[power_index]})"


def evaluate(module, benchmark, cuts):
    def tracking_vector(beta, mass):
        def response(k, a):
            history = module.activation(a) * beta * module.omega_m(a) / module.omega_m(PIVOT)
            return 1 + history * k**2 / (k**2 + (mass * a)**2)

        return benchmark.vector(response)

    print("benchmark sha256", BENCHMARK_HASH)
    print("archived results sha256", RESULTS_HASH)
    for a in (1/3, 0.4, PIVOT, 2/3):
        ratio = float(module.omega_m(a) / module.omega_m(PIVOT))
        print(f"Omega_m(a)/Omega_m(0.5) at a={a:.4f}: {ratio:.3f}")
    print(f"cuts: {cuts}")

    for kind in ("tracking", "control"):
        for beta in CALIBRATION_BETAS:
            for mass in CALIBRATION_MASSES:
                if kind == "tracking":
                    signal = tracking_vector(beta, mass)
                else:
                    signal = benchmark.one(beta, mass, 1.0)
                stat = benchmark.stat(signal)
                y = benchmark.project(signal)
                norm_sq = y @ y
                const_residuals = norm_sq - 2 * (benchmark.const_bank @ y) + benchmark.const_quad
                one_residuals = norm_sq - 2 * (benchmark.one_bank @ y) + benchmark.one_quad
                const_index = int(const_residuals.argmin())
                one_index = int(one_residuals.argmin())
                beta_index, mass_index = divmod(const_index, len(MASSES))
                best_beta, best_mass = BETAS[beta_index], MASSES[mass_index]
                raw_class = benchmark.raw_class(stat, cuts)
                if kind == "control" and abs(stat["st2"]) > 1e-8:
                    raise RuntimeError(f"Constant-history control has nonzero ST2 at {(beta, mass)}")
                line = (
                    f"{kind:8s} B={beta:.3f} m={mass:.3f} T_null={stat['nonnull']:.1f} "
                    f"T_ST1={stat['st1']:.3f} T_ST2={stat['st2']:.3f} "
                    f"chiconst={const_residuals[const_index]:.3f} chione={one_residuals[one_index]:.3f} "
                    f"bestconst=({best_beta},{best_mass}) bestone={best_one_label(one_index)} "
                    f"class={raw_class}"
                )
                if kind == "tracking":
                    def loss(params):
                        vector = benchmark.one(params[0], float(np.exp(params[1])), 1.0)
                        residual = y - benchmark.project(vector)
                        return float(residual @ residual)

                    fit = minimize(loss, [best_beta, np.log(best_mass)], method="Nelder-Mead",
                                   options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
                    if not fit.success or fit.fun > const_residuals[const_index] + 1e-9:
                        raise RuntimeError(f"Continuous fit failed at {(beta, mass)}: {fit.message}")
                    grid_loss = const_residuals[const_index] - fit.fun
                    line += (f" | d_cont={fit.fun:.3f} min=({fit.x[0]:.4f},{np.exp(fit.x[1]):.4f}) "
                             f"disc_share={grid_loss:.3f}")
                print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_input = Path(__file__).resolve().parents[1] / "benchmark_st1_st2.py"
    parser.add_argument("benchmark", nargs="?", type=Path, default=default_input,
                        help="frozen benchmark script with its archived JSON in the same directory")
    benchmark_file = parser.parse_args().benchmark
    try:
        checked_input(benchmark_file, BENCHMARK_HASH)
        archived = checked_input(benchmark_file.with_name("benchmark_st1_st2_results.json"), RESULTS_HASH)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    cuts = json.loads(archived)["thresholds"]
    spec = importlib.util.spec_from_file_location("frozen_benchmark", benchmark_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    evaluate(module, module.Benchmark(module.Contract()), cuts)


if __name__ == "__main__":
    main()
