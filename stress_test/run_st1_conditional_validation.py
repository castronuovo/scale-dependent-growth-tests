#!/usr/bin/env python3
"""Recover the original held-out ST1 counts after non-null entry."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from run_stress_test import HERE, KEYS, mock_stats, rate


def evaluate(mod, frozen):
    thresholds = frozen["thresholds"]
    coverage = frozen["composite_coverage"]
    n_draws = frozen["n_calibration_mocks"]["per_composite_cell"]
    seed = coverage["causal_validation_seed"]
    n_histories = coverage["n_causal_histories_per_coverage_set"]
    benchmark = mod.Benchmark(mod.Contract())
    rows = []

    for index, signal in enumerate(benchmark.causal_signals(seed, n_histories)):
        label = f"validation-causal-{index}"
        scalar_stats = benchmark.sample_stats(signal, n_draws, label)
        scalar_entry = np.array([row["nonnull"] > thresholds["nonnull_99"] for row in scalar_stats])
        scalar_rejection = np.array([row["st1"] > thresholds["st1_95"] for row in scalar_stats])
        noise = mod.seeded(label).standard_normal((n_draws, benchmark.chol.shape[0]))
        batch_stats = mock_stats(benchmark, signal, noise)
        batch_entry, batch_rejection = (batch_stats[:, :2] > [thresholds[key] for key in KEYS[:2]]).T
        np.testing.assert_array_equal(scalar_entry, batch_entry)
        np.testing.assert_array_equal(scalar_rejection, batch_rejection)
        joint_count = sum(benchmark.raw_class(row, thresholds) == "ST1 fail" for row in scalar_stats)
        np.testing.assert_equal(joint_count, (scalar_entry & scalar_rejection).sum())
        rows.append({
            "noise_stream": label,
            "marginal_st1_false_rejection": rate(mod, scalar_rejection.sum(), n_draws),
            "nonnull_entry": rate(mod, scalar_entry.sum(), n_draws),
            "conditional_st1_false_rejection": rate(mod, joint_count, scalar_entry.sum()),
        })

    marginal = [row["marginal_st1_false_rejection"]["fraction"] for row in rows]
    np.testing.assert_array_equal(
        [min(marginal), max(marginal)], coverage["causal_H1_ST1_validation_false_rejection_range"],
    )
    return {
        "thresholds": thresholds,
        "causal_validation_seed": seed,
        "n_draws_per_history": n_draws,
        "histories": rows,
    }


def main():
    with TemporaryDirectory(prefix="adp-st1-frozen-") as temp, ZipFile(HERE.parent / "reproducibility.zip") as archive:
        source = archive.read("benchmark_st1_st2.py")
        baseline = archive.read("benchmark_st1_st2_results.json")
        (Path(temp) / "benchmark_st1_st2.py").write_bytes(source)
        sys.path.insert(0, temp)
        import benchmark_st1_st2 as mod

        results = evaluate(mod, json.loads(baseline))

    results["frozen_benchmark_sha256"] = hashlib.sha256(source).hexdigest()
    results["frozen_results_sha256"] = hashlib.sha256(baseline).hexdigest()
    results["environment"] = {"python": platform.python_version(), "numpy": np.__version__}
    (HERE / "st1_conditional_validation_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
