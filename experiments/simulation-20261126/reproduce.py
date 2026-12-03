"""Reproduce the saved synthetic results."""

import argparse
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from simulate import load_scenarios
from simulate_duru import compare


def check(actual, expected, path="result"):
    if isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9), path
    else:
        assert actual == expected, (path, actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scenario = load_scenarios()["mixed"]
    with (HERE / "wait50-multiseed.csv").open() as source:
        saved = list(csv.DictReader(source))
    for row in saved:
        seed = int(row["seed"])
        actual = compare([scenario], seed, args.out / f"wait50-seed{seed}",
                         engine_capacity=4, modes=("fifo", "duru"), wait_threshold=50)
        data = actual["scenarios"]["mixed"]
        check(data["trace_sha256"], row["trace_sha256"])
        for mode, label in (("fifo", "fcfs"), ("duru", "ours")):
            arm = data["arms"][mode]
            for suffix, value in (
                ("completed", arm["root_outcomes"]["completed"]),
                ("deadline", arm["completed_by_deadline"]),
                ("p99_slowdown", arm["p99_normalized_slowdown_completed_roots"]),
                ("p99_wait_s", arm["p99_total_wait_s_completed_requests"]),
                ("max_wait_s", arm["max_total_wait_s_completed_requests"]),
            ):
                key = f"{label}_{suffix}"
                check(value, float(row[key]), f"seed{seed}.{key}")
            assert arm["peak_admitted_requests"] <= 8
            assert arm["peak_engine_active"] <= 4
        for key in ("router_overdue_admissions", "engine_overdue_starts"):
            check(data["arms"]["duru"][key], int(row[key]), f"seed{seed}.{key}")
        print(f"Reproduced wait50 seed {seed}", flush=True)


if __name__ == "__main__":
    main()
