"""Run one deterministic file shard against the installed model package."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def load_durations(root: Path, suite: str) -> dict[str, float]:
    """Measured seconds per test file, used only to balance shards."""
    path = root / "tests/test-durations.json"
    if not path.is_file():
        return {}
    recorded = json.loads(path.read_text()).get(suite, {})
    if not isinstance(recorded, dict) or not all(
        isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
        for value in recorded.values()
    ):
        raise ValueError(f"Invalid test durations for {suite}")
    return recorded


def select_files(
    directory: Path, shard: int, count: int, durations: dict[str, float] | None = None
) -> list[Path]:
    """Files of one shard. Every file belongs to exactly one shard.

    Files go, longest first, to the shard with the least recorded time so far, so
    shards take about equally long. A file without a recorded time counts as the
    median one; with no times at all this is a round-robin over sorted names.
    """
    if count < 1 or not 0 <= shard < count:
        raise ValueError("Invalid shard index or count")
    files = sorted(directory.glob("test_*.py"))
    known = sorted((durations or {}).get(path.name, -1.0) for path in files)
    known = [value for value in known if value >= 0]
    typical = known[len(known) // 2] if known else 1.0
    weight = {path: (durations or {}).get(path.name, typical) for path in files}
    loads, shards = [0.0] * count, [[] for _ in range(count)]
    for path in sorted(files, key=lambda path: (-weight[path], path.name)):
        lightest = loads.index(min(loads))
        loads[lightest] += weight[path]
        shards[lightest].append(path)
    selected = sorted(shards[shard])
    if not selected:
        raise ValueError("Empty model test shard")
    return selected


def select_smoke(root: Path, suite: str) -> list[str]:
    cases = json.loads((root / "tests/smoke-tests.json").read_text()).get(suite)
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Missing smoke cases for {suite}")
    directory = (root / "tests" / suite).resolve()
    selected = []
    for case in cases:
        if not isinstance(case, str):
            raise ValueError("Invalid smoke selector")
        filename, *nodes = case.split("::")
        path = (root / filename).resolve()
        if (
            not path.is_relative_to(directory)
            or not path.is_file()
            or not path.name.startswith("test_")
            or path.suffix != ".py"
            or any(not node for node in nodes)
        ):
            raise ValueError(f"Invalid smoke selector: {case}")
        selected.append("::".join([str(path), *nodes]))
    return selected


def environment(cache: str | None) -> dict[str, str]:
    """The child environment; with ``cache``, JAX keeps every compilation on disk."""
    env = dict(os.environ)
    if cache:
        env["JAX_COMPILATION_CACHE_DIR"] = str(Path(cache).resolve())
        # The suites compile thousands of small programs: without these two, JAX
        # keeps only the few that take over a second.
        env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
        env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "0"
    return env


def command(selected, report: str) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-m",
        "pytest",
        "-q",
        "--import-mode=importlib",
        "--durations=10",
        # Print every thread's stack if one test runs this long (seconds).
        "-o",
        "faulthandler_timeout=600",
        f"--junitxml={report}",
        *map(str, selected),
    ]


def run_parallel(root: Path, suite: str, jobs: int, report: str, env: dict[str, str]) -> int:
    """Run the whole suite as ``jobs`` balanced shards at once, one report each."""
    directory, durations = root / "tests" / suite, load_durations(root, suite)
    jobs = min(jobs, len(list(directory.glob("test_*.py"))))
    stem = Path(report)
    reports = [str(stem.with_name(f"{stem.stem}-{index}{stem.suffix}")) for index in range(jobs)]
    running = [
        subprocess.Popen(
            command(select_files(directory, index, jobs, durations), reports[index]),
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for index in range(jobs)
    ]
    status = 0
    for index, process in enumerate(running):
        output, _ = process.communicate()
        print(f"--- shard {index} of {jobs} ---\n{output}", flush=True)
        status = status or process.returncode
        if not process.returncode:
            status = status or subprocess.call(
                [sys.executable, str(root / "scripts/check_test_report.py"), reports[index]],
                cwd=root,
            )
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("core", "bayesian"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--report", default="results.xml")
    parser.add_argument("--smoke", action="store_true", help="Run the curated fast checks only")
    parser.add_argument(
        "--jobs", type=int, default=1, help="Run the whole suite as this many shards at once"
    )
    parser.add_argument(
        "--jax-cache", default=None, help="Directory in which JAX keeps compiled programs"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.smoke and (args.shard != 0 or args.count != 1):
        parser.error("Smoke checks are not sharded")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.jobs > 1 and (args.smoke or args.shard != 0 or args.count != 1):
        parser.error("--jobs runs the whole suite: omit --smoke, --shard and --count")
    env = environment(args.jax_cache)
    if args.jobs > 1:
        return run_parallel(root, args.suite, args.jobs, args.report, env)
    selected = (
        select_smoke(root, args.suite)
        if args.smoke
        else select_files(
            root / "tests" / args.suite, args.shard, args.count, load_durations(root, args.suite)
        )
    )
    result = subprocess.run(command(selected, args.report), cwd=root, env=env, check=False)
    if result.returncode:
        return result.returncode
    return subprocess.call(
        [sys.executable, str(root / "scripts/check_test_report.py"), args.report], cwd=root
    )


if __name__ == "__main__":
    raise SystemExit(main())
