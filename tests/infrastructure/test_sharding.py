"""Every test file must belong to exactly one nonempty CI shard."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "model_test_sharding", Path(__file__).resolve().parents[2] / "scripts/run_model_tests.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_shards_cover_all_files_once(tmp_path):
    expected = set()
    for index in range(19):
        path = tmp_path / f"test_case_{index}.py"
        path.touch()
        expected.add(path)
    (tmp_path / "helpers.py").touch()
    shards = [module.select_files(tmp_path, index, 8) for index in range(8)]
    flattened = [path for shard in shards for path in shard]
    assert set(flattened) == expected
    assert len(flattened) == len(expected)


def test_recorded_durations_balance_the_shards(tmp_path):
    seconds = {f"test_case_{index}.py": float(index**2) for index in range(12)}
    for name in seconds:
        (tmp_path / name).touch()
    (tmp_path / "test_new.py").touch()  # Not recorded yet: counts as the median file.
    shards = [module.select_files(tmp_path, index, 3, seconds) for index in range(3)]
    names = [path.name for shard in shards for path in shard]
    assert sorted(names) == sorted([*seconds, "test_new.py"])
    loads = [sum(seconds.get(path.name, 36.0) for path in shard) for shard in shards]
    assert max(loads) - min(loads) <= 0.1 * sum(loads) / 3
    sliced = [sum(v for i, v in enumerate(seconds.values()) if i % 3 == k) for k in range(3)]
    assert max(loads) - min(loads) < max(sliced) - min(sliced)
    assert shards == [module.select_files(tmp_path, index, 3, seconds) for index in range(3)]


def test_recorded_durations_name_existing_files_and_are_read():
    root = Path(__file__).resolve().parents[2]
    recorded = module.load_durations(root, "bayesian")
    assert recorded and module.load_durations(root, "core") == {}
    assert all((root / "tests/bayesian" / name).is_file() for name in recorded)


def test_invalid_durations_are_rejected(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test-durations.json").write_text(json.dumps({"bayesian": {"a.py": -1}}))
    with pytest.raises(ValueError, match="Invalid test durations"):
        module.load_durations(tmp_path, "bayesian")
    assert module.load_durations(tmp_path / "missing", "bayesian") == {}


def test_cache_option_keeps_every_compilation(tmp_path):
    env = module.environment(str(tmp_path / "cache"))
    assert env["JAX_COMPILATION_CACHE_DIR"] == str((tmp_path / "cache").resolve())
    assert env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] == "0"
    assert env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] == "0"


@pytest.mark.parametrize("shard,count", [(-1, 1), (1, 1), (0, 0), (0, -1)])
def test_invalid_shard_rejected(tmp_path, shard, count):
    with pytest.raises(ValueError, match="Invalid"):
        module.select_files(tmp_path, shard, count)


def test_empty_shard_rejected(tmp_path):
    with pytest.raises(ValueError, match="Empty"):
        module.select_files(tmp_path, 0, 1)


def test_smoke_manifest_selects_existing_cases_in_the_correct_suite(tmp_path):
    directory = tmp_path / "tests/bayesian"
    directory.mkdir(parents=True)
    (directory / "test_model.py").touch()
    manifest = tmp_path / "tests/smoke-tests.json"
    manifest.write_text(json.dumps({"bayesian": ["tests/bayesian/test_model.py::test_fit"]}))
    assert module.select_smoke(tmp_path, "bayesian") == [
        str(directory / "test_model.py") + "::test_fit"
    ]


@pytest.mark.parametrize(
    "cases",
    [
        [],
        ["tests/bayesian/test_missing.py"],
        ["tests/core/test_other.py"],
        ["../test_outside.py"],
        [42],
    ],
)
def test_invalid_smoke_manifest_is_rejected(tmp_path, cases):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/smoke-tests.json").write_text(json.dumps({"bayesian": cases}))
    with pytest.raises(ValueError):
        module.select_smoke(tmp_path, "bayesian")
