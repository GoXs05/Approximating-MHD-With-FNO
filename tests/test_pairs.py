"""Index parsing and pair construction, including relative path handling."""
import json
import os

from mhd_surrogate.io.pairs import build_consecutive_pairs, load_index_jsonl


def _write_index(tmp_path, records, name="data_index.jsonl"):
    path = tmp_path / name
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return str(path)


def _rec(i, run_id="run", shape=(5, 8, 4, 4, 4), path=None):
    return {"run_id": run_id, "path": path or f"data/{run_id}.out1.{i:05d}.athdf",
            "time": 0.05 * i, "cycle": 10 * i, "shape": list(shape), "num_vars": shape[0]}


def test_relative_paths_resolve_against_index_location(tmp_path):
    index = _write_index(tmp_path, [_rec(0), _rec(1)])
    pairs = build_consecutive_pairs(index)
    assert len(pairs) == 1
    assert os.path.isabs(pairs[0].path_t)
    assert pairs[0].path_t.endswith(os.path.join("data", "run.out1.00000.athdf"))
    assert os.path.dirname(os.path.dirname(pairs[0].path_t)) == str(tmp_path)


def test_absolute_paths_are_left_alone(tmp_path):
    abs_path = str(tmp_path / "elsewhere" / "a.athdf")
    index = _write_index(tmp_path, [_rec(0, path=abs_path), _rec(1)])
    pairs = build_consecutive_pairs(index)
    assert pairs[0].path_t == os.path.abspath(abs_path)


def test_pairs_are_consecutive_and_time_ordered(tmp_path):
    # deliberately out of order on disk
    index = _write_index(tmp_path, [_rec(2), _rec(0), _rec(1)])
    pairs = build_consecutive_pairs(index)
    assert len(pairs) == 2
    assert [p.cycle_t for p in pairs] == [0, 10]
    assert all(p.time_tp1 > p.time_t for p in pairs)


def test_runs_do_not_pair_across_each_other(tmp_path):
    index = _write_index(tmp_path, [_rec(0, "a"), _rec(1, "a"), _rec(0, "b"), _rec(1, "b")])
    pairs = build_consecutive_pairs(index)
    assert len(pairs) == 2
    assert {p.run_id for p in pairs} == {"a", "b"}


def test_shape_mismatch_is_skipped(tmp_path):
    index = _write_index(tmp_path, [_rec(0), _rec(1, shape=(5, 8, 8, 8, 8)), _rec(2)])
    # 0->1 and 1->2 both straddle the shape change, so nothing pairs
    assert build_consecutive_pairs(index) == []


def test_blank_lines_are_tolerated(tmp_path):
    path = tmp_path / "idx.jsonl"
    path.write_text(json.dumps(_rec(0)) + "\n\n" + json.dumps(_rec(1)) + "\n", encoding="utf-8")
    assert len(load_index_jsonl(str(path))) == 2


def test_single_snapshot_yields_no_pairs(tmp_path):
    assert build_consecutive_pairs(_write_index(tmp_path, [_rec(0)])) == []


def test_resolve_index_path_matches_pair_resolution(tmp_path):
    from mhd_surrogate.io.pairs import resolve_index_path
    index = _write_index(tmp_path, [_rec(0), _rec(1)])
    pairs = build_consecutive_pairs(index)
    assert resolve_index_path(_rec(0)["path"], tmp_path) == pairs[0].path_t


def test_rollout_grouping_resolves_relative_paths(tmp_path):
    """Regression test. rollout once used raw paths where one_step resolved them."""
    from mhd_surrogate.eval.rollout import _group_by_run
    index = _write_index(tmp_path, [_rec(1), _rec(0)])
    runs = _group_by_run(index)
    assert list(runs) == ["run"]
    paths = [r["path"] for r in runs["run"]]
    assert all(os.path.isabs(p) for p in paths), "rollout must resolve relative index paths"
    assert [r["cycle"] for r in runs["run"]] == [0, 10], "snapshots must be time-ordered"
