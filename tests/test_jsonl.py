from __future__ import annotations

from pathlib import Path

from tinker_utils.jsonl import append, iter_records, read_all, tail, safe_iter


def test_append_and_read(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    for i in range(5):
        append(str(p), {"i": i})
    all_items = read_all(str(p))
    assert [x["i"] for x in all_items] == [0, 1, 2, 3, 4]
    iter_items = list(iter_records(str(p)))
    assert iter_items == all_items


def test_tail(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    for i in range(10):
        append(str(p), {"i": i})
    assert [x["i"] for x in tail(str(p), 3)] == [7, 8, 9]


def test_safe_iter_skips_malformed(tmp_path: Path, capsys) -> None:
    p = tmp_path / "m.jsonl"
    p.write_text("{" + '"i"' + ":1}\n{" + '"i"' + ":2}\n{" + '"i"' + ":broken\n")
    items = list(safe_iter(str(p)))
    captured = capsys.readouterr()
    assert [x["i"] for x in items] == [1, 2]
    assert "Malformed JSON" in captured.err
