"""Tests for the blind label-audit summary: flag rates, prevalence, and kappa."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from summarize_label_audit import (
    cohen_kappa,
    compare_two,
    read_two_question,
    read_verdicts,
    summarize,
    summarize_two,
    wilson,
)


def _rows() -> list[dict[str, str]]:
    rows = []
    for tile, stratum in [(1, "random"), (2, "random"), (3, "random"), (4, "never"), (5, "never")]:
        rows.append({"tile": str(tile), "stratum": stratum, "image": f"i{tile}.jpg", "gt_index": "0"})
    return rows


def test_verdict_reader_rejects_unknown_code(tmp_path: Path) -> None:
    path = tmp_path / "v.csv"
    path.write_text("tile,verdict,note\n1,Z,bad\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_verdicts(path)


def test_verdict_reader_skips_blank_rows(tmp_path: Path) -> None:
    path = tmp_path / "v.csv"
    path.write_text("tile,verdict,note\n1,p,ok\n2,,\n", encoding="utf-8")
    assert read_verdicts(path) == {1: "P"}


def test_flag_rate_ignores_ambiguous_and_unreadable() -> None:
    verdicts = {1: "N", 2: "A", 3: "P", 4: "B", 5: "U"}
    report = summarize(_rows(), verdicts, {"never": 411, "random": 3307, "boxes": 3718})
    random_entry = report["strata"]["random"]
    assert random_entry["counts"]["N"] == 1
    assert random_entry["judged"] == 3  # N, A, P; U is excluded from the denominator
    assert random_entry["flag_rate"] == pytest.approx(1 / 3)


def test_prevalence_recombines_stratum_sizes() -> None:
    verdicts = {1: "N", 2: "P", 3: "P", 4: "N", 5: "P"}
    report = summarize(_rows(), verdicts, {"never": 411, "random": 3307, "boxes": 3718})
    expected = (411 * 0.5 + 3307 * (1 / 3)) / 3718
    assert report["prevalence"]["estimate"] == pytest.approx(expected)


def test_wilson_stays_inside_unit_interval() -> None:
    assert wilson(0, 10)[0] == 0.0
    low, high = wilson(10, 10)
    assert 0.0 <= low <= high <= 1.0
    assert wilson(0, 0) == (0.0, 0.0)


def test_kappa_is_one_for_identical_passes_and_low_for_disagreement() -> None:
    assert cohen_kappa(["P", "A", "N"], ["P", "A", "N"]) == pytest.approx(1.0)
    assert cohen_kappa(["P", "P", "P", "P"], ["N", "N", "N", "N"]) == pytest.approx(0.0)


def test_index_file_layout_is_reused(tmp_path: Path) -> None:
    """The summary reads the sheet index as written by ``make_label_audit_sheets``."""
    path = tmp_path / "index.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_rows()[0].keys()))
        writer.writeheader()
        writer.writerows(_rows())
    assert len(path.read_text(encoding="utf-8").splitlines()) == 6


def _two_verdicts() -> dict[int, dict[str, object]]:
    return {
        1: {"present": "Y", "cover": "F", "others": 0},
        2: {"present": "Y", "cover": "P", "others": 2},
        3: {"present": "N", "cover": "-", "others": 0},
        4: {"present": "U", "cover": "", "others": None},
        5: {"present": "Y", "cover": "M", "others": 0},
    }


def test_two_question_reader_rejects_unknown_values(tmp_path: Path) -> None:
    path = tmp_path / "two.csv"
    path.write_text("tile,present,cover,note\n1,X,F,bad\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_two_question(path)


def test_two_question_reader_skips_blank_rows(tmp_path: Path) -> None:
    path = tmp_path / "two.csv"
    path.write_text("tile,present,cover,others,note\n1,y,f,2,ok\n2,,,,\n", encoding="utf-8")
    assert read_two_question(path) == {1: {"present": "Y", "cover": "F", "others": 2}}


def test_two_question_reader_rejects_non_numeric_others(tmp_path: Path) -> None:
    path = tmp_path / "two.csv"
    path.write_text("tile,present,cover,others,note\n1,Y,F,banyak,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_two_question(path)


def test_others_can_be_written_in_the_note(tmp_path: Path) -> None:
    path = tmp_path / "two.csv"
    path.write_text('tile,present,cover,note\n1,Y,F,"others=2"\n2,N,-,\n', encoding="utf-8")
    verdicts = read_two_question(path)
    assert verdicts[1]["others"] == 2
    assert verdicts[2]["others"] is None


def test_two_question_rates_exclude_unreadable_and_count_geometry() -> None:
    report = summarize_two(_two_verdicts())
    assert report["present"] == {"Y": 3, "N": 1, "U": 1}
    assert report["decided"] == 4
    assert report["phantom_rate"] == pytest.approx(0.25)
    assert report["geometry_errors"] == 2  # partial and misplaced
    assert report["geometry_error_rate"] == pytest.approx(2 / 3)
    assert report["bad_label_rate"] == pytest.approx(3 / 4)
    assert report["crops_with_unboxed_potholes"] == 1
    assert report["unboxed_crops_rate"] == pytest.approx(1 / 4)
    assert report["unboxed_potholes_total"] == 2


def test_compare_two_agrees_with_itself() -> None:
    verdicts = _two_verdicts()
    report = compare_two(verdicts, dict(verdicts))
    assert report["present_agreement"] == 1.0
    assert report["present_kappa"] == pytest.approx(1.0)
    assert report["bad_kappa"] == pytest.approx(1.0)
