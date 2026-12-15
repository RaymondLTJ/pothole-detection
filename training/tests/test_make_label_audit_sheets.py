"""Tests for the blind label-audit sheets: strata sampling, layout, and templates."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from make_label_audit_sheets import (
    collect_never,
    render_sheets,
    sample_strata,
    samples_from_index,
    samples_uniform,
    write_index,
    write_verdict_template,
    write_verdict_template_for,
)


def _items() -> list[dict]:
    """Four images: two clean matches, one silent miss, one box only detected below threshold."""
    return [
        {
            "image": "images/val/a.jpg",
            "gt": [[10, 10, 60, 60], [100, 100, 160, 160]],
            "preds": [[10, 10, 60, 60, 0.9], [100, 100, 160, 160, 0.8]],
        },
        {
            "image": "images/val/b.jpg",
            "gt": [[20, 20, 90, 90], [200, 200, 260, 260]],
            "preds": [[20, 20, 90, 90, 0.7]],
        },
        {
            "image": "images/val/c.jpg",
            "gt": [[300, 300, 340, 340]],
            "preds": [[300, 300, 342, 338, 0.05]],
        },
    ]


def _make_images(root: Path, items: list[dict]) -> None:
    for item in items:
        path = root / item["image"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (640, 640), (90, 90, 90)).save(path)


def test_never_stratum_needs_any_confidence_overlap() -> None:
    never = collect_never(_items())
    # b's second box is silent; c's box is only overlapped at 0.05, which still counts as detected.
    assert never == [(1, 1)]


def test_sampling_is_deterministic_and_disjoint() -> None:
    items = _items()
    first = sample_strata(items, per_stratum=2, seed=7)
    second = sample_strata(items, per_stratum=2, seed=7)
    assert first == second

    never_pairs = {(row["image"], row["gt_index"]) for row in first if row["stratum"] == "never"}
    random_pairs = {(row["image"], row["gt_index"]) for row in first if row["stratum"] == "random"}
    assert never_pairs.isdisjoint(random_pairs)
    assert len(first) == 3  # two random + one never, limited by the pool
    assert {row["stratum"] for row in first} == {"random", "never"}


def test_sampling_caps_at_pool_size() -> None:
    samples = sample_strata(_items(), per_stratum=100)
    assert len(samples) == 5
    assert sum(row["stratum"] == "never" for row in samples) == 1


def test_render_writes_sheets_and_index(tmp_path: Path) -> None:
    items = _items()
    root = tmp_path / "data"
    _make_images(root, items)
    out = tmp_path / "sheets"
    samples = sample_strata(items, per_stratum=2, seed=3)

    rows = render_sheets(samples, root, out, cols=2, rows=2, tile=64, prefix="t")
    assert [row["tile"] for row in rows] == list(range(1, len(samples) + 1))
    assert sorted(path.name for path in out.glob("t_*.png")) == ["t_01.png"]
    assert {"stratum", "image", "gt_index", "gt_xyxy"} <= set(rows[0])

    write_index(rows, out / "t_index.csv")
    text = (out / "t_index.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("tile,sheet,stratum,image")

    write_verdict_template(len(rows), out / "t_verdicts.csv")
    verdict_lines = (out / "t_verdicts.csv").read_text(encoding="utf-8").splitlines()
    assert verdict_lines[0] == "tile,verdict,note"
    assert len(verdict_lines) == len(rows) + 1


def test_multiple_sheets_split_tiles(tmp_path: Path) -> None:
    items = _items()
    root = tmp_path / "data"
    _make_images(root, items)
    out = tmp_path / "sheets"
    samples = sample_strata(items, per_stratum=4, seed=11)
    rows = render_sheets(samples, root, out, cols=2, rows=2, tile=64, prefix="s")
    assert len(rows) == 5
    assert len({row["sheet"] for row in rows}) == 2


def _index_rows() -> list[dict[str, str]]:
    return [
        {
            "tile": str(tile),
            "sheet": "1",
            "stratum": "random" if tile % 2 else "never",
            "image": "images/val/a.jpg",
            "gt_index": "0",
            "gt_xyxy": "[10.0, 10.0, 60.0, 60.0]",
            "gt_size_px": "[50.0, 50.0]",
            "zoom": "1.0",
            "source_tile": "",
        }
        for tile in (1, 4, 7, 9, 12)
    ]


def test_spotcheck_keeps_original_tile_numbers() -> None:
    samples = samples_from_index(_index_rows(), count=3, seed=5)
    assert len(samples) == 3
    assert samples == samples_from_index(_index_rows(), count=3, seed=5)
    assert {sample["tile"] for sample in samples} <= {1, 4, 7, 9, 12}
    assert [sample["caption"] for sample in samples] == [f"#{sample['tile']}" for sample in samples]


def test_spotcheck_template_is_keyed_by_original_tiles(tmp_path: Path) -> None:
    path = tmp_path / "spot.csv"
    write_verdict_template_for([4, 9], path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ["tile,verdict,note", "4,,", "9,,"]


def test_uniform_sampling_is_deterministic_and_unstratified() -> None:
    items = _items()
    first = samples_uniform(items, count=3, seed=21)
    assert first == samples_uniform(items, count=3, seed=21)
    assert len(first) == 3
    assert {sample["stratum"] for sample in first} == {"uniform"}
    assert len(samples_uniform(items, count=99, seed=1)) == 5


def test_two_question_template_has_two_columns(tmp_path: Path) -> None:
    path = tmp_path / "two.csv"
    write_verdict_template_for([3, 8], path, schema="two")
    assert path.read_text(encoding="utf-8").splitlines() == [
        "tile,present,cover,others,note",
        "3,,,,",
        "8,,,,",
    ]
