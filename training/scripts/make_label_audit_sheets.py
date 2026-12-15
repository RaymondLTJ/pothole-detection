"""Blind label-audit contact sheets for the validation split.

The audit asks one question per box: *is this ground-truth box really a pothole?* To keep the
answer independent of the model, the sheets draw the ground-truth outline only. No prediction is
drawn, no filename is shown, and the two sampled strata are shuffled together, so the reviewer
cannot tell a "the model missed this" box from an ordinary one.

Strata:

- ``random``: uniform sample over every validation box. This is the stratum that estimates how
  common label noise is; a sample biased towards model errors cannot do that.
- ``never``: boxes with no prediction at any confidence at IoU >= 0.50. The suspicious subset that
  drove the audit, sampled separately so the two rates can be compared.

Validation only. The test split is never read here, so the single frozen test evaluation stays the
only test measurement, and fixing a validation label cannot rewrite a reported test number.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_detections import box_iou  # noqa: E402

DEFAULT_PREDICTIONS = Path("data/audit_e01/predictions_val.json")
DEFAULT_DATA_ROOT = Path("data/processed")
DEFAULT_OUT_DIR = Path("data/audit_e01/sheets")
DEFAULT_THRESHOLD_IOU = 0.50
DEFAULT_PER_STRATUM = 60
DEFAULT_SEED = 42

VERDICT_CODES: dict[str, str] = {
    "P": "clear pothole",
    "A": "ambiguous: partly visible, wet, dark, blurred, or occluded",
    "N": "clearly not a pothole (smooth asphalt, patch, manhole, shadow, gravel, concrete)",
    "B": "pothole present but the box is misplaced or badly sized",
    "U": "cannot judge (extreme blur, crop cut the object, too small to see)",
}

FONT_PATH = "C:/Windows/Fonts/arial.ttf"


def load_items(path: Path) -> list[dict[str, Any]]:
    """Load the prediction dump written by ``analyze_val_errors.py``."""
    return json.loads(path.read_text(encoding="utf-8"))


def collect_never(
    items: Sequence[dict[str, Any]],
    iou_threshold: float = DEFAULT_THRESHOLD_IOU,
) -> list[tuple[int, int]]:
    """``(item index, gt index)`` for boxes no prediction overlaps at any confidence."""
    never: list[tuple[int, int]] = []
    for item_index, item in enumerate(items):
        for gt_index, gt_box in enumerate(item["gt"]):
            if not any(box_iou(pred, gt_box) >= iou_threshold for pred in item["preds"]):
                never.append((item_index, gt_index))
    return never


def sample_strata(
    items: Sequence[dict[str, Any]],
    per_stratum: int = DEFAULT_PER_STRATUM,
    seed: int = DEFAULT_SEED,
    iou_threshold: float = DEFAULT_THRESHOLD_IOU,
) -> list[dict[str, Any]]:
    """Sample both strata, shuffle them together, and return reviewer-facing rows.

    The returned order carries no stratum information beyond the field itself, which the sheet
    renderer deliberately does not draw.
    """
    never = collect_never(items, iou_threshold)
    never_set = set(never)
    # The two strata are sampled without overlap so each tile is one independent judgement. The
    # "random" stratum is therefore uniform over boxes that are *not* in the never stratum; the
    # prevalence estimate recombines both rates with the known stratum sizes.
    rest = [
        (item_index, gt_index)
        for item_index, item in enumerate(items)
        for gt_index in range(len(item["gt"]))
        if (item_index, gt_index) not in never_set
    ]

    rng = random.Random(seed)
    random_pick = rng.sample(rest, min(per_stratum, len(rest)))
    never_pick = rng.sample(never, min(per_stratum, len(never)))

    rows: list[dict[str, Any]] = [{"pair": pair, "stratum": "random"} for pair in random_pick]
    rows += [{"pair": pair, "stratum": "never"} for pair in never_pick]
    random.Random(seed + 1).shuffle(rows)

    samples: list[dict[str, Any]] = []
    for row in rows:
        item_index, gt_index = row["pair"]
        item = items[item_index]
        samples.append(
            {
                "image": item["image"],
                "gt_index": gt_index,
                "stratum": row["stratum"],
                "box": [float(value) for value in item["gt"][gt_index][:4]],
            }
        )
    return samples


def samples_uniform(
    items: Sequence[dict[str, Any]],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Uniform sample over every validation box, for the two-question protocol.

    No stratification: the question "does this box label a pothole at all?" is answered per box, and
    a uniform sample is what makes the resulting rate a prevalence rather than a stratum rate.
    """
    everything = [
        (item_index, gt_index)
        for item_index, item in enumerate(items)
        for gt_index in range(len(item["gt"]))
    ]
    picked = random.Random(seed).sample(everything, min(count, len(everything)))
    samples: list[dict[str, Any]] = []
    for item_index, gt_index in picked:
        item = items[item_index]
        samples.append(
            {
                "image": item["image"],
                "gt_index": gt_index,
                "stratum": "uniform",
                "box": [float(value) for value in item["gt"][gt_index][:4]],
            }
        )
    return samples


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def samples_from_index(
    index_rows: Sequence[dict[str, str]],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Pick ``count`` already-audited tiles and rebuild render samples for a spot check.

    The caption keeps the original tile number, so a spot-check verdict maps onto the main audit
    without a second lookup table.
    """
    picked = random.Random(seed).sample(list(index_rows), min(count, len(index_rows)))
    samples: list[dict[str, Any]] = []
    for row in picked:
        samples.append(
            {
                "image": row["image"],
                "gt_index": int(row["gt_index"]),
                "stratum": row["stratum"],
                "box": [float(value) for value in ast.literal_eval(row["gt_xyxy"])],
                "caption": f"#{row['tile']}",
                "tile": int(row["tile"]),
            }
        )
    return samples


def _load_font(size: int = 13) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def render_sheets(
    samples: Sequence[dict[str, Any]],
    data_root: Path,
    out_dir: Path,
    *,
    cols: int = 4,
    rows: int = 5,
    tile: int = 320,
    caption: int = 20,
    prefix: str = "audit_blind",
) -> list[dict[str, Any]]:
    """Render the sheets and return one index row per tile.

    Each tile shows the ground-truth box in lime on a crop around it, at up to 1.7x zoom. Only the
    tile number and the box size are drawn: no filename, no prediction, no stratum.
    """
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    font = _load_font()
    per_sheet = cols * rows
    index_rows: list[dict[str, Any]] = []

    for sheet_no in range((len(samples) + per_sheet - 1) // per_sheet):
        chunk = samples[sheet_no * per_sheet : (sheet_no + 1) * per_sheet]
        canvas = Image.new("RGB", (tile * cols, (tile + caption) * rows), "black")
        draw = ImageDraw.Draw(canvas)

        for slot, sample in enumerate(chunk):
            image = Image.open(data_root / sample["image"]).convert("RGB")
            width, height = image.size
            x1, y1, x2, y2 = sample["box"]
            box_w, box_h = x2 - x1, y2 - y1
            center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
            side = _clamp(max(box_w, box_h) * 3.0, 192.0, float(min(width, height)))
            x0 = _clamp(center_x - side / 2, 0, width - side)
            y0 = _clamp(center_y - side / 2, 0, height - side)

            crop = image.crop((int(x0), int(y0), int(x0 + side), int(y0 + side)))
            crop = crop.resize((tile, tile), Image.LANCZOS)
            zoom = tile / side

            offset_x = (slot % cols) * tile
            offset_y = (slot // cols) * (tile + caption)
            canvas.paste(crop, (offset_x, offset_y + caption))

            draw.rectangle(
                [
                    (x1 - x0) * zoom + offset_x,
                    (y1 - y0) * zoom + offset_y + caption,
                    (x2 - x0) * zoom + offset_x,
                    (y2 - y0) * zoom + offset_y + caption,
                ],
                outline="lime",
                width=3,
            )

            tile_number = sheet_no * per_sheet + slot + 1
            label = sample.get("caption") or f"#{tile_number}"
            draw.text(
                (offset_x + 3, offset_y + 3),
                f"{label}  GT {box_w:.0f}x{box_h:.0f}px",
                fill="white",
                font=font,
            )
            index_rows.append(
                {
                    "tile": tile_number,
                    "sheet": sheet_no + 1,
                    "stratum": sample["stratum"],
                    "image": sample["image"],
                    "gt_index": sample["gt_index"],
                    "gt_xyxy": [round(value, 1) for value in sample["box"]],
                    "gt_size_px": [round(box_w, 1), round(box_h, 1)],
                    "zoom": round(zoom, 2),
                    "source_tile": sample.get("tile", ""),
                }
            )

        canvas.save(out_dir / f"{prefix}_{sheet_no + 1:02d}.png")

    return index_rows


def write_index(rows: Sequence[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_verdict_template(tile_count: int, path: Path, schema: str = "five") -> None:
    """Empty per-tile verdict file. The auditor fills ``verdict`` with one code from VERDICT_CODES."""
    write_verdict_template_for(range(1, tile_count + 1), path, schema)


def write_verdict_template_for(tiles: Sequence[int], path: Path, schema: str = "five") -> None:
    """Verdict template keyed by the given tile numbers, so a spot check maps onto the main audit."""
    if schema not in {"five", "two"}:
        raise ValueError(f"unknown verdict schema {schema!r}")
    header = ["tile", "verdict", "note"] if schema == "five" else ["tile", "present", "cover", "others", "note"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for tile in tiles:
            writer.writerow([tile] + [""] * (len(header) - 1))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--per-stratum", type=int, default=DEFAULT_PER_STRATUM)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_THRESHOLD_IOU)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--tile", type=int, default=320)
    parser.add_argument("--prefix", default="audit_blind")
    parser.add_argument(
        "--spotcheck-of",
        type=Path,
        default=None,
        help="re-render a random subset of an existing audit index, keeping its tile numbers",
    )
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument(
        "--uniform",
        type=int,
        default=0,
        help="sample this many boxes uniformly over the split instead of using strata",
    )
    parser.add_argument("--verdict-schema", choices=["five", "two"], default="five")
    return parser.parse_args(argv)


def _read_index_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.spotcheck_of:
        rows = _read_index_rows(args.spotcheck_of)
        samples = samples_from_index(rows, args.count, args.seed)
        tiles = [sample["tile"] for sample in samples]
    elif args.uniform:
        items = load_items(args.predictions)
        samples = samples_uniform(items, args.uniform, args.seed)
        tiles = None
    else:
        items = load_items(args.predictions)
        samples = sample_strata(items, args.per_stratum, args.seed, args.iou_threshold)
        tiles = None

    index_rows = render_sheets(
        samples,
        args.data_root,
        args.out_dir,
        cols=args.cols,
        rows=args.rows,
        tile=args.tile,
        prefix=args.prefix,
    )
    index_path = args.out_dir / f"{args.prefix}_index.csv"
    verdict_path = args.out_dir / f"{args.prefix}_verdicts.csv"
    write_index(index_rows, index_path)
    if tiles is None:
        tiles = [row["tile"] for row in index_rows]
    write_verdict_template_for(tiles, verdict_path, args.verdict_schema)

    counts: dict[str, int] = {}
    for row in index_rows:
        counts[row["stratum"]] = counts.get(row["stratum"], 0) + 1
    print(f"samples {len(samples)} tiles {len(index_rows)} by stratum {counts}")
    print("sheets", len({row['sheet'] for row in index_rows}))
    print("index", index_path)
    print("verdict template", verdict_path)
    if args.verdict_schema == "two":
        print("codes: present Y/N/U (is a pothole here? yes/no/unclear); cover F/P/M/- (box full/partial/misplaced/not applicable)")
    else:
        print("codes:", ", ".join(f"{code}={text}" for code, text in VERDICT_CODES.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
