"""Summarize blind label-audit verdicts.

Joins the per-tile verdict files with the sheet index and reports, per sampling stratum, how many
boxes look like a real pothole, an ambiguous patch, or a mislabelled box. Two verdict files are
compared with Cohen's kappa, so the audit reports inter-rater agreement instead of a single
opinion.

Only boxes flagged ``N`` or ``B`` are treated as evidence of a bad label; ``A`` and ``U`` are not.
That is deliberate: an ambiguous or unreadable crop is not a reason to delete a label.

The stratum sizes come from the prediction dump, so the prevalence estimate recombines the
within-stratum rates with the real proportions (411 never-detected of 3,718 validation boxes).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import make_label_audit_sheets

FLAG_CODES = frozenset({"N", "B"})
JUDGED_CODES = frozenset({"P", "A", "N", "B"})
CODES = ("P", "A", "N", "B", "U")
NOTE_OTHERS = re.compile(r"others\s*=\s*(\d+)", re.IGNORECASE)
DEFAULT_INDEX = Path("data/audit_e01/sheets/audit_blind_index.csv")
DEFAULT_OUT = Path("data/audit_e01/label_audit.json")


def read_verdicts(path: Path) -> dict[int, str]:
    """``tile -> verdict code``. Blank verdicts are skipped, so a partial pass still summarizes."""
    verdicts: dict[int, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            code = (row.get("verdict") or "").strip().upper()
            if not code:
                continue
            if code not in CODES:
                raise ValueError(f"{path}: tile {row['tile']} has unknown verdict {code!r}")
            verdicts[int(row["tile"])] = code
    return verdicts


def read_index(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


PRESENT_CODES = frozenset({"Y", "N", "U"})
COVER_CODES = frozenset({"F", "P", "M", "-"})


def read_two_question(path: Path) -> dict[int, dict[str, Any]]:
    """``tile -> {present, cover, others}`` for the two-question protocol.

    ``present`` asks whether a pothole is in the crop at all (Y/N/U). ``cover`` asks whether the drawn
    box covers it (F full, P partial, M misplaced, ``-`` not applicable). ``others`` counts further
    potholes visible in the crop with no box of their own, which is how a missing annotation is
    recorded. Blank rows are skipped.
    """
    out: dict[int, dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            present = (row.get("present") or "").strip().upper()
            cover = (row.get("cover") or "").strip().upper()
            others_raw = (row.get("others") or "").strip()
            if not present and not cover and not others_raw:
                continue
            if present not in PRESENT_CODES:
                raise ValueError(f"{path}: tile {row['tile']} has unknown present value {present!r}")
            if cover and cover not in COVER_CODES:
                raise ValueError(f"{path}: tile {row['tile']} has unknown cover value {cover!r}")
            others: int | None = None
            if others_raw:
                try:
                    others = int(others_raw)
                except ValueError as error:
                    raise ValueError(
                        f"{path}: tile {row['tile']} has a non-numeric others value {others_raw!r}"
                    ) from error
                if others < 0:
                    raise ValueError(f"{path}: tile {row['tile']} has a negative others value")
            else:
                # A sheet generated before the column existed; "others=2" in the note still counts.
                match = NOTE_OTHERS.search(row.get("note") or "")
                if match:
                    others = int(match.group(1))
            out[int(row["tile"])] = {"present": present, "cover": cover, "others": others}
    return out


def summarize_two(verdicts: dict[int, dict[str, Any]]) -> dict:
    """Phantom-box, box-geometry, and missing-annotation rates for the two-question protocol.

    The denominator is decided boxes only (Y + N); ``U`` is excluded because "cannot see" is not
    evidence about the label. Box geometry is measured over boxes where a pothole was seen.
    ``others`` counts potholes visible in the crop with no box, so it is a lower bound on missing
    annotations — the crop is a window, not the whole image.
    """
    counts = {code: 0 for code in PRESENT_CODES}
    for verdict in verdicts.values():
        counts[verdict["present"]] += 1

    decided = counts["Y"] + counts["N"]
    phantom = counts["N"]
    partial = sum(1 for v in verdicts.values() if v["present"] == "Y" and v["cover"] in {"P", "M"})
    bad = phantom + partial
    with_others = [
        v for v in verdicts.values() if v["present"] in {"Y", "N"} and (v.get("others") or 0) > 0
    ]
    others_recorded = [
        v for v in verdicts.values() if v["present"] in {"Y", "N"} and v.get("others") is not None
    ]
    missing = sum(v.get("others") or 0 for v in verdicts.values())

    return {
        "tiles": len(verdicts),
        "present": counts,
        "decided": decided,
        "phantom_boxes": phantom,
        "phantom_rate": phantom / decided if decided else None,
        "geometry_errors": partial,
        "geometry_error_rate": partial / counts["Y"] if counts["Y"] else None,
        "bad_label_rate": bad / decided if decided else None,
        "bad_label_ci": list(wilson(bad, decided)),
        "crops_with_unboxed_potholes": len(with_others),
        "unboxed_crops_rate": len(with_others) / len(others_recorded) if others_recorded else None,
        "others_recorded": len(others_recorded),
        "unboxed_potholes_total": missing,
        "note": (
            "decided = Y + N; U excluded; bad = phantom + pothole seen but box partial/misplaced; "
            "unboxed counts are a lower bound because the crop is a window"
        ),
    }


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion; returns (0, 0) for an empty sample."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float:
    """Cohen's kappa for two aligned sequences of categorical verdicts."""
    if not first or len(first) != len(second):
        raise ValueError("kappa needs two equally long, non-empty verdict sequences")
    total = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / total
    categories = sorted(set(first) | set(second))
    expected = 0.0
    for code in categories:
        expected += (first.count(code) / total) * (second.count(code) / total)
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def stratum_totals(predictions: Path) -> dict[str, int]:
    items = make_label_audit_sheets.load_items(predictions)
    never = len(make_label_audit_sheets.collect_never(items))
    boxes = sum(len(item["gt"]) for item in items)
    return {"never": never, "random": boxes - never, "boxes": boxes}


def summarize(
    index_rows: Iterable[dict[str, str]],
    verdicts: dict[int, str],
    totals: dict[str, int],
) -> dict:
    """Per-stratum code counts, flag rates, and the recombined label-noise prevalence."""
    per_stratum: dict[str, dict[str, int]] = {}
    judged: dict[str, int] = {}
    for row in index_rows:
        tile = int(row["tile"])
        code = verdicts.get(tile)
        if code is None:
            continue
        stratum = row["stratum"]
        per_stratum.setdefault(stratum, dict.fromkeys(CODES, 0))
        per_stratum[stratum][code] += 1
        if code in JUDGED_CODES:
            judged[stratum] = judged.get(stratum, 0) + 1

    report: dict = {"strata": {}, "totals": totals}
    for stratum, counts in sorted(per_stratum.items()):
        n_judged = judged.get(stratum, 0)
        flagged = counts["N"] + counts["B"]
        low, high = wilson(flagged, n_judged)
        report["strata"][stratum] = {
            "counts": counts,
            "judged": n_judged,
            "flagged": flagged,
            "flag_rate": flagged / n_judged if n_judged else None,
            "flag_rate_ci": [low, high],
        }

    # Recombine the two within-stratum rates with the real stratum proportions.
    weighted = 0.0
    for stratum, size in (("never", totals["never"]), ("random", totals["random"])):
        entry = report["strata"].get(stratum)
        if not entry or entry["flag_rate"] is None:
            report["prevalence"] = None
            return report
        weighted += size * entry["flag_rate"]
    report["prevalence"] = {
        "estimate": weighted / totals["boxes"] if totals["boxes"] else None,
        "flag_codes": sorted(FLAG_CODES),
        "note": "N/B only; A and U are not treated as bad labels",
    }
    return report


def compare(pass_a: dict[int, str], pass_b: dict[int, str]) -> dict:
    """Agreement and Cohen's kappa over the tiles both passes judged."""
    shared = sorted(set(pass_a) & set(pass_b))
    a = [pass_a[tile] for tile in shared]
    b = [pass_b[tile] for tile in shared]
    exact = sum(x == y for x, y in zip(a, b)) / len(shared) if shared else None
    flagged_a = [code in FLAG_CODES for code in a]
    flagged_b = [code in FLAG_CODES for code in b]
    return {
        "tiles": len(shared),
        "exact_agreement": exact,
        "kappa": cohen_kappa(a, b) if shared else None,
        "flag_agreement": sum(x == y for x, y in zip(flagged_a, flagged_b)) / len(shared) if shared else None,
        "flag_kappa": cohen_kappa(
            ["flag" if value else "clean" for value in flagged_a],
            ["flag" if value else "clean" for value in flagged_b],
        )
        if shared and any(flagged_a) and any(flagged_b)
        else None,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--schema", choices=["five", "two"], default="five")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=make_label_audit_sheets.DEFAULT_PREDICTIONS,
        help="prediction dump used to rebuild the real stratum sizes",
    )
    parser.add_argument("--verdicts", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args(argv)


def _is_bad(verdict: dict[str, str]) -> bool:
    return verdict["present"] == "N" or (
        verdict["present"] == "Y" and verdict["cover"] in {"P", "M"}
    )


def compare_two(first: dict[int, dict[str, Any]], second: dict[int, dict[str, Any]]) -> dict:
    shared = sorted(set(first) & set(second))
    presence_a = [first[tile]["present"] for tile in shared]
    presence_b = [second[tile]["present"] for tile in shared]
    bad_a = ["bad" if _is_bad(first[tile]) else "clean" for tile in shared]
    bad_b = ["bad" if _is_bad(second[tile]) else "clean" for tile in shared]
    return {
        "tiles": len(shared),
        "present_agreement": sum(x == y for x, y in zip(presence_a, presence_b)) / len(shared)
        if shared
        else None,
        "present_kappa": cohen_kappa(presence_a, presence_b) if shared else None,
        "bad_agreement": sum(x == y for x, y in zip(bad_a, bad_b)) / len(shared) if shared else None,
        "bad_kappa": cohen_kappa(bad_a, bad_b) if shared else None,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.schema == "two":
        passes = [read_two_question(path) for path in args.verdicts]
        report = summarize_two(passes[0])
        report["verdict_files"] = [str(path) for path in args.verdicts]
        if len(passes) > 1:
            report["agreement"] = compare_two(passes[0], passes[1])

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        present = report["present"]

        def pct(value: float | None) -> str:
            return f"{value:.1%}" if value is not None else "n/a"

        unboxed = pct(report["unboxed_crops_rate"]) if report["others_recorded"] else "not recorded"
        print(
            f"two-question  tiles {report['tiles']:3d}  Y {present['Y']:3d}  N {present['N']:3d}  "
            f"U {present['U']:3d}  phantom {pct(report['phantom_rate'])}  "
            f"geometry error {pct(report['geometry_error_rate'])}  "
            f"bad label {pct(report['bad_label_rate'])} "
            f"(95% {report['bad_label_ci'][0]:.0%}-{report['bad_label_ci'][1]:.0%})  "
            f"unboxed {unboxed}"
        )
        if "agreement" in report:
            agreement = report["agreement"]
            print(
                f"agreement on {agreement['tiles']} tiles: present {agreement['present_agreement']:.0%} "
                f"(kappa {agreement['present_kappa']:.2f}), bad/clean {agreement['bad_agreement']:.0%} "
                f"(kappa {agreement['bad_kappa']:.2f})"
            )
        print("wrote", args.out)
        return 0

    index_rows = read_index(args.index)
    totals = stratum_totals(args.predictions)
    passes = [read_verdicts(path) for path in args.verdicts]

    report = summarize(index_rows, passes[0], totals)
    report["verdict_files"] = [str(path) for path in args.verdicts]
    if len(passes) > 1:
        report["agreement"] = compare(passes[0], passes[1])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for stratum, entry in report["strata"].items():
        counts = entry["counts"]
        yellow = counts["A"] + counts["U"]
        rate = entry["flag_rate"]
        low, high = entry["flag_rate_ci"]
        print(
            f"{stratum:7s} judged {entry['judged']:3d}  P {counts['P']:3d}  A {counts['A']:3d}  "
            f"N {counts['N']:3d}  B {counts['B']:3d}  U {counts['U']:3d}  "
            f"flag {rate * 100 if rate is not None else 0:5.1f}% (95% {low * 100:.0f}-{high * 100:.0f}%)  "
            f"A+U {yellow}"
        )
    if report.get("prevalence"):
        print(f"label-noise prevalence estimate: {report['prevalence']['estimate'] * 100:.1f}% of boxes")
    if "agreement" in report:
        agreement = report["agreement"]
        print(
            f"agreement on {agreement['tiles']} tiles: exact {agreement['exact_agreement'] * 100:.0f}%  "
            f"kappa {agreement['kappa']:.2f}  flag kappa {agreement['flag_kappa']}"
        )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
