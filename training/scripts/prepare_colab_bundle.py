"""Build a transfer bundle of the processed dataset for Google Colab.

The frozen dataset at `data/processed` is native resolution: HRP4K alone is 3,840x2,160, so the
whole set is ~12.6 GB and impossible to upload through a browser. This script produces a byte-for-byte
comparable bundle that can be pushed to Google Drive once and extracted in Colab.

Two modes:

- ``--max-side 0``   copy every file verbatim (labels, manifest, images). Large, but pixel-identical.
- ``--max-side N``   re-encode images so the long side is at most ``N`` pixels, keeping aspect ratio
                     and file extension. Images already within the cap are copied byte-for-byte, so
                     nothing is re-encoded without a reason. Labels, `data.yaml` and
                     `split_manifest.csv` are copied verbatim, so the split is unchanged and
                     annotations stay valid: YOLO labels are normalized, and nothing about box
                     geometry depends on pixel size.

The bundle is only a transfer artifact. It is never used to select a split, tune a threshold, or
produce a metric that is then compared with a run on a differently resized copy. Training at
``imgsz <= max_side`` sees the same content the native images would produce after Ultralytics'
own letterbox resize.

Usage:

    python training/scripts/prepare_colab_bundle.py \
        --source data/processed \
        --output data/colab_bundle \
        --max-side 1600 \
        --zip data/colab_bundle.zip \
        --report data/audit/colab_bundle.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2

from common import iter_files, iter_images, sha256_file, write_json

_JPEG_SUFFIXES = {".jpg", ".jpeg"}


def _link_or_copy(source: Path, target: Path) -> bool:
    """Hardlink a frozen file; fall back to a byte copy on filesystems that refuse links.

    Linking keeps the bundle instant and free of duplicate disk usage. It is safe because
    `data/processed` is a frozen artifact: no file in it is edited after the split is built. Deleting
    either path never deletes the data, because the other link still references it.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
        return True
    except OSError:
        shutil.copyfile(source, target)
        return False


def _target_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    if max_side <= 0 or max(width, height) <= max_side:
        return width, height
    scale = max_side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _resize_one(
    source: Path, target: Path, max_side: int, quality: int
) -> tuple[int, int, int, int, bool]:
    """Resize one image and return (source_w, source_h, target_w, target_h, hardlinked).

    Decoding, resampling and JPEG encoding happen in OpenCV, which releases the GIL: the thread pool
    actually scales, unlike PIL's resize path. Alpha channels are not carried into the bundle.

    EXIF orientation is deliberately **ignored**, so the bundle stores the pixels in the same
    orientation as the source file and in the same coordinate space as the annotations. This matters:
    HRP4K's COCO metadata declares its images at their stored size (3,840x2,160), and at least one
    file carries a contradictory orientation tag (D-030). Baking the stored orientation and dropping
    the tag means no loader can rotate the image out from under the labels.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"could not decode image: {source}")

    height, width = image.shape[:2]
    size = _target_size(width, height, max_side)
    if size == (width, height):
        # Nothing to do: keep the original bytes so no quality is lost to a needless re-encode.
        linked = _link_or_copy(source, target)
        return width, height, size[0], size[1], linked

    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    suffix = target.suffix.lower()
    if suffix in _JPEG_SUFFIXES:
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        extension = ".jpg"
    elif suffix == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 6]
        extension = ".png"
    elif suffix == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
        extension = ".webp"
    elif suffix == ".bmp":
        params = []
        extension = ".bmp"
    else:
        raise ValueError(f"unsupported image extension: {suffix}")

    ok, buffer = cv2.imencode(extension, resized, params)
    if not ok:
        raise ValueError(f"could not encode image: {target}")
    buffer.tofile(str(target))

    written = cv2.imread(str(target), cv2.IMREAD_COLOR)
    if written is None:
        raise ValueError(f"written image cannot be read back: {target}")
    actual = (written.shape[1], written.shape[0])
    if actual != size:
        raise ValueError(f"Resized image has wrong size: {target} {actual} != {size}")
    if max_side > 0 and max(actual) > max_side:
        raise ValueError(f"Resized image exceeds max side {max_side}: {target} {actual}")
    return width, height, size[0], size[1], False


def _tree_hash(root: Path, suffixes: set[str]) -> str:
    """Deterministic hash over relative paths and file bytes, so copies can be compared."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    required = {"split", "image_path", "label_path", "is_negative"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Manifest is missing columns {sorted(missing)}: {path}")
    return rows


def _zip_directory(directory: Path, zip_path: Path) -> int:
    """Zip the *contents* of `directory` at the archive root. Returns the archive size."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory).as_posix())
    return zip_path.stat().st_size


def build_bundle(
    source: Path,
    output: Path,
    max_side: int = 0,
    quality: int = 92,
    zip_path: Path | None = None,
    report_path: Path | None = None,
    overwrite: bool = False,
    workers: int = 4,
) -> dict:
    source = source.resolve()
    output = output.resolve()
    manifest_path = source / "split_manifest.csv"
    data_yaml = source / "data.yaml"
    if not manifest_path.is_file() or not data_yaml.is_file():
        raise FileNotFoundError(
            f"{source} must contain data.yaml and split_manifest.csv. "
            "Build it with create_dataset_split.py first."
        )
    if not (source / "images").is_dir() or not (source / "labels").is_dir():
        raise FileNotFoundError(f"{source} must contain images/ and labels/.")

    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Bundle already exists at {output}. Use --overwrite to replace it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    rows = _read_manifest(manifest_path)
    warnings: list[str] = []

    # Labels, data.yaml and the split manifest are copied verbatim: the split is the artifact of
    # record, and this script must not be able to change it.
    shutil.copy2(manifest_path, output / "split_manifest.csv")
    shutil.copy2(data_yaml, output / "data.yaml")
    print("linking labels...", flush=True)
    hardlinked = 0
    labels_source = source / "labels"
    for label in iter_files(labels_source, {".txt"}):
        if _link_or_copy(label, output / "labels" / label.relative_to(labels_source)):
            hardlinked += 1
    print(f"linked {hardlinked} label file(s)", flush=True)

    if sha256_file(output / "split_manifest.csv") != sha256_file(manifest_path):
        raise ValueError("Copied split_manifest.csv differs from the source manifest.")
    print("verifying labels...", flush=True)
    source_labels_hash = _tree_hash(labels_source, {".txt"})
    if _tree_hash(output / "labels", {".txt"}) != source_labels_hash:
        raise ValueError("Copied labels differ from the source labels.")
    print("labels verified", flush=True)

    tasks: list[tuple[Path, Path]] = []
    for image in iter_images(source / "images"):
        tasks.append((image, output / "images" / image.relative_to(source / "images")))

    if len(tasks) != len(rows):
        raise ValueError(
            f"Manifest lists {len(rows)} images but images/ holds {len(tasks)}. "
            "The dataset is inconsistent; rebuild the split."
        )

    resized = 0
    dimensions: list[int] = []
    errors: list[str] = []

    def run(task: tuple[Path, Path]) -> tuple[Path, tuple[int, int, int, int, bool] | None, str | None]:
        image, target = task
        try:
            sizes = _resize_one(image, target, max_side, quality)
            return image, sizes, None
        except Exception as exc:  # noqa: BLE001 - report every failure, never skip silently
            return image, None, str(exc)

    print(f"converting {len(tasks)} image(s) with max_side={max_side}...", flush=True)
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for image, sizes, error in pool.map(run, tasks):
            completed += 1
            if error is not None:
                errors.append(f"{image}: {error}")
            elif sizes is not None:
                source_w, source_h, target_w, target_h, linked = sizes
                if (target_w, target_h) != (source_w, source_h):
                    resized += 1
                if linked:
                    hardlinked += 1
                dimensions.append(max(target_w, target_h))
            if completed % 500 == 0:
                print(f"  converted {completed}/{len(tasks)} image(s)", flush=True)

    if errors:
        raise ValueError(f"{len(errors)} image(s) failed to convert; first: {errors[0]}")

    counts = Counter(row["split"] for row in rows)
    negatives = Counter(row["split"] for row in rows if row["is_negative"] == "true")
    if max_side > 0 and max_side < 1024:
        warnings.append(
            f"max_side={max_side} is below the default training imgsz (1024); "
            "the model would train on upsampled crops with no extra detail."
        )
    if resized > 0:
        warnings.append(
            f"Images were re-encoded at max_side={max_side}, quality={quality}. This is a documented "
            "transfer-time resample: the split, labels and manifest are unchanged, but pixel data is "
            "not byte-identical to the decided dataset. Runs must not mix native and resized inputs "
            "as if they were the same experiment.",
        )

    largest = max(dimensions, default=0)
    bundle = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(source),
        "bundle": str(output),
        "max_side": max_side,
        "jpeg_quality": quality if resized > 0 else None,
        "resampled": resized > 0,
        "exif_orientation": "ignored; stored pixel orientation preserved and tags dropped",
        "images_total": len(tasks),
        "images_resized": resized,
        "hardlinked_files": hardlinked,
        "counts": dict(counts),
        "negatives": dict(negatives),
        "split_manifest_sha256": sha256_file(output / "split_manifest.csv"),
        "labels_tree_sha256": source_labels_hash,
        "largest_image_side": largest,
        "warnings": warnings,
    }

    # The notebook reads bundle_report.json from inside the extracted bundle, so it has to travel
    # with the upload. Size fields are added afterwards, because a file cannot contain its own size.
    write_json(
        output / "bundle_report.json",
        {key: value for key, value in bundle.items() if key not in {"bundle_bytes", "zip", "zip_bytes"}},
    )
    bundle["bundle_bytes"] = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    bundle["zip"] = None

    if zip_path is not None:
        zip_path = zip_path.resolve()
        print(f"zipping to {zip_path}...", flush=True)
        bundle["zip"] = str(zip_path)
        bundle["zip_bytes"] = _zip_directory(output, zip_path)
        print("zip written", flush=True)

    if report_path is not None:
        write_json(report_path, bundle)

    return bundle


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Processed dataset root.")
    parser.add_argument("--output", required=True, type=Path, help="Bundle directory to create.")
    parser.add_argument(
        "--max-side",
        type=int,
        default=0,
        help="Longest-side pixel cap; 0 copies images verbatim (default: 0).",
    )
    parser.add_argument("--quality", type=int, default=92, help="JPEG quality for resized images.")
    parser.add_argument("--zip", dest="zip_path", type=Path, default=None, help="Optional zip path.")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    bundle = build_bundle(
        source=args.source,
        output=args.output,
        max_side=args.max_side,
        quality=args.quality,
        zip_path=args.zip_path,
        report_path=args.report,
        overwrite=args.overwrite,
        workers=args.workers,
    )
    print(json.dumps({k: v for k, v in bundle.items() if k != "warnings"}, indent=2))
    print(f"bundle: {args.output}")
    print(f"size  : {bundle['bundle_bytes'] / 1024**3:.2f} GB")
    if bundle["zip"]:
        print(f"zip   : {bundle['zip']} ({bundle['zip_bytes'] / 1024**3:.2f} GB)")
    for warning in bundle["warnings"]:
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
