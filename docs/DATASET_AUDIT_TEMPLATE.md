# Dataset Audit Template

Use this checklist before training and again before final test evaluation. Audit outputs live in
`data/audit/` and must be reviewed, not merely generated.

## 1. Required audit artifacts

| Artifact | Produced by | Purpose |
|---|---|---|
| `inspect_<source>.json` | `inspect_dataset.py` | counts, sizes, corruption, formats |
| `validation_<source>.json` | `validate_annotations.py` | annotation correctness and issues |
| `duplicates_<source>.json` | `deduplicate_dataset.py` | exact/near-duplicate groups |
| `split_report.json` | `create_dataset_split.py` | split sizes, grouping, leakage notes |
| `split_manifest.csv` | `create_dataset_split.py` | frozen per-image assignment |
| `data/processed/data.yaml` | split script | Ultralytics dataset config |

## 2. Go/no-go checklist

### Counts
- [ ] Image count matches the expected source count (or differences are explained).
- [ ] Annotation count and pothole instance count are recorded.
- [ ] Confirmed negative count is recorded separately from empty/missing labels.
- [ ] Per-split counts approximate 70/15/15 (±2% where grouping allows).

### Integrity
- [ ] No corrupted/unreadable images (or all are excluded and listed).
- [ ] No missing image/label pairs after processing.
- [ ] No malformed label lines in included data.
- [ ] No out-of-range or zero/negative-size boxes.
- [ ] All class IDs are 0; no excluded RDD categories remain.
- [ ] `data.yaml` has `nc: 1`, `names: [pothole]`, and correct absolute/relative paths.

### Leakage
- [ ] Exact duplicate groups do not cross splits.
- [ ] Near-duplicate groups do not cross splits.
- [ ] Sequence/video/road-segment groups do not cross splits.
- [ ] If grouping metadata is missing, the limitation is documented and residual risk acknowledged.
- [ ] Test split was frozen before training and not modified afterward.

### Negatives
- [ ] Every negative has explicit `is_negative=true` provenance.
- [ ] No image became negative because its label was missing/unparseable.
- [ ] Negative images were visually spot-checked.

### Licensing/provenance
- [ ] Source and license recorded for every included dataset.
- [ ] Excluded datasets and reasons documented.
- [ ] Chitale included only with documented image rights.

### Sample review
- [ ] Random sample of >=50 positive images visually checked (boxes tight, one pothole per box,
      no roads marked as potholes by mistake).
- [ ] Random sample of >=20 negatives visually checked.
- [ ] Small/ambiguous boxes flagged; blatant label noise removed or source excluded.

## 3. Decision record

Record in the audit notes:

```
Date:
Dataset version / checksum:
Sources included:
Images / labels / instances:
Duplicates exact / near:
Split seed and sizes:
Grouping metadata available? (yes/no; details)
Known issues and mitigations:
Decision: READY FOR TRAINING / NEEDS FIXES / EXCLUDED
Reviewer:
```

## 4. Red flags (stop)

- Empty label files used as negatives without provenance.
- Test images appearing in train/val.
- More than a small fraction of malformed labels.
- No ability to explain the gap between image and annotation counts.
- RDD2022 non-D40 classes present.
- Metrics improving only because test data leaked into training.

If any red flag applies, fix the data before training. Do not tune the model around a broken dataset.
