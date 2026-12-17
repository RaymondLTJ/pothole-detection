# Risks

| ID | Risk | Impact | Likelihood | Mitigation |
|---|---|---|---|---|
| R-1 | Dataset licensing/attribution (HRP4K, Dib CC BY 4.0; RDD2022 terms; Chitale images unclear) | Legal/ethical | Medium | Record sources/licenses; exclude Chitale by default; do not redistribute raw data; attribute in docs |
| R-2 | Annotation noise (loose/tight boxes, missed potholes, road features labeled) | Low metrics, false learning | High | Validation scripts, sample review, per-source metrics, remove clearly bad data |
| R-3 | Duplicate/near-duplicate leakage across splits | Inflated test metrics | High | SHA-256 + dHash + duplicate groups; group-aware split; manifest; documented residual risk |
| R-4 | Sequence/video leakage (adjacent frames) | Inflated metrics | High | Group by sequence/video/road segment; report missing metadata; never claim leakage-free without it |
| R-5 | Small-object detection at 640px | Low recall | High | Experiment with 832; per-source reporting; document bottleneck |
| R-6 | Domain shift (datasets vs. user's roads/videos) | Poor real-world performance | Medium | Diverse sources; qualitative video demos; honest limitations |
| R-7 | Colab GPU variability / OOM | Training failure | Medium | Runtime GPU detection; auto/manual batch; OOM guide; smaller models/imgsz |
| R-8 | CPU-only local inference | Slow video processing | High on this machine | Documented CPU fallback; async jobs; progress; no GPU assumptions |
| R-9 | Video encoder failure (FFmpeg/libx264 missing, non-zero exit) | No output video | Medium | Encoder is started before frame processing; encoder exit is verified; clear job error; partial file removed |
| R-10 | Corrupt/unsupported uploads | Crashes or bad output | Medium | Extension + magic + decode validation; size limit; 4xx errors |
| R-11 | Long videos / huge uploads | Disk/memory/time | Medium | Streaming upload limit; frame-by-frame; single worker; retention cleanup |
| R-12 | Model class mismatch (not pothole/single class) | Wrong labels displayed | Medium | Validate task and `pothole` class; status reason; no fallback |
| R-13 | Path traversal / unsafe filenames | Local file exposure | Low | UUID names; output name regex; resolved path containment |
| R-14 | In-memory jobs lost on restart | Confusion | Medium | Documented in UI/API; output files remain |
| R-15 | Overfitting / test-set tuning | Invalid claims | Medium | Frozen test split; validation-only threshold; documented protocol |
| R-16 | False metrics/fabricated demo data | Loss of trust | Low if disciplined | No mocks in production; metadata verbatim; explicit unverified status |
| R-17 | Python 3.14 vs. target 3.11 / dependency wheels | Setup friction | Medium | Code compatible with 3.11+; env check; recommend installing 3.11 |
| R-18 | Retention cleanup deleting artifacts unexpectedly | Lost outputs | Low | 24h default, configurable, documented; download promptly |
| R-19 | Concurrent jobs saturating CPU/VRAM | Slowness/crash | Low | Default one worker; serialized predict |
| R-20 | No ground-truth video annotations | Can't measure video accuracy | Certain | Videos are qualitative only; metrics come from image test set |
| R-21 | External HRP4K checkpoint trained on incomplete HRP4K V1.00 (2,286 of 4,203 train images) | Weak baseline, misleading comparisons | Retired | Not used as a starting point (D-033); its provenance stays documented, and it is never measured, quoted, or shipped |
| R-22 | HRP4K test split is not leakage-free relative to the base checkpoint | Inflated generalization claims | Retired | HRP4K is out of the dataset (D-032); the Smartathon test tier has its own caveats (R-36, R-38) |
| R-23 | Checkpoint is AGPL-3.0 | Distribution/serving obligations | Medium | Published under AGPL-3.0 with source in this repository (D-039); keep notices and corresponding source available, and review §13 before network serving |
| R-24 | Smartathon class names unverified (`bache`, `porthole`, `object`, `-1`, `0`) | Mislabeled training data | High → **Resolved** | Verified: the delivered export is single-class `Pothole` only. `dataset_sources.json` maps it; `map_classes.py` still hard-fails on any unknown class |
| R-25 | Smartathon export requires manual browser download (automation blocked) | Delayed data availability | Medium → **Resolved** | Export delivered manually; tooling consumes a local export only |
| R-26 | Empty label files mistaken for verified negatives (789 in HRP4K V1.00 train) | Background poisoning | High | `is_negative` flag required; the manifest fails unless exactly 2,000 documented V1.01 negatives are found; empty files excluded unless provenance confirmed |
| R-27 | Pinned `ultralytics==8.4.153` cannot install on Python 3.14 | Local setup blocked | Certain → **Resolved** | Python 3.11.9 installed per-user; `backend/.venv` rebuilt on it and `requirements.txt` installed (`ultralytics 8.4.153`, `torch 2.15.0+cpu`, `opencv 5.1.0`); 99 tests pass and the API starts on 3.11 |
| R-28 | Residual near-duplicate leakage after clustering | Inflated validation/test metrics | Medium | Complete-linkage keeps every group internally ≤ threshold, but strict clustering can leave a genuine near-duplicate pair in different groups; 3,309 Smartathon images have no group id at all. Splits are not claimed leakage-free; report states the residual risk |
| R-29 | Official HRP4K partitions are not leakage-free | Inflated benchmark | High | 131 train images moved out of train, 114 pulled into test, 17 into val to keep duplicate groups whole; training is guaranteed to contain no official val/test image. Test tier is single-source (HRP4K) |
| R-30 | Smartathon polygons vs boxes | Misread or dropped annotations | Medium → **Resolved** | 1,094 polygons converted to tight bboxes by `normalize_annotations.py`; every converted file re-validated |
| R-31 | Transfer bundle resamples pixels | Runs silently compared across different image sizes | Medium | Bundle report records `max_side`/`resampled`; the notebook refuses `imgsz > max_side`, records the bundle in `experiment_config.json`, and the manifest hash is re-verified, so the split can never differ silently (D-029) |
| R-32 | Contradictory EXIF orientation vs annotations | Misaligned box for 1 HRP4K image | Low → **Mitigated** | COCO declares stored 3,840x2,160 and its box is in that grid; dataset copies decode with `IMREAD_IGNORE_ORIENTATION` and drop the tag, so no loader can rotate the image. Native tree unchanged; app uploads keep EXIF handling (D-030) |
| R-33 | Free Colab T4 may not finish one E01 run before preemption | Lost training time | Medium | 60 epochs x 6,464 images at 640 is a much smaller budget than the retired 1024 px plan; run directory on Drive, `RESUME=True` continues from `last.pt`; measure epoch time and record the ETA before committing |
| R-34 | Capping Smartathon shifts the train domain mixture | Underfit on close-up potholes | Superseded | Retired with D-032: no cap is applied |
| R-35 | Smartathon-only data has no verified negatives | False-positive rate on empty road is unmeasured | High | Report precision only as measured on pothole-containing images; do not claim an empty-road FP rate until a verified negative set exists (D-032) |
| R-36 | Smartathon-only test is close-up 640x640 | A good score is misread as wide-shot/4K performance | High | Every report states the test domain; no wide-shot or 4K generalization claim; any HRP4K diagnostic is labelled external and is not model selection |
| R-37 | External HF checkpoint trained on a leaky Roboflow split | Inflated test score from train/test overlap | High | Checkpoint provenance is recorded; its model-card metrics are never quoted; any Smartathon test score is labelled optimistic, and only an unseen-source set can give a clean estimate |
| R-38 | 3,309 Smartathon images have no group id | Correlated frames can straddle splits | Medium | Split at image level; `cross_split_group_count` is 0 for known groups; the split is not claimed leakage-free and every report states this |
| R-39 | Official `yolo26m.pt` is fetched inside Colab | Unverified starting weights | Low | The hash is measured and written to `base_checkpoint.json`; once known it can be pinned in the notebook config, but it is never treated as a pothole baseline |
| R-40 | A stale dataset bundle from an earlier session is extracted into `/content/dataset` | Training silently on the wrong split (e.g. the retired 11,644-image mixed split or E01's 9,235 images instead of E04's 14,331) | High | The notebook now stops when `split_manifest.csv` is not the split of record (`ALLOW_MANIFEST_MISMATCH = False`), prints the observed counts, and the run record keeps the manifest hash. Delete `/content/dataset` before extracting a new bundle |
| R-41 | Dataset v2 mixes 3,840x2,160 HRP4K wide shots with 640x640 Smartathon close-ups | HRP4K could dilute close-up precision or bias the val threshold | Medium → **Confirmed, not promoted** | E04 measured val F1 0.7001 vs E01 0.70994 and test mAP50-95 0.4177 vs 0.4293; the pre-registered gate failed (D-037). Smartathon val/test stayed frozen and HRP4K never entered them, so the drop is visible on the comparable tier |
| R-42 | HRP4K official test partition accidentally trained on | Leakage into a potential future benchmark | High | `build_staging_manifest.py --hrp4k-splits train,val` drops the 900 official test rows, and `create_dataset_split.py` refuses a frozen-tier rebuild when any manifest row has `official_split=test` |
| R-43 | E04 changes training data, not the model | Gain is attributed to the model or to more epochs | Medium → **Resolved** | D-036 fixed `yolo26m`, 640 px, 60 epochs, seed 42; both checkpoints record effective batch 5, so the comparison is data-only. E04 measured val F1 0.7001 and was rejected (D-037) |

## Open issues / limitations

- E01 was trained on the Smartathon-only split: test F1 0.723, mAP50 0.738, below the 0.85 objective.
  E04 (dataset v2) was trained for 60 epochs and measured val F1 0.7001, test F1 0.7248, mAP50 0.735;
  it failed its 0.73 gate and E01 remains the final served model (D-038).
- Backend integration with a real checkpoint is verified for E01 (`models/best.pt`, SHA-256 recorded);
  E04 was never served. Its weights and training curves were removed on 2026-12-16 during cleanup;
  only the metric/config records remain in `training-results/E04_yolo26m_640_v2/`.
- Dataset v2 did not improve the frozen metric: 5,096 extra images and 1,699 negatives moved val F1 by
  −0.0098 and test mAP50-95 by −0.0115. The negatives cannot be credited with an empty-road
  false-positive reduction because the frozen test tier contains none.
- The external HF reference's 0.813 test F1 is optimistic because its training split is leaky and may
  overlap the test images; no clean holdout estimate exists for that model.
- HRP4K V1.01 totals were measured at 6,003 images / 7,217 boxes. E01 excludes it (D-032); dataset v2
  uses only its official train/valid partitions (D-036).
- No independent unseen-source test tier exists; Smartathon is used for training, validation, and
  test.
- 3,309 Smartathon images have no trustworthy sequence id and are split at image level; residual
  near-duplicate leakage is possible and not claimed otherwise.
- No tracking, so video frame detections must not be interpreted as unique potholes.
- `data/processed` is 0.50 GB of 640×640 images, so the Colab bundle is a byte-identical copy
  (0.50 GB / 0.51 GB zip); no image is resampled (D-029).
