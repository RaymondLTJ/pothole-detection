# Training Environment

Runtime configuration for the manual Colab fine-tuning runs, and the version constraints that make
the results reproducible.

## 1. Where training happens

| Environment | Role |
|---|---|
| Google Colab, GPU runtime | All real training and evaluation |
| Local Windows machine | Dataset preparation, audits, inference testing |

The local machine has no NVIDIA GPU. Local training is not part of the plan, and any local run is
CPU-only and unusable for real training.

## 2. Pinned versions

| Component | Version | Why |
|---|---|---|
| Python | **3.11** | Project target. Training and backend both require it. |
| `ultralytics` | **`==8.4.153`** | Pinned release for every run; the same version must be used for comparison |
| `torch` | whatever Colab ships | Do not override unless CUDA breaks. |
| CUDA | whatever the Colab runtime provides | Record the actual value per run. |

Pinning `ultralytics` exactly is deliberate. Training behaviour, augmentation defaults, and metric
semantics drift between releases. Using one version for every run removes a source of unexplained
difference between experiments and between runs on different machines.

### Python 3.11 is required

The development machine currently has Python 3.14, whose wheels do not satisfy the pinned
`ultralytics` release. The backend virtual environment must be rebuilt on 3.11 before the pinned
dependency is installed:

```powershell
py -3.11 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Until that rebuild happens, `backend/requirements.txt` cannot be installed into the existing 3.14
venv, and test results from that venv do not represent the supported configuration. This is recorded
as a known environment gap, not a silent fallback.

## 3. GPU capability matrix

The notebook detects the GPU and adapts. It never assumes an accelerator is present.

| GPU | Typical VRAM | Baseline plan | Escalation |
|---|---|---|---|
| Tesla T4 | 15–16 GB | `imgsz=640`, `batch=-1` | On OOM: explicit batch `8` → `4` → `2` |
| Tesla L4 | 22–24 GB | `imgsz=640`, `batch=-1` | Optional resolution probe at `1280` (upsampling; a separate run) |
| A100 | 40 GB+ | `imgsz=640`, `batch=-1` | Optional resolution probe at `1280`; record it, never mix with T4 runs |
| CPU only | — | refused | Full training blocked unless `ALLOW_CPU_SMOKE_TEST=True`, 1 epoch, tiny imgsz |

640 is the native Smartathon resolution, so it is the default everywhere. A larger `imgsz` only
upsamples the image and is a separate experiment, never a silent change.

Cross-GPU comparisons are invalid. A run's `environment_versions.txt` must record the GPU model and
VRAM, and experiment comparisons only hold within the same GPU class.

## 4. Out-of-memory ladder

Apply in order, change one thing at a time, and record the final setting:

1. `batch=-1` → explicit `batch=8`.
2. Still OOM → `batch=4`.
3. Still OOM → `batch=2`.
4. Still OOM → reduce `workers` to `0` and restart the runtime to clear fragmented VRAM.

`imgsz` is not reduced below 640: that is the native Smartathon size, so a smaller value throws away
detail. Do not silently change image size mid-run. A reduced setting is a different experiment
configuration and must be visible in `experiment_config.json`.

## 5. Peak memory recording

Every run records, in `environment_versions.txt` and `experiment_config.json`:

- GPU name and total VRAM
- `torch.cuda.get_device_properties(0).total_memory`
- Peak allocated: `torch.cuda.max_memory_allocated()`
- Peak reserved: `torch.cuda.max_memory_reserved()`
- Final `imgsz`, `batch`, `workers`

Peak memory is sampled after training completes, before the runtime is recycled. Without this, an
OOM report is not actionable and the L4/T4 ladder cannot be tuned.

## 6. Colab runtime hygiene

- Set `Runtime > Change runtime type > GPU` before running anything.
- Drive is mounted by the configuration cell only when `RUNS_ON_DRIVE=True`, and that cell runs before
  the dataset is extracted.
- `cache=False` always. Colab RAM is the usual first limit, not VRAM.
- Restart the runtime between experiments to clear VRAM fragmentation.
- Colab sessions expire. Export artifacts to Drive at the end of **every** experiment section, not
  only at the end of the notebook.
- Free-tier runtimes can be preempted. With `RUNS_ON_DRIVE=True` the run directory (including
  `weights/last.pt`) survives a disconnect; set `RESUME=True` in a new session to continue the same
  run. A resume is logged as part of the same run, not a new one.

## 7. Storage layout on Colab

```
/content/colab_tooling.zip        uploaded once: training/ + AGENTS.md (84 KB, no data)
/content/colab_bundle_v2.zip      uploaded once (or from Drive); E04 dataset v2 (file deleted locally,
                                  D-038; the recipe is kept for reference)
/content/dataset/                 extracted bundle: data.yaml, split_manifest.csv, bundle_report.json,
                                  images/, labels/
/content/runs/                    Ultralytics working directory when RUNS_ON_DRIVE=False
/content/drive/MyDrive/pothole_runs/runs/<EXP>/   run directory on Drive when RUNS_ON_DRIVE=True
                                                  (weights, results.csv; resumable)
/content/drive/MyDrive/pothole_runs/<EXP>/        exported artifacts (metrics, archive)
```

Two archives are uploaded: the dataset bundle (below) and a source-only tooling zip:

```powershell
python training\scripts\make_tooling_zip.py --output dist\colab_tooling.zip
```

The dataset is uploaded as the bundle produced by `training/scripts/prepare_colab_bundle.py`:

```powershell
# E04 / dataset v2
python training\scripts\prepare_colab_bundle.py `
  --source data\processed_v2 --output data\colab_bundle_v2 `
  --max-side 1280 --zip data\colab_bundle_v2.zip `
  --report data\audit_v2\colab_bundle_v2.json --workers 6
```

The measured v2 build produced a 1.78 GB bundle and a 1.78 GB zip from 14,331 images. It resized
5,096 HRP4K images to max side 1280 (JPEG q=92), hardlinked the 9,235 native 640x640 Smartathon images
and all 14,331 label files, and left `split_manifest.csv` byte-identical. That build has since been
deleted together with `data/raw/hrp4k` (D-038); rebuilding it requires downloading HRP4K again and
recreating `data/staging/manifest_v2.csv`. For E01 / Smartathon only
the older command is `--source data\processed --max-side 1600 --zip data\colab_bundle.zip`: 0.50 GB
bundle / 0.51 GB zip, 0 images resized (D-029). `--max-side 0` keeps pixels byte-identical when a
full-size transfer is wanted. EXIF orientation is ignored while building copies, so stored pixels stay
in the annotation coordinate space (D-030).
`data.yaml` inside the bundle still points at the machine that built it; the notebook repoints it at
`DATASET_ROOT` before training.

The exported directory is the canonical record. Anything left only in `/content` is lost when the
session ends.

## 8. Verification before training

The notebook refuses to start a training cell until all of these pass:

- [ ] GPU present (or explicit CPU smoke-test override).
- [ ] `ultralytics.__version__ == "8.4.153"`.
- [ ] Dataset folder contains `images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml`.
- [ ] `data.yaml` declares `nc: 1` and `names: [pothole]`.
- [ ] `split_manifest.csv` present, and its SHA-256 **equal to** the split of record. A mismatch stops
      the notebook (`ALLOW_MANIFEST_MISMATCH = False`) instead of training on a stale bundle.
- [ ] `bundle_report.json` (when present) describes this manifest, and `imgsz <= max_side`.
- [ ] Bundle counts match the split of record and every image's long side is at most `max_side`.
      E04: 14,331 = 11,560 / 1,386 / 1,385, manifest
      `eefc231865070afa337012d8b83e85412dbf52a6b26b5795a724b270cabd3582`.
- [ ] No source image path appears in more than one split; duplicate groups were resolved at split
      time by `create_dataset_split.py`.
- [ ] Class distribution and split counts printed for review.

Any failure stops the notebook. It never trains on data that did not pass these checks.

## 9. Reproducibility checklist

- [ ] Same `ultralytics` version as every compared run.
- [ ] Same `split_manifest.csv` hash across every compared run.
- [ ] Seed fixed and recorded.
- [ ] `deterministic` behaviour noted (it can be slower on Colab).
- [ ] Environment file saved with every run.
- [ ] GPU class recorded, and no cross-class comparisons.
