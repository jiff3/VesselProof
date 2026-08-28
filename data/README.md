# Data policy and AortaSeg-60 acquisition

This directory is intentionally free of source imaging data. Never commit raw
medical images, masks, extracted archives, or patient-derived data. The
repository `.gitignore` excludes everything under `data/` except this document.
Derived tables and QC figures belong under the ignored `results/` directory.

## Verified public source

The preferred public cohort is **AortaSeg-60**, Zenodo record/version 1.1,
DOI `10.5281/zenodo.18147026`:

- Official record: <https://zenodo.org/records/18147026>
- Dataset description: 60 thoraco-abdominal CTA and non-contrast CT scans,
  arranged in six ten-case category archives (`Anev`, `Dissec`, `Nat`, `Old`,
  `Ven`, `Young`). Each case supplies a NIfTI CT and TotalSegmentator-derived
  aortic mask.
- License: CC0 1.0 Universal, as stated by the dataset paper. The masks are
  fully automated and not manually corrected; treat them as realistic
  post-processing inputs, not anatomical ground truth.
- Cite the dataset DOI above and El Rahal D, Rotzinger DC, Fahrni G,
  *AortaSeg-60: an open real-world CT-angiography dataset of the aorta with
  automated segmentation masks and pathological variability*, GigaByte,
  2026, doi:10.46471/gigabyte.183.

The record is currently open and exposes direct category-archive downloads;
no automated downloader is included here. This avoids bypassing host controls
and lets users manage local storage. The compressed release is approximately
16 GB, so do not download/extract it into a location without adequate capacity.

## Manual procedure

1. Visit the official Zenodo record and download the category archives needed
   for the intended cohort. Download and extract them one archive at a time if
   free disk space is limited; verify Zenodo's published MD5 checksum before
   deleting an archive.
2. Keep the extracted paired NIfTI files below an external data root, for
   example `D:\datasets\AortaSeg-60\`. The discovery code searches
   recursively and recognizes conventional `ct`/`cta`/`image` filenames paired
   with `mask`/`seg`/`label`/`aorta` filenames. It also supports a case folder
   containing exactly one CT NIfTI and one mask NIfTI.
3. Set `VESSELPROOF_AORTASEG_ROOT` or edit `dataset_root` in a local copy of
   `configs/aortaseg60_cohort.yaml`. Do not commit that local copy if it embeds
   machine-specific paths.
4. Run the cohort command below. A missing root, ambiguous pair, geometry
   mismatch, empty/small mask, untrustworthy centerline, or processing failure
   is retained in the cohort manifest with an exclusion reason.

```bash
python -m vesselproof cohort aortaseg60 \
  --dataset-root D:\datasets\AortaSeg-60 \
  --config configs/aortaseg60_cohort.yaml \
  --output-dir results/aortaseg60_cohort
```

The default selects the first 30 geometry-valid studies in deterministic case-ID
order. Use `configs/aortaseg60_full_cohort.yaml` (with its root edited locally)
or set `max_cases: null` in a separate local configuration to process every
usable study. Each case is cropped around the aorta, processed on CPU one at a
time, and only produces compact metrics, CSV/JSON manifests, and QC figures.
No cropped CT volumes, resampled volumes, or exported mesh files are retained
by the default real-cohort configuration.
