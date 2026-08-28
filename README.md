# VesselProof — Reproducibility of 3D Vascular Measurements

VesselProof is a quantitative imaging study of how vessel orientation, measurement-plane selection, centerline placement, segmentation boundaries, and image resolution affect measurements derived from 3D CT angiography. It is an independent, CPU-first research-code project: no segmentation model, dashboard, service, or clinical decision support is included.

## Motivation and scientific question

Quantitative vascular measurements are often reported as if they were intrinsic properties of anatomy. In practice, they also depend on image geometry and post-processing decisions. VesselProof asks:

> How much can realistic post-processing choices change 3D CTA-derived vascular area and diameter measurements when all computations are performed in physical millimetres?

The project first tests the geometry with analytically defined vascular phantoms, then provides an explicitly bounded workflow for a public CTA cohort. It reports generated evidence only; it does not claim diagnostic validity, patient benefit, or clinical readiness.

## Workflow

```text
CTA + mask
    → geometry QC
    → 3D reconstruction
    → centerline
    → orthogonal MPR
    → quantitative measurements
    → controlled perturbations
    → reproducibility statistics
```

All public point coordinates are RAS+ physical `(x, y, z)` millimetres. NIfTI arrays remain `(i, j, k)` and are transformed with the image affine before any geometric calculation. DICOM slice order is derived from physical positions and the image-orientation normal, never `InstanceNumber`.

## What is implemented

- Deterministic CT-like NIfTI phantoms with masks and ground truth: straight, tilted, elliptical, tapering, curved, tortuous, and smoothly bulged tubes.
- NIfTI and conventional CT DICOM geometry QC, including physical spacing/orientation checks, affine agreement, duplicate DICOM slices, gaps, nonuniform spacing, mixed series, and unsafe geometry flags.
- Mask cleanup, physical-space mesh generation, graph-based centerline extraction, branch/loop QC, parallel-transport frames, oblique MPR, curved reformation, and orthogonal cross-sectional measurements.
- Incremental, deterministic perturbation experiments for plane-angle error, centreline displacement, physical mask erosion/dilation, through-plane resolution, interpolation, and axial-versus-orthogonal measurement.
- Case-clustered bootstrap summaries and Bland–Altman analysis that do not treat repeated centreline positions as independent scans.

Further coordinate conventions and definitions are documented in [phantoms](docs/phantoms.md), [geometry QC](docs/geometry_qc.md), [vessel geometry](docs/vessel_geometry.md), [resampling](docs/vessel_resampling.md), and [perturbation experiments](docs/perturbation_experiments.md).

## Executed synthetic findings

The checked-in figures below were created from the executed default synthetic study (2,268 perturbation records across 21 configured synthetic cases, plus 20 orientation-sweep measurements). They are validation and sensitivity results, not clinical estimates.

- Across four independently configured tilted-cylinder conditions, axial-minus-orthogonal diameter increased by a mean **0.652% per degree** of tilt (case-bootstrap 95% interval **0.629% to 0.682%**); the median within-condition Spearman association was **1.000**.
- For the 21 synthetic cases, the case-level axial-minus-orthogonal diameter bias was **0.672 mm** (limits of agreement **−1.441 to 2.784 mm**).
- The largest mean case-level absolute diameter change was from controlled segmentation-boundary offsets: **24.828%** (95% interval **22.484% to 27.113%**). Plane-angle and centreline-position perturbations averaged **2.566%** and **1.259%**, respectively.

These values are read from the generated [`results/summary.json`](results/summary.json) during finalization and are also reproduced in the machine-generated [statistical report](docs/report.md).

<p align="center">
  <img src="docs/figures/synthetic_ground_truth_and_orientation.png" width="48%" alt="Synthetic ground-truth accuracy and orientation sensitivity">
  <img src="docs/figures/synthetic_axial_orthogonal_bland_altman.png" width="48%" alt="Synthetic axial versus orthogonal Bland-Altman plot">
</p>
<p align="center">
  <img src="docs/figures/synthetic_perturbation_sensitivity.png" width="48%" alt="Synthetic perturbation sensitivity">
  <img src="docs/figures/synthetic_instability_vs_geometry.png" width="48%" alt="Synthetic instability versus geometry">
</p>
<p align="center">
  <img src="docs/figures/obliquity_representative.png" width="58%" alt="Representative synthetic orthogonal and axial measurement planes">
</p>

## Axial versus centreline-orthogonal measurements

An axial section is perpendicular to the scanner/world `z` direction. It is a true vessel cross section only when the vessel is parallel to that direction. VesselProof estimates a smoothed centreline in physical space, computes a stable parallel-transport frame, and samples a plane normal to the local tangent. Area, area-equivalent diameter, major/minor axes, and eccentricity are then measured on that centreline-orthogonal mask section. The orientation sweep uses tilted cylinders with known diameter and area specifically to test this distinction.

## Public CTA cohort

The optional real-data workflow targets [AortaSeg-60 on Zenodo](https://zenodo.org/records/18147026), an open dataset of 60 thoraco-abdominal CTA/non-contrast CT scans with automatically generated aortic masks. The dataset paper reports the CC0 1.0 license. Cite both the dataset DOI (`10.5281/zenodo.18147026`) and El Rahal D, Rotzinger DC, Fahrni G. *AortaSeg-60: an open real-world CT-angiography dataset of the aorta with automated segmentation masks and pathological variability*. GigaByte. 2026. doi:10.46471/gigabyte.183.

No medical images are included in this repository. Follow the manual download, storage, pairing, and citation instructions in [data/README.md](data/README.md). The release finalization had no locally available CTA data, so no CTA figures or clinical-cohort numerical findings are shown or implied here.

## Installation

VesselProof supports Python 3.8–3.11 and is designed for CPU-only use.

```bash
git clone <your-fork-or-clone-url>
cd vesselproof
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

## Quick start

Generate and validate the seven configured phantoms:

```bash
python -m vesselproof phantom generate --config configs/phantoms.yaml --output-dir results/phantoms
python -m vesselproof phantom validate --output-dir results/phantoms --name tortuous
```

Inspect the full command-line interface with `python -m vesselproof --help`. Errors such as incompatible image/mask geometry or untrustworthy centreline topology return a nonzero code where appropriate and are recorded in QC output rather than silently repaired.

## Reproduce the synthetic study

This single command runs the complete configured orientation sweep, 21-case perturbation study, and statistical analysis. It is resumable, deterministic, processes one phantom at a time, and retains compact measurements and figures rather than duplicate volumes.

```bash
python scripts/reproduce_synthetic_study.py --output-root results/synthetic_study
```

For a fast clean-install check that exercises phantom generation, geometry, centreline recovery, and a small perturbation run:

```bash
python scripts/reproduce_synthetic_study.py --smoke --output-root results/smoke
```

## Run the configured CTA cohort

After manually obtaining AortaSeg-60 and placing it outside Git, process the deterministic default of up to 30 geometry-valid studies:

```bash
python -m vesselproof cohort aortaseg60 --dataset-root D:\datasets\AortaSeg-60 --config configs/aortaseg60_cohort.yaml --output-dir results/aortaseg60_cohort
python -m vesselproof statistics run --config configs/statistics.yaml
```

The default processes one case at a time, crops around the aorta before expensive work, and saves a manifest, measurements, QC figures, and selected compact outputs. Exclusions remain in the manifest with their reason. Use the separate full-cohort configuration only after checking available storage and runtime.

## Resource expectations

The executed default synthetic study produced 2,268 tidy records, 20 orientation-sweep records, four statistical figures, and compact CSV/JSON summaries; it does not retain a collection of perturbed 3D volumes. The code is designed for a 16 GB RAM, CPU-only workstation by holding a single source volume and its working arrays at a time. AortaSeg-60’s official compressed release is approximately 16 GB; plan additional external working space for extraction, keep raw data out of the repository, and use the bounded 30-study configuration unless resources permit a full cohort.

## Repository structure

```text
src/vesselproof/       reusable physical-space analysis library and CLI
configs/               versioned, reproducible experiment settings
scripts/               complete synthetic-study runner
tests/                 unit and lightweight end-to-end tests
data/README.md         public-data acquisition, policy, and citation
docs/                  mathematical definitions, generated report, publication figures
results/               ignored local experiment outputs
.github/workflows/     dataset-free continuous integration
```

## Limitations

The phantoms simplify anatomy and image formation. Their ground truth validates geometry, not clinical performance. AortaSeg-60 masks are automated post-processing outputs rather than anatomical truth. Centreline recovery can be flagged as untrustworthy for loops, disconnected fragments, severe branching, or degenerate topology; those cases should be retained as QC exclusions. The available release results are synthetic because no CTA cohort was locally available at finalization.

## Research use only

VesselProof is research code for quantitative imaging-methods and reproducibility studies. It is not a medical device, is not validated for diagnosis or treatment, and must not be used for clinical decision-making.

## License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for
software and AortaSeg-60 citation metadata.
