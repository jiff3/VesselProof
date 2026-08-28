# Perturbation experiment engine

VesselProof evaluates an existing image, binary mask, and smoothed centreline
in physical RAS+ millimetres. It is deliberately a measurement-reproducibility
study, not a segmentation model: a CT image is sampled continuously, while a
binary mask is always sampled with nearest-neighbour interpolation.

For every selected physical arc-length position, the centreline-orthogonal
section is the baseline. The engine emits an append-only tidy CSV record for
each completed perturbation, so interrupted runs retain their completed work.
A deterministic run key prevents duplicate records on resumption; an output
directory rejects a different configuration hash to avoid mixing experiments.

## Perturbations

- Plane angle errors use Rodrigues rotation of the ideal physical tangent by
  positive and negative 2, 5, 10, and 15 degree rotations around both stable
  parallel-transport transverse axes.
- Centreline-position errors select the actual centreline frame at arc-length
  `s ± 1`, `s ± 2`, and `s ± 3` mm. They therefore model choosing the wrong
  longitudinal location, rather than an arbitrary voxel-index translation.
- Boundary offsets are signed Euclidean distance transforms evaluated with the
  three affine-column voxel spacings. Positive offsets expand and negative
  offsets erode the binary mask by approximately the requested mm distance.
- Through-plane resolution is a source-k Gaussian PSF with the requested
  effective FWHM. The image is filtered as continuous data; mask occupancy is
  filtered then thresholded to create a new discrete mask. A target finer than
  the source k spacing is reported as unsupported instead of invented.
- Linear and cubic B-spline choices affect only continuous CT sampling. The
  mask remains nearest-neighbour by design, so a mask-derived measurement can
  legitimately show no interpolation effect in this no-resegmentation study.
- Conventional physical world-z axial sections are recorded beside the
  centreline-orthogonal baseline.

`perturbation_measurements.csv` uses explicit `_mm` and `_mm2` column names.
It includes baseline values, true synthetic values when available, perturbation
magnitude and direction, centreline distance, local curvature, source seed,
replicate, and QC state. No perturbation volumes are saved.

Run the broad deterministic phantom study with:

```bash
python -m vesselproof vessel synthetic-sensitivity-experiment \
  --config configs/synthetic_sensitivity_experiment.yaml \
  --output-dir results/synthetic_sensitivity_experiment
```

For an already analysed NIfTI case:

```bash
python -m vesselproof vessel perturbation-experiment \
  --image image.nii.gz --mask vessel_mask.nii.gz \
  --centerline-metrics vessel_metrics.json \
  --config configs/perturbation_experiment.yaml \
  --output-dir results/case_perturbations --case-id case_001
```

The figures summarize observed effects, not a forced conclusion. Feature plots
show individual valid observations against diameter, tilt, local curvature, and
configured tortuosity amplitude; unsupported and empty sections remain in CSV
with their QC status but are omitted from effect summaries.
