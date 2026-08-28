# VesselProof statistical report

## Motivation

VesselProof is a quantitative medical-image-analysis and reproducibility study of how post-processing choices affect three-dimensional vascular measurements. It does not evaluate diagnostic validity, patient outcomes, or clinical readiness.

## Methods

This report was generated from machine-written CSV/JSON outputs listed in `results/summary.json`. Measurements were analysed in physical millimetres and square millimetres. Repeated centreline locations were averaged within synthetic case or CTA case before inferential summaries. Bootstrap confidence intervals used 2000 case-level resamples with confidence level 0.95.

## Synthetic Validation

Synthetic ground-truth validation was available for 4 independently configured tilted-cylinder cases. The mean case-level change in axial-minus-orthogonal diameter per degree of tilt was 0.652% per degree (bootstrap interval 0.629 to 0.682). The median within-case Spearman orientation association was 1.000.

Generated figures: `results/figures/synthetic_ground_truth_and_orientation.png`, `results/figures/synthetic_axial_orthogonal_bland_altman.png`, `results/figures/synthetic_perturbation_sensitivity.png`, and `results/figures/synthetic_instability_vs_geometry.png`.

## CTA Cohort

CTA perturbation rows available for statistical analysis: 0. CTA cases processed: 0. Current cohort status: not_available. DATASET_ROOT_MISSING: data\aortaseg-60

No CTA representative-aorta, measurement-plane, or CTA statistical figure is generated without processed CTA records.

## Perturbation Experiments

| Perturbation | Mean case-level absolute diameter difference (%) | Median (%) | Bootstrap interval (%) |
| --- | ---: | ---: | --- |
| measurement_plane | 8.903 | 0.602 | 3.251 to 15.452 |
| plane_angle_error | 2.566 | 2.282 | 2.013 to 3.180 |
| centerline_position_error | 1.259 | 0.775 | 0.646 to 1.983 |
| segmentation_boundary_offset | 24.828 | 25.221 | 22.484 to 27.113 |
| through_plane_resolution | 0.039 | 0.000 | 0.000 to 0.101 |

## Statistical Methods

Axial-versus-orthogonal diameter comparisons use case-level Bland–Altman summaries and a repeatability coefficient. Sensitivity summaries use case-level aggregation followed by nonparametric case bootstrap. Geometry associations use Spearman correlations across case aggregates. ICC is not reported because this design does not provide independent repeated raters or an appropriate reliability design. Coefficients of variation are not reported because different centreline locations reflect anatomy as well as measurement perturbation.

## Results

For synthetic axial-versus-orthogonal diameter, the case-level bias was 0.672 mm, with limits of agreement -1.441 to 2.784 mm and repeatability coefficient 2.112 mm across 21 cases. Synthetic geometry-association results are written to `results/tables/synthetic_geometry_associations.csv`; eccentricity was not available in the perturbation input and is therefore not inferred.

## Limitations

The synthetic findings are validation and sensitivity results for mathematically controlled phantoms. The current CTA cohort has status `not_available`; no clinical cohort effect estimate is reported when no processed CTA perturbation records exist. AortaSeg-60 masks are automated post-processing outputs, so future real-cohort analysis will quantify reproducibility relative to those masks rather than establish anatomical truth.

## Conclusions

The executed analyses provide synthetic measurement-sensitivity evidence and a reproducible statistical framework for future public CTA cohort outputs. Conclusions are restricted to quantitative measurement behavior in the available generated data.
