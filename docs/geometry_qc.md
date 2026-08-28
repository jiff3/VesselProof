# Medical-image geometry QC

VesselProof treats voxel indices as coordinates only after applying a physical
affine. The reusable `voxel_to_physical` and `physical_to_voxel` functions use
the convention `(i, j, k) <-> (x, y, z)` and support arbitrary invertible
affines, including anisotropic spacing and rotated directions.

NIfTI input is interpreted in its affine's physical RAS+ coordinate system.
The report exposes image shape, affine, axis spacing, direction cosines, origin,
orientation labels, finite-value/intensity summaries, and optional mask
agreement. Shape or affine disagreement is an error.

DICOM input is interpreted in DICOM patient LPS millimetres. A DICOM voxel is
`(column, row, sorted-slice)`: columns follow the first three values of
`ImageOrientationPatient` with the column pixel spacing, rows follow the second
three values with the row pixel spacing, and slices follow their cross-product
normal. The inspector computes each slice's scalar projection of
`ImagePositionPatient` onto that normal and sorts by it. It deliberately ignores
`InstanceNumber` for geometry.

Position comparisons use a 0.01 mm tolerance; orientation comparisons use
1e-4; and spacing comparisons allow the greater of 0.01 mm or 1% of the median
spacing. Strict mode raises/stops on errors. Permissive mode returns a complete
report with warnings and errors so a caller can make an explicit decision.

`write_synthetic_dicom_series` converts a phantom NIfTI to conventional
single-frame CT DICOM in LPS space and creates valid, shuffled, reversed,
duplicate, missing, orientation-inconsistent, and nonuniform-spacing fixtures
for repeatable tests.
