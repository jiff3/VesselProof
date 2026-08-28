# Classical vessel geometry pipeline

`vesselproof vessel analyze` accepts a CT NIfTI volume and a binary vessel-mask
NIfTI. It first runs strict image/mask geometry QC, then reads the NIfTI array
in `(i, j, k)` voxel order. It never interprets an index difference as a
physical distance: all points, mesh vertices, graph weights, volume, bounding
boxes, and centreline samples are transformed through the affine into RAS+
millimetres.

Cleanup is deliberately conservative. 26-connected components below a
configurable physical-volume threshold are removed, the largest retained
component can be selected, and optional hole filling and physical-radius binary
closing are available. The padded crop's affine is `original_affine` multiplied
by its voxel-index translation, preserving the world coordinate at local voxel
`(0, 0, 0)`.

Marching cubes operates on the padded crop in voxel coordinates. Its vertices
are then affine-transformed to physical millimetres before surface-area
calculation and PLY/STL export. Mask volume is occupied-voxel count times the
absolute affine spatial determinant, which remains valid for oblique geometry.

For the centreline, the mask is optionally nearest-neighbour resampled for
thinning onto an isotropic physical grid. This is only a working grid; all
returned points remain in source physical coordinates. A 3-D skeleton becomes
a 26-neighbour graph whose edge weights are physical affine distances. Redundant
diagonal edges with an occupied orthogonal intermediate voxel are removed to
avoid graph shortcuts. Tiny endpoint-to-branch spurs are removed in millimetres,
then the longest physically weighted endpoint path is selected. Loops, missing
endpoints, disconnected skeleton fragments, and branch selections are recorded
as QC flags rather than silently treated as simple vessels.

The selected path is smoothed with a 3-D spline in physical space, arc-length
parameterized, and resampled at the configured physical interval. Phantom
validation compares every recovered sample to the known centreline with a
physical nearest-neighbour query and writes mean, median, p95, maximum, and
length-error metrics to `vessel_metrics.json`.
