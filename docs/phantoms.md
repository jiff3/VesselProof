# Synthetic phantom definitions and coordinate conventions

VesselProof generates arrays in NumPy order `(z, y, x)`. Voxel `(k, j, i)`
has centre `(x, y, z) = ((i+1/2)sx, (j+1/2)sy, (k+1/2)sz)` in millimetres.
Before writing, arrays are transposed to NIfTI's conventional `(x, y, z)` order.
The NIfTI affine has axis scale `diag(sx, sy, sz)` and a half-voxel translation,
because NIfTI integer voxel coordinates refer to voxel centres. Saved physical axes are
right-handed `x, y, z`. Ground-truth points and orientations use `[x, y, z]`;
orientations are unit tangent vectors.

The binary mask is the exact sampled mathematical lumen. The CT-like image is
constructed from that mask, then Gaussian blurred in physical units to model
partial volume and perturbed by seeded Gaussian noise. The generator evaluates
one z-slice at a time; it never creates a whole-volume-by-centerline array.

Each tube is the set of points whose plane perpendicular to a sampled centerline
tangent lies within its local radius. A straight tube has centerline
`(x0, y0, z0 + Lt)`, with `t` in `[-1/2, 1/2]`. The tilted tube uses
`(x0 + Lt sin(theta), y0, z0 + Lt cos(theta))`. Elliptical tubes use semi-axes
`r` and `ellipse_ratio*r`; tapering tubes linearly vary radius from `r` to
`taper_ratio*r`.

The curved tube adds `A(4t^2 - 1)` in x. The tortuous tube adds
`A sin(2 pi c (t+1/2))` in x and `0.55 A cos(2 pi c (t+1/2))` in y. The focal
bulge multiplies radius by `1 + (bulge_ratio-1) exp(-t^2/(2w^2))`.

Ground truth includes sampled centerline position, cumulative arc length, unit
orientation, local diameters, cross-sectional areas, total vessel length, and
NIfTI affine. Circular area is `pi r^2`; elliptical area is `pi r_major r_minor`.
