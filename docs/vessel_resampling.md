# Vessel-centred physical resampling

VesselProof centreline points are physical RAS+ `[x, y, z]` millimetres. Each
sample receives a unit tangent from the derivative with respect to physical arc
length. The first transverse vector is a projected cardinal axis; every later
vector is parallel transported by the minimum Rodrigues rotation between
successive tangents. Its second transverse vector is the tangent cross the first
one. This is a rotation-minimizing orthonormal frame and avoids independent
per-slice axis choices and 180-degree flips.

Plane locations are formed directly in world coordinates:
`p(u, v) = centre + u * normal_u + v * normal_v`. They are inverse-affine mapped
to NIfTI `(i, j, k)` coordinates before `scipy.ndimage.map_coordinates`
interpolation. Continuous CT defaults to linear interpolation; masks default to
nearest-neighbour interpolation. Conventional axial MPR is the physical RAS-z
plane, while `sample_plane` supports arbitrary oblique normals.

Every centreline cross section measures pixel area in mm², area-equivalent
diameter, convex-hull maximum/minimum caliper diameter, covariance-equivalent
major/minor axes, axis ratio, eccentricity, tangent, and curvature. A curved
planar reformation uses centreline arc length as its vertical coordinate and the
propagated first transverse axis as its lateral coordinate.

The obliquity experiment uses known tilted-cylinder phantoms and reports real
mask measurements. For a circular cylinder at tilt `theta`, conventional axial
area is expected to grow approximately as `1/cos(theta)`; centreline-orthogonal
area remains constant apart from voxel discretization. Outputs are CSV/JSON plus
measurement-bias and representative-plane figures.
