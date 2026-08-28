"""Physical-space vessel geometry and non-learning centerline extraction.

NIfTI arrays are indexed ``(i, j, k)`` (x/y/z voxel axes). Every geometric
quantity reported by this module is transformed through the image affine into
physical millimetres; the code never treats index distance as a millimetre.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import networkx as nx
import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
try:  # scikit-image renamed this API after the supported 0.16 baseline.
    from skimage.measure import marching_cubes
except ImportError:  # pragma: no cover - exercised on older local installations
    from skimage.measure import marching_cubes_lewiner as marching_cubes
from skimage.measure import mesh_surface_area
from skimage.morphology import skeletonize_3d

from .geometry import affine_geometry, inspect_nifti, voxel_to_physical


@dataclass
class VesselPipelineConfig:
    """Configuration for conservative cleanup, mesh, and centerline recovery."""

    min_component_volume_mm3: float = 10.0
    keep_largest_component: bool = True
    fill_holes: bool = False
    closing_radius_mm: float = 0.0
    bounding_box_padding_mm: float = 3.0
    skeleton_spur_length_mm: float = 3.0
    centerline_resample_mm: float = 1.0
    spline_smoothing_mm: float = 0.25
    skeleton_isotropic_spacing_mm: float | None = None
    mesh_format: str = "ply"
    figure_face_limit: int = 12000
    render_figure: bool = True
    export_mesh: bool = True
    save_cropped_volumes: bool = True

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any]) -> "VesselPipelineConfig":
        return cls(**dict(mapping))

    def validate(self) -> None:
        if self.min_component_volume_mm3 < 0 or self.closing_radius_mm < 0 or self.bounding_box_padding_mm < 0:
            raise ValueError("cleanup and padding distances must be non-negative")
        if self.skeleton_spur_length_mm < 0 or self.centerline_resample_mm <= 0 or self.spline_smoothing_mm < 0:
            raise ValueError("centerline distances must be non-negative and resampling interval positive")
        if self.skeleton_isotropic_spacing_mm is not None and self.skeleton_isotropic_spacing_mm <= 0:
            raise ValueError("skeleton_isotropic_spacing_mm must be positive when set")
        if self.mesh_format.lower() not in {"ply", "stl"}:
            raise ValueError("mesh_format must be 'ply' or 'stl'")


def _voxel_volume_mm3(affine: np.ndarray) -> float:
    return float(abs(np.linalg.det(np.asarray(affine, float)[:3, :3])))


def _physical_structuring_element(affine: np.ndarray, radius_mm: float) -> np.ndarray:
    """Return an ellipsoidal voxel kernel defined by physical affine distance."""
    if radius_mm <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    axis_lengths = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    half_width = np.ceil(radius_mm / axis_lengths).astype(int)
    offsets = np.stack(np.meshgrid(*(np.arange(-w, w + 1) for w in half_width), indexing="ij"), axis=-1)
    physical = offsets @ np.asarray(affine)[:3, :3].T
    return np.linalg.norm(physical, axis=-1) <= radius_mm + 1e-10


def clean_vessel_mask(mask: np.ndarray, affine: np.ndarray, config: VesselPipelineConfig) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove tiny fragments, retain a main structure, and apply optional conservative cleanup."""
    config.validate()
    vessel = np.asarray(mask, dtype=bool)
    if vessel.ndim != 3:
        raise ValueError("vessel mask must be three-dimensional")
    structure = ndimage.generate_binary_structure(3, 3)
    labels, count = ndimage.label(vessel, structure=structure)
    voxel_volume = _voxel_volume_mm3(affine)
    component_sizes = np.bincount(labels.ravel())[1:]
    component_volumes = component_sizes.astype(float) * voxel_volume
    keep_labels = np.flatnonzero(component_volumes >= config.min_component_volume_mm3) + 1
    removed_tiny = int(count - len(keep_labels))
    cleaned = np.isin(labels, keep_labels)
    if config.keep_largest_component and keep_labels.size:
        largest_label = keep_labels[np.argmax(component_volumes[keep_labels - 1])]
        cleaned = labels == largest_label
    if config.fill_holes:
        cleaned = ndimage.binary_fill_holes(cleaned)
    if config.closing_radius_mm > 0:
        cleaned = ndimage.binary_closing(cleaned, structure=_physical_structuring_element(affine, config.closing_radius_mm))
    final_labels, final_count = ndimage.label(cleaned, structure=structure)
    return cleaned.astype(bool), {
        "input_component_count": int(count), "input_component_volumes_mm3": component_volumes.tolist(),
        "removed_tiny_components": removed_tiny, "retained_component_count": int(final_count),
        "fill_holes": config.fill_holes, "closing_radius_mm": config.closing_radius_mm,
        "voxel_volume_mm3": voxel_volume,
    }


def crop_to_vessel(mask: np.ndarray, image: np.ndarray, affine: np.ndarray, padding_mm: float) -> dict[str, Any]:
    """Crop image/mask to a padded box and update affine origin for local coordinates."""
    indices = np.argwhere(mask)
    if not len(indices):
        raise ValueError("Cannot crop an empty vessel mask")
    geometry = affine_geometry(affine)
    spacing = np.asarray(geometry["spacing_mm"])
    padding = np.ceil(padding_mm / spacing).astype(int)
    lower = np.maximum(indices.min(axis=0) - padding, 0)
    upper = np.minimum(indices.max(axis=0) + padding + 1, np.asarray(mask.shape))
    slices = tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper))
    translation = np.eye(4)
    translation[:3, 3] = lower
    cropped_affine = np.asarray(affine, float) @ translation
    return {
        "image": image[slices], "mask": mask[slices], "affine": cropped_affine, "slices": slices,
        "lower_ijk": lower, "upper_ijk_exclusive": upper,
    }


def _mask_bounding_box(mask: np.ndarray, affine: np.ndarray) -> dict[str, Any]:
    indices = np.argwhere(mask)
    lower = indices.min(axis=0)
    upper = indices.max(axis=0) + 1  # Cell-edge, not centre, limits.
    corners = np.asarray(list(product(*zip(lower, upper))), dtype=float)
    world = voxel_to_physical(corners, affine)
    axis_lengths = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    return {
        "voxel_bounds_ijk": {"lower": lower.tolist(), "upper_exclusive": upper.tolist()},
        "lattice_axis_dimensions_mm": ((upper - lower) * axis_lengths).tolist(),
        "world_aabb_min_mm": world.min(axis=0).tolist(), "world_aabb_max_mm": world.max(axis=0).tolist(),
        "world_aabb_dimensions_mm": (world.max(axis=0) - world.min(axis=0)).tolist(),
    }


def generate_surface_mesh(mask: np.ndarray, affine: np.ndarray) -> dict[str, Any]:
    """Marching-cubes surface with vertices transformed exactly into physical mm."""
    vessel = np.asarray(mask, dtype=bool)
    if vessel.ndim != 3 or not vessel.any():
        raise ValueError("Surface generation requires a non-empty 3-D mask")
    if np.all(vessel):
        raise ValueError("Mask fills crop boundary; add physical padding before marching cubes")
    vertices_ijk, faces, _, _ = marching_cubes(vessel.astype(np.float32), level=0.5, spacing=(1.0, 1.0, 1.0))
    vertices_mm = voxel_to_physical(vertices_ijk, affine)
    return {
        "vertices_ijk": vertices_ijk, "vertices_mm": vertices_mm, "faces": faces.astype(np.int32),
        "surface_area_mm2": float(mesh_surface_area(vertices_mm, faces)),
    }


def _neighbor_offsets(affine: np.ndarray) -> list[tuple[tuple[int, int, int], float]]:
    matrix = np.asarray(affine, float)[:3, :3]
    result = []
    for offset in product((-1, 0, 1), repeat=3):
        if offset == (0, 0, 0):
            continue
        result.append((offset, float(np.linalg.norm(matrix @ np.asarray(offset, float)))))
    return result


def skeleton_graph(skeleton: np.ndarray, affine: np.ndarray) -> nx.Graph:
    """Create a 26-connected skeleton graph with physically weighted edges."""
    graph = nx.Graph()
    nodes = {tuple(int(value) for value in point) for point in np.argwhere(skeleton)}
    graph.add_nodes_from(nodes)
    for node in nodes:
        node_array = np.asarray(node)
        for offset, weight in _neighbor_offsets(affine):
            neighbor = tuple(node_array + np.asarray(offset))
            # A diagonal edge is redundant when the same local skeleton has an
            # occupied orthogonal intermediate voxel. Removing that triangle
            # avoids artificial branchpoints/shortcuts while retaining true
            # diagonal runs, which have no such intermediate support.
            nonzero_axes = np.flatnonzero(np.asarray(offset))
            has_intermediate = any(
                tuple(node_array + np.eye(3, dtype=int)[axis] * offset[axis]) in nodes
                for axis in nonzero_axes
            ) if len(nonzero_axes) > 1 else False
            if neighbor in nodes and node < neighbor and not has_intermediate:
                graph.add_edge(node, neighbor, weight=weight)
    return graph


def _path_length(graph: nx.Graph, path: list[tuple[int, int, int]]) -> float:
    return float(sum(graph.edges[left, right]["weight"] for left, right in zip(path, path[1:])))


def _prune_spurs(graph: nx.Graph, threshold_mm: float) -> tuple[nx.Graph, int]:
    """Iteratively remove endpoint-to-branch paths shorter than a physical threshold."""
    pruned = graph.copy()
    removed = 0
    if threshold_mm <= 0:
        return pruned, removed
    changed = True
    while changed:
        changed = False
        for endpoint in [node for node, degree in pruned.degree() if degree == 1]:
            path = [endpoint]
            previous = None
            current = endpoint
            while True:
                next_nodes = [node for node in pruned.neighbors(current) if node != previous]
                if not next_nodes:
                    break
                next_node = next_nodes[0]
                path.append(next_node)
                previous, current = current, next_node
                if pruned.degree(current) != 2:
                    break
            # Only a branch-attached terminal segment is a spur. Do not erode a whole unbranched vessel.
            if len(path) > 1 and pruned.degree(path[-1]) >= 3 and _path_length(pruned, path) < threshold_mm:
                pruned.remove_nodes_from(path[:-1])
                removed += len(path) - 1
                changed = True
                break
    return pruned, removed


def _largest_graph_component(graph: nx.Graph) -> tuple[nx.Graph, int]:
    components = list(nx.connected_components(graph))
    if not components:
        return nx.Graph(), 0
    if len(components) == 1:
        return graph.copy(), 1
    # Prefer the component with longest weighted geodesic span, then number of nodes.
    def score(component: set[Any]) -> tuple[float, int]:
        subgraph = graph.subgraph(component)
        lengths = nx.all_pairs_dijkstra_path_length(subgraph, weight="weight")
        maximum = max((max(row.values()) for _, row in lengths), default=0.0)
        return maximum, len(component)
    best = max(components, key=score)
    return graph.subgraph(best).copy(), len(components)


def _principal_path(graph: nx.Graph) -> tuple[list[tuple[int, int, int]] | None, list[str], bool]:
    flags: list[str] = []
    if graph.number_of_nodes() < 2:
        return None, ["DEGENERATE_SKELETON"], False
    endpoints = [node for node, degree in graph.degree() if degree == 1]
    branches = [node for node, degree in graph.degree() if degree >= 3]
    if not endpoints:
        return None, ["LOOP_WITHOUT_ENDPOINTS"], False
    if len(endpoints) < 2:
        return None, ["INSUFFICIENT_ENDPOINTS"], False
    if branches:
        flags.append("BRANCHING_SKELETON_PRINCIPAL_PATH_SELECTED")
    # The physical weighted endpoint diameter is the defensible principal path for a tree/branched skeleton.
    best_pair = None
    best_distance = -np.inf
    for source in endpoints:
        distances = nx.single_source_dijkstra_path_length(graph, source, weight="weight")
        for target in endpoints:
            if target in distances and distances[target] > best_distance:
                best_pair, best_distance = (source, target), distances[target]
    if best_pair is None:
        return None, flags + ["NO_CONNECTED_ENDPOINT_PAIR"], False
    return nx.shortest_path(graph, *best_pair, weight="weight"), flags, True


def _smooth_and_resample(points_mm: np.ndarray, step_mm: float, smoothing_mm: float) -> tuple[np.ndarray, float]:
    """Spline-smooth a path in physical space and resample it by physical arc length."""
    if len(points_mm) < 2:
        return points_mm, 0.0
    raw_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points_mm, axis=0), axis=1))]
    if raw_arc[-1] <= 0:
        return points_mm[:1], 0.0
    if len(points_mm) >= 4:
        try:
            spline, _ = splprep(points_mm.T, u=raw_arc / raw_arc[-1], s=(smoothing_mm ** 2) * len(points_mm), k=min(3, len(points_mm) - 1))
            dense_u = np.linspace(0.0, 1.0, max(200, int(np.ceil(raw_arc[-1] / step_mm)) * 12))
            dense = np.column_stack(splev(dense_u, spline))
        except (ValueError, TypeError):
            dense = points_mm
    else:
        dense = points_mm
    dense_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    length = float(dense_arc[-1])
    desired = np.r_[np.arange(0.0, length, step_mm), length]
    resampled = np.column_stack([np.interp(desired, dense_arc, dense[:, axis]) for axis in range(3)])
    return resampled, length


def _resample_mask_for_skeleton(mask: np.ndarray, affine: np.ndarray, target_spacing_mm: float | None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Nearest-neighbour resample to an isotropic physical grid for unbiased thinning.

    The output affine is constructed from the actual index scale used by SciPy,
    preserving source-grid end-point world coordinates even after rounding.
    """
    source_shape = np.asarray(mask.shape, dtype=int)
    source_spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    # Default to the finest acquired axis. Narrow/tapered anatomy can request
    # a finer grid explicitly; this avoids unnecessary RAM/time expansion for
    # routine large clinical volumes.
    target = float(target_spacing_mm or source_spacing.min())
    requested_zoom = source_spacing / target
    if np.allclose(requested_zoom, 1.0, rtol=0.0, atol=1e-6):
        return np.asarray(mask, bool), np.asarray(affine, float), {
            "resampled": False, "source_spacing_mm": source_spacing.tolist(), "skeleton_spacing_mm": source_spacing.tolist(),
        }
    resampled = ndimage.zoom(np.asarray(mask, np.uint8), zoom=requested_zoom, order=0, mode="constant", cval=0, prefilter=False) > 0
    output_shape = np.asarray(resampled.shape, dtype=int)
    scale = np.ones(3, dtype=float)
    valid = (source_shape > 1) & (output_shape > 1)
    scale[valid] = (source_shape[valid] - 1) / (output_shape[valid] - 1)
    transform = np.eye(4)
    transform[:3, :3] = np.diag(scale)
    skeleton_affine = np.asarray(affine, float) @ transform
    return resampled, skeleton_affine, {
        "resampled": True, "source_spacing_mm": source_spacing.tolist(),
        "skeleton_spacing_mm": np.linalg.norm(skeleton_affine[:3, :3], axis=0).tolist(),
        "source_shape_ijk": source_shape.tolist(), "skeleton_shape_ijk": output_shape.tolist(),
    }


def extract_centerline(mask: np.ndarray, affine: np.ndarray, config: VesselPipelineConfig) -> dict[str, Any]:
    """Skeletonize, graph-clean, and select a physically plausible principal centreline."""
    skeleton_mask, skeleton_affine, resampling = _resample_mask_for_skeleton(mask, affine, config.skeleton_isotropic_spacing_mm)
    raw_skeleton = skeletonize_3d(skeleton_mask) > 0
    skeleton_flags: list[str] = []
    coordinate_shift_ijk = np.zeros(3, dtype=float)
    if not raw_skeleton.any():
        # Lee thinning in several skimage releases can erase objects whose
        # support is even across every axis. A one-sided voxel regularisation
        # only resolves that parity tie; all output points still use the
        # original image affine and are marked for QC transparency.
        source_mask = skeleton_mask
        extents = np.ptp(np.argwhere(source_mask), axis=0) + 1
        regularized = source_mask.copy()
        for axis in np.flatnonzero(extents % 2 == 0):
            shifted = np.zeros_like(regularized)
            destination = [slice(None)] * 3
            source = [slice(None)] * 3
            destination[axis] = slice(1, None)
            source[axis] = slice(None, -1)
            shifted[tuple(destination)] = regularized[tuple(source)]
            regularized |= shifted
        raw_skeleton = skeletonize_3d(regularized) > 0
        skeleton_flags.append("SKELETON_PARITY_REGULARIZATION")
        # The one-sided expansion resolves an otherwise ambiguous medial-voxel
        # tie. Re-express output coordinates at the original mask's midpoint.
        coordinate_shift_ijk[extents % 2 == 0] = -0.5
    graph = skeleton_graph(raw_skeleton, skeleton_affine)
    component_graph, component_count = _largest_graph_component(graph)
    flags: list[str] = skeleton_flags
    if component_count > 1:
        flags.append("DISCONNECTED_SKELETON_COMPONENTS")
    cleaned_graph, spur_nodes_removed = _prune_spurs(component_graph, config.skeleton_spur_length_mm)
    path_voxels, path_flags, trustworthy = _principal_path(cleaned_graph)
    flags.extend(path_flags)
    raw_voxels = np.argwhere(raw_skeleton).astype(float) + coordinate_shift_ijk
    cleaned_voxels = (np.asarray(list(cleaned_graph.nodes()), dtype=float).reshape((-1, 3)) + coordinate_shift_ijk) if cleaned_graph.nodes else np.empty((0, 3))
    result: dict[str, Any] = {
        "raw_skeleton_grid_voxels_ijk": raw_voxels, "cleaned_skeleton_grid_voxels_ijk": cleaned_voxels,
        "raw_skeleton_points_mm": voxel_to_physical(raw_voxels, skeleton_affine) if len(raw_voxels) else np.empty((0, 3)),
        "cleaned_skeleton_points_mm": voxel_to_physical(cleaned_voxels, skeleton_affine) if len(cleaned_voxels) else np.empty((0, 3)),
        "graph_node_count": graph.number_of_nodes(), "graph_edge_count": graph.number_of_edges(),
        "component_count": component_count, "spur_nodes_removed": spur_nodes_removed,
        "endpoint_count": sum(1 for _, degree in cleaned_graph.degree() if degree == 1),
        "branchpoint_count": sum(1 for _, degree in cleaned_graph.degree() if degree >= 3),
        "qc_flags": flags, "trustworthy": trustworthy, "coordinate_shift_skeleton_grid_ijk": coordinate_shift_ijk.tolist(),
        "skeleton_resampling": resampling,
    }
    if path_voxels is None:
        result.update({"principal_path_skeleton_grid_ijk": np.empty((0, 3)), "principal_path_mm": np.empty((0, 3)), "centerline_mm": np.empty((0, 3)), "length_mm": None})
        return result
    path_ijk = np.asarray(path_voxels, dtype=float) + coordinate_shift_ijk
    path_mm = voxel_to_physical(path_ijk, skeleton_affine)
    centerline, length = _smooth_and_resample(path_mm, config.centerline_resample_mm, config.spline_smoothing_mm)
    result.update({"principal_path_skeleton_grid_ijk": path_ijk, "principal_path_mm": path_mm, "centerline_mm": centerline, "length_mm": length})
    return result


def compare_centerline_to_ground_truth(centerline_mm: np.ndarray, recovered_length_mm: float | None,
                                       ground_truth_path: str | Path) -> dict[str, Any]:
    """Compare recovered points against the known sampled phantom centreline in mm."""
    truth = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    reference = np.asarray(truth["centerline_xyz_mm"], dtype=float)
    if not len(centerline_mm):
        return {"trustworthy": False, "qc_flags": ["NO_RECOVERED_CENTERLINE"], "ground_truth_length_mm": truth["vessel_length_mm"]}
    distances, _ = cKDTree(reference).query(np.asarray(centerline_mm), k=1)
    length_error = None if recovered_length_mm is None else float(recovered_length_mm - truth["vessel_length_mm"])
    return {
        "trustworthy": recovered_length_mm is not None,
        "ground_truth_length_mm": float(truth["vessel_length_mm"]), "recovered_length_mm": recovered_length_mm,
        "recovered_length_error_mm": length_error,
        "mean_distance_mm": float(np.mean(distances)), "median_distance_mm": float(np.median(distances)),
        "p95_distance_mm": float(np.percentile(distances, 95)), "max_distance_mm": float(np.max(distances)),
        "sample_count": int(len(distances)),
    }


def _write_mesh(mesh: dict[str, Any], path: Path) -> None:
    vertices, faces = mesh["vertices_mm"], mesh["faces"]
    if path.suffix.lower() == ".ply":
        with path.open("w", encoding="utf-8") as handle:
            handle.write("ply\nformat ascii 1.0\n")
            handle.write(f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n")
            handle.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
            for vertex in vertices:
                handle.write(f"{vertex[0]:.8f} {vertex[1]:.8f} {vertex[2]:.8f}\n")
            for face in faces:
                handle.write(f"3 {face[0]} {face[1]} {face[2]}\n")
    elif path.suffix.lower() == ".stl":
        with path.open("w", encoding="utf-8") as handle:
            handle.write("solid vesselproof\n")
            for face in faces:
                triangle = vertices[face]
                normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
                norm = np.linalg.norm(normal)
                normal = normal / norm if norm else np.zeros(3)
                handle.write(f" facet normal {normal[0]:.8e} {normal[1]:.8e} {normal[2]:.8e}\n  outer loop\n")
                for vertex in triangle:
                    handle.write(f"   vertex {vertex[0]:.8e} {vertex[1]:.8e} {vertex[2]:.8e}\n")
                handle.write("  endloop\n endfacet\n")
            handle.write("endsolid vesselproof\n")
    else:
        raise ValueError("Mesh output must use .ply or .stl")


def render_vessel_figure(mask: np.ndarray, affine: np.ndarray, mesh: dict[str, Any], centerline: dict[str, Any], path: str | Path,
                         face_limit: int = 12000) -> Path:
    """Render a four-panel static physical-space vessel QC figure."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    vertices, faces = mesh["vertices_mm"], mesh["faces"]
    stride = max(1, int(np.ceil(len(faces) / face_limit)))
    shown_faces = faces[::stride]
    vessel_points = voxel_to_physical(np.argwhere(mask), affine)
    point_stride = max(1, int(np.ceil(len(vessel_points) / 8000)))
    figure = plt.figure(figsize=(14, 11), constrained_layout=True)
    titles = ["Binary vessel mask", "Marching-cubes surface", "Skeleton and principal path", "Smoothed centreline"]
    axes = [figure.add_subplot(2, 2, index + 1, projection="3d") for index in range(4)]
    axes[0].scatter(vessel_points[::point_stride, 0], vessel_points[::point_stride, 1], vessel_points[::point_stride, 2], s=1, c="#38598b", alpha=0.55)
    for index in (1, 3):
        collection = Poly3DCollection(vertices[shown_faces], facecolor="#7f8fa6", edgecolor="none", alpha=0.45)
        axes[index].add_collection3d(collection)
    raw = centerline["raw_skeleton_points_mm"]
    cleaned = centerline["cleaned_skeleton_points_mm"]
    if len(raw):
        axes[2].scatter(raw[:, 0], raw[:, 1], raw[:, 2], s=3, c="#9e9e9e", alpha=0.65, label="raw skeleton")
    if len(cleaned):
        axes[2].scatter(cleaned[:, 0], cleaned[:, 1], cleaned[:, 2], s=4, c="#3066be", alpha=0.65, label="cleaned skeleton")
    principal = centerline["principal_path_mm"]
    smooth = centerline["centerline_mm"]
    if len(principal):
        axes[2].plot(principal[:, 0], principal[:, 1], principal[:, 2], c="#d1495b", lw=2.0, label="principal path")
    if len(smooth):
        axes[3].plot(smooth[:, 0], smooth[:, 1], smooth[:, 2], c="#d1495b", lw=2.8, label="resampled centreline")
    bounds = np.vstack([vertices.min(axis=0), vertices.max(axis=0)])
    centre, span = bounds.mean(axis=0), max(np.ptp(bounds, axis=0).max(), 1.0)
    for axis, title in zip(axes, titles):
        axis.set_title(title, fontsize=12, fontweight="bold")
        axis.set_xlim(centre[0] - span / 2, centre[0] + span / 2)
        axis.set_ylim(centre[1] - span / 2, centre[1] + span / 2)
        axis.set_zlim(centre[2] - span / 2, centre[2] + span / 2)
        if hasattr(axis, "set_box_aspect"):
            axis.set_box_aspect((1, 1, 1))
        axis.set_xlabel("x (mm)"); axis.set_ylabel("y (mm)"); axis.set_zlabel("z (mm)")
        axis.view_init(elev=20, azim=-55)
    if len(raw) or len(principal):
        axes[2].legend(loc="upper right", fontsize=8)
    if len(smooth):
        axes[3].legend(loc="upper right", fontsize=8)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def run_vessel_pipeline(image_path: str | Path, mask_path: str | Path, output_dir: str | Path,
                        config: VesselPipelineConfig | None = None, ground_truth_path: str | Path | None = None) -> dict[str, Any]:
    """Run geometry-checked cleanup, mesh, centreline, export, and optional phantom validation."""
    settings = config or VesselPipelineConfig()
    settings.validate()
    geometry_report = inspect_nifti(image_path, mask_path, strict=True)
    image_nifti, mask_nifti = nib.load(str(image_path)), nib.load(str(mask_path))
    image = np.asanyarray(image_nifti.dataobj)
    mask = np.asanyarray(mask_nifti.dataobj) > 0
    affine = np.asarray(image_nifti.affine, float)
    cleaned, cleanup_report = clean_vessel_mask(mask, affine, settings)
    if not cleaned.any():
        raise ValueError("Cleanup removed all vessel voxels")
    cropped = crop_to_vessel(cleaned, image, affine, settings.bounding_box_padding_mm)
    mesh = generate_surface_mesh(cropped["mask"], cropped["affine"])
    centerline = extract_centerline(cropped["mask"], cropped["affine"], settings)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    if settings.save_cropped_volumes:
        clean_image = nib.Nifti1Image(cropped["image"].astype(np.float32), cropped["affine"])
        clean_mask = nib.Nifti1Image(cropped["mask"].astype(np.uint8), cropped["affine"])
        nib.save(clean_image, output / "cropped_image.nii.gz")
        nib.save(clean_mask, output / "cropped_mask.nii.gz")
        outputs.update({"cropped_image": str(output / "cropped_image.nii.gz"), "cropped_mask": str(output / "cropped_mask.nii.gz")})
    if settings.export_mesh:
        mesh_path = output / f"vessel_surface.{settings.mesh_format.lower()}"
        _write_mesh(mesh, mesh_path)
        outputs["mesh"] = str(mesh_path)
    figure_path = None
    if settings.render_figure:
        figure_path = render_vessel_figure(cropped["mask"], cropped["affine"], mesh, centerline, output / "vessel_geometry_qc.png", settings.figure_face_limit)
    volume_mm3 = float(cleaned.sum() * _voxel_volume_mm3(affine))
    result: dict[str, Any] = {
        "schema_version": 1, "coordinate_convention": "NIfTI voxel arrays are (i,j,k); all geometry below is physical RAS+ millimetres.",
        "config": asdict(settings), "input_geometry_qc": geometry_report, "cleanup": cleanup_report,
        "crop": {"lower_ijk": cropped["lower_ijk"].tolist(), "upper_ijk_exclusive": cropped["upper_ijk_exclusive"].tolist(), "shape_ijk": list(cropped["mask"].shape), "affine": cropped["affine"].tolist()},
        "metrics": {"physical_mask_volume_mm3": volume_mm3, "mesh_surface_area_mm2": mesh["surface_area_mm2"], "physical_bounding_box": _mask_bounding_box(cleaned, affine), "approximate_vessel_length_mm": centerline["length_mm"]},
        "centerline_qc": {key: value for key, value in centerline.items() if key not in {"raw_skeleton_grid_voxels_ijk", "cleaned_skeleton_grid_voxels_ijk", "raw_skeleton_points_mm", "cleaned_skeleton_points_mm", "principal_path_skeleton_grid_ijk", "principal_path_mm", "centerline_mm"}},
        "outputs": outputs,
    }
    result["centerline"] = {"points_mm": centerline["centerline_mm"].tolist(), "principal_path_mm": centerline["principal_path_mm"].tolist()}
    if figure_path is not None:
        result["outputs"]["figure"] = str(figure_path)
    if ground_truth_path is not None:
        result["phantom_validation"] = compare_centerline_to_ground_truth(centerline["centerline_mm"], centerline["length_mm"], ground_truth_path)
    report_path = output / "vessel_metrics.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["outputs"]["metrics"] = str(report_path)
    # The cropped arrays are transient working data for a caller that wants to
    # continue immediately with cross-sectional analysis. They are appended
    # only after serialising the JSON report, and are never written to disk
    # when ``save_cropped_volumes`` is false.
    result["working_data"] = {"image_ijk": cropped["image"], "mask_ijk": cropped["mask"], "affine": cropped["affine"]}
    return result
