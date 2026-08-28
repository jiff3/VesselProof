"""Physical-space vessel-centred MPR, cross-section, and obliquity validation.

All public point arrays use physical RAS+ ``(x, y, z)`` millimetres. NIfTI
arrays are sampled only after inverse-affine conversion to ``(i, j, k)``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, distance
from skimage.measure import find_contours

from .geometry import physical_to_voxel, voxel_to_physical
from .phantoms import PhantomConfig, generate_phantom
from .vessels import VesselPipelineConfig, extract_centerline


@dataclass
class ReformatConfig:
    """Sampling controls; every length is a physical millimetre value."""

    in_plane_spacing_mm: float = 0.5
    field_of_view_mm: float = 20.0
    output_dimensions_vu: tuple[int, int] | None = None
    image_interpolation_order: int = 1
    mask_interpolation_order: int = 0
    curved_reformation_width_mm: float = 20.0

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any]) -> "ReformatConfig":
        values = dict(mapping)
        if values.get("output_dimensions_vu") is not None:
            values["output_dimensions_vu"] = tuple(values["output_dimensions_vu"])
        return cls(**values)

    def validate(self) -> None:
        if self.in_plane_spacing_mm <= 0 or self.field_of_view_mm <= 0 or self.curved_reformation_width_mm <= 0:
            raise ValueError("reformat spacings and fields of view must be positive")
        if self.output_dimensions_vu is not None and (len(self.output_dimensions_vu) != 2 or any(value < 2 for value in self.output_dimensions_vu)):
            raise ValueError("output_dimensions_vu must contain two values >= 2")
        if self.image_interpolation_order not in range(6) or self.mask_interpolation_order not in range(6):
            raise ValueError("interpolation orders must be in [0, 5]")


@dataclass
class ObliquityExperimentConfig:
    angles_deg: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 60.0)
    diameters_mm: tuple[float, ...] = (5.0, 9.0)
    spacings_zyx_mm: tuple[tuple[float, float, float], ...] = ((0.75, 0.75, 0.75), (1.2, 0.8, 1.0))
    dimensions_zyx: tuple[int, int, int] = (72, 72, 72)
    vessel_length_mm: float = 36.0
    in_plane_spacing_mm: float = 0.25

    def validate(self) -> None:
        if min(self.angles_deg) < 0 or max(self.angles_deg) < 60:
            raise ValueError("orientation sweep must include 0 degrees through at least 60 degrees")
        if len(self.diameters_mm) < 2 or len(self.spacings_zyx_mm) < 2:
            raise ValueError("experiment requires multiple diameters and voxel spacings")


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize a zero-length vector")
    return np.asarray(vector, dtype=float) / norm


def centerline_geometry(centerline_xyz_mm: np.ndarray) -> dict[str, np.ndarray]:
    """Return arc length, unit tangents, curvature, and parallel-transport frames.

    ``normal_u`` is propagated by the minimal rotation between successive
    tangents. This rotation-minimizing frame avoids independent arbitrary-axis
    choices and consequent 180-degree normal flips.
    """
    points = np.asarray(centerline_xyz_mm, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("centerline must contain at least two [x, y, z] points")
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(segment_lengths <= 1e-8):
        raise ValueError("centerline contains duplicate or coincident consecutive points")
    arc = np.r_[0.0, np.cumsum(segment_lengths)]
    tangent = np.gradient(points, arc, axis=0)
    tangent = np.asarray([_unit(vector) for vector in tangent])
    normal_u = np.empty_like(tangent)
    # Project the least-aligned cardinal axis onto the first normal plane.
    seed = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    normal_u[0] = _unit(seed - tangent[0] * np.dot(seed, tangent[0]))
    for index in range(1, len(points)):
        previous_tangent, current_tangent = tangent[index - 1], tangent[index]
        axis = np.cross(previous_tangent, current_tangent)
        sin_angle = np.linalg.norm(axis)
        cos_angle = float(np.clip(np.dot(previous_tangent, current_tangent), -1.0, 1.0))
        if sin_angle <= 1e-10:
            transported = normal_u[index - 1]
        else:
            axis /= sin_angle
            # Rodrigues' rotation, the unique minimum-angle transport.
            transported = (
                normal_u[index - 1] * cos_angle
                + np.cross(axis, normal_u[index - 1]) * sin_angle
                + axis * np.dot(axis, normal_u[index - 1]) * (1.0 - cos_angle)
            )
        transported = transported - current_tangent * np.dot(transported, current_tangent)
        if np.linalg.norm(transported) <= 1e-8:  # Only possible near a true 180-degree tangent reversal.
            seed = np.eye(3)[np.argmin(np.abs(current_tangent))]
            transported = seed - current_tangent * np.dot(seed, current_tangent)
        normal_u[index] = _unit(transported)
    normal_v = np.cross(tangent, normal_u)
    normal_v = np.asarray([_unit(vector) for vector in normal_v])
    curvature = np.linalg.norm(np.gradient(tangent, arc, axis=0), axis=1)
    return {"arc_length_mm": arc, "tangent_xyz": tangent, "normal_u_xyz": normal_u, "normal_v_xyz": normal_v, "curvature_mm_inv": curvature}


def _plane_axes_from_normal(normal_xyz: np.ndarray, in_plane_u_xyz: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal = _unit(normal_xyz)
    if in_plane_u_xyz is None:
        seed = np.eye(3)[np.argmin(np.abs(normal))]
        u = _unit(seed - normal * np.dot(seed, normal))
    else:
        u = _unit(np.asarray(in_plane_u_xyz, dtype=float) - normal * np.dot(in_plane_u_xyz, normal))
    v = _unit(np.cross(normal, u))
    return u, v, normal


def _plane_coordinates(center_xyz: np.ndarray, u_xyz: np.ndarray, v_xyz: np.ndarray, config: ReformatConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    config.validate()
    if config.output_dimensions_vu is None:
        count = int(np.ceil(config.field_of_view_mm / config.in_plane_spacing_mm))
        count = count + 1 if count % 2 == 0 else count
        rows = cols = count
    else:
        rows, cols = config.output_dimensions_vu
    u = (np.arange(cols) - (cols - 1) / 2.0) * config.in_plane_spacing_mm
    v = (np.arange(rows) - (rows - 1) / 2.0) * config.in_plane_spacing_mm
    uu, vv = np.meshgrid(u, v, indexing="xy")
    points = np.asarray(center_xyz, float)[None, None, :] + uu[..., None] * u_xyz + vv[..., None] * v_xyz
    return points, u, v


def sample_physical(image_ijk: np.ndarray, affine: np.ndarray, points_xyz_mm: np.ndarray, *, order: int = 1, cval: float = np.nan) -> np.ndarray:
    """Interpolate an ``(i,j,k)`` volume at physical RAS+ coordinates."""
    points = np.asarray(points_xyz_mm, float)
    voxel = physical_to_voxel(points.reshape(-1, 3), affine)
    values = ndimage.map_coordinates(np.asarray(image_ijk), voxel.T, order=order, mode="constant", cval=cval, prefilter=order > 1)
    return values.reshape(points.shape[:-1])


def sample_plane(image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray, center_xyz_mm: np.ndarray,
                 normal_xyz: np.ndarray, config: ReformatConfig, in_plane_u_xyz: np.ndarray | None = None) -> dict[str, Any]:
    """Resample continuous CT and binary mask onto an arbitrary physical plane."""
    u, v, normal = _plane_axes_from_normal(normal_xyz, in_plane_u_xyz)
    points, u_axis, v_axis = _plane_coordinates(center_xyz_mm, u, v, config)
    return {
        "image": sample_physical(image_ijk, affine, points, order=config.image_interpolation_order),
        "mask": sample_physical(mask_ijk.astype(float), affine, points, order=config.mask_interpolation_order, cval=0.0) >= 0.5,
        "points_xyz_mm": points, "u_axis_mm": u_axis, "v_axis_mm": v_axis,
        "center_xyz_mm": np.asarray(center_xyz_mm, float), "normal_xyz": normal, "u_xyz": u, "v_xyz": v,
    }


def sample_axial_section(image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray, center_xyz_mm: np.ndarray,
                         config: ReformatConfig) -> dict[str, Any]:
    """Conventional RAS axial MPR: world-z normal with world-x/world-y axes."""
    return sample_plane(image_ijk, mask_ijk, affine, center_xyz_mm, np.array([0.0, 0.0, 1.0]), config, np.array([1.0, 0.0, 0.0]))


def sample_centerline_section(image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray, center_xyz_mm: np.ndarray,
                              tangent_xyz: np.ndarray, normal_u_xyz: np.ndarray, config: ReformatConfig) -> dict[str, Any]:
    """Cross section perpendicular to a local centreline tangent."""
    return sample_plane(image_ijk, mask_ijk, affine, center_xyz_mm, tangent_xyz, config, normal_u_xyz)


def _contour_points(mask: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray) -> np.ndarray:
    contours = find_contours(mask.astype(float), 0.5)
    if not contours:
        return np.empty((0, 2))
    contour = max(contours, key=len)  # row/v then column/u coordinates
    row, column = contour[:, 0], contour[:, 1]
    u = np.interp(column, np.arange(len(u_axis)), u_axis)
    v = np.interp(row, np.arange(len(v_axis)), v_axis)
    return np.column_stack([u, v])


def measure_mask_cross_section(section: dict[str, Any], tangent_xyz: np.ndarray, curvature_mm_inv: float,
                               centerline_distance_mm: float) -> dict[str, Any]:
    """Measure a centreline-orthogonal binary cross section in physical mm."""
    mask = np.asarray(section["mask"], bool)
    u_axis, v_axis = section["u_axis_mm"], section["v_axis_mm"]
    du, dv = abs(float(np.median(np.diff(u_axis)))), abs(float(np.median(np.diff(v_axis))))
    area = float(mask.sum() * du * dv)
    contour = _contour_points(mask, u_axis, v_axis)
    empty = {
        "cross_sectional_area_mm2": area, "area_equivalent_diameter_mm": np.nan, "maximum_diameter_mm": np.nan,
        "minimum_diameter_mm": np.nan, "major_axis_mm": np.nan, "minor_axis_mm": np.nan,
        "axis_ratio": np.nan, "eccentricity": np.nan,
    }
    if not mask.any() or len(contour) < 3:
        return {**empty, "centerline_distance_mm": float(centerline_distance_mm), "local_tangent_xyz": np.asarray(tangent_xyz).tolist(), "local_curvature_mm_inv": float(curvature_mm_inv), "contour_uv_mm": contour.tolist()}
    try:
        hull = contour[ConvexHull(contour).vertices]
        maximum = float(distance.pdist(hull).max()) if len(hull) > 1 else 0.0
        widths = []
        for left, right in zip(hull, np.vstack([hull[1:], hull[:1]])):
            edge = right - left
            if np.linalg.norm(edge) > 1e-12:
                normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
                projected = hull @ normal
                widths.append(float(projected.max() - projected.min()))
        minimum = min(widths) if widths else np.nan
    except (ValueError, QhullError):
        maximum = minimum = np.nan
    rows, cols = np.nonzero(mask)
    points = np.column_stack([u_axis[cols], v_axis[rows]])
    covariance = np.cov(points, rowvar=False) if len(points) > 2 else np.zeros((2, 2))
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
    major, minor = 4.0 * np.sqrt(np.maximum(eigenvalues, 0.0))
    ratio = float(minor / major) if major > 0 else np.nan
    eccentricity = float(np.sqrt(max(0.0, 1.0 - ratio**2))) if np.isfinite(ratio) else np.nan
    return {
        "centerline_distance_mm": float(centerline_distance_mm), "cross_sectional_area_mm2": area,
        "area_equivalent_diameter_mm": float(2.0 * np.sqrt(area / np.pi)), "maximum_diameter_mm": maximum,
        "minimum_diameter_mm": minimum, "major_axis_mm": float(major), "minor_axis_mm": float(minor),
        "axis_ratio": ratio, "eccentricity": eccentricity, "local_tangent_xyz": np.asarray(tangent_xyz, float).tolist(),
        "local_curvature_mm_inv": float(curvature_mm_inv), "contour_uv_mm": contour.tolist(),
    }


def measure_centerline_profiles(image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray, centerline_xyz_mm: np.ndarray,
                                config: ReformatConfig) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Sample and measure every propagated-frame cross section along a centreline."""
    geometry = centerline_geometry(centerline_xyz_mm)
    measurements: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    for index, point in enumerate(centerline_xyz_mm):
        section = sample_centerline_section(image_ijk, mask_ijk, affine, point, geometry["tangent_xyz"][index], geometry["normal_u_xyz"][index], config)
        measurement = measure_mask_cross_section(section, geometry["tangent_xyz"][index], geometry["curvature_mm_inv"][index], geometry["arc_length_mm"][index])
        measurements.append(measurement)
        sections.append(section)
    return measurements, geometry, sections


def sample_curved_planar_reformation(image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray, centerline_xyz_mm: np.ndarray,
                                     geometry: dict[str, np.ndarray], config: ReformatConfig) -> dict[str, Any]:
    """Straightened vessel reformation: arc-length rows by propagated-normal columns."""
    width_count = int(np.ceil(config.curved_reformation_width_mm / config.in_plane_spacing_mm))
    width_count = width_count + 1 if width_count % 2 == 0 else width_count
    lateral = (np.arange(width_count) - (width_count - 1) / 2.0) * config.in_plane_spacing_mm
    points = np.asarray(centerline_xyz_mm)[:, None, :] + lateral[None, :, None] * geometry["normal_u_xyz"][:, None, :]
    return {
        "image": sample_physical(image_ijk, affine, points, order=config.image_interpolation_order),
        "mask": sample_physical(mask_ijk.astype(float), affine, points, order=config.mask_interpolation_order, cval=0.0) >= 0.5,
        "lateral_axis_mm": lateral, "arc_length_mm": geometry["arc_length_mm"], "points_xyz_mm": points,
    }


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    simple_rows = [{key: value for key, value in row.items() if not isinstance(value, (list, dict))} for row in rows]
    if not simple_rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(simple_rows[0]))
        writer.writeheader()
        writer.writerows(simple_rows)


def _plot_profiles(measurements: list[dict[str, Any]], path: Path) -> None:
    distance_axis = [row["centerline_distance_mm"] for row in measurements]
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for axis, key, title, units in zip(
        axes.ravel(), ("area_equivalent_diameter_mm", "cross_sectional_area_mm2", "local_curvature_mm_inv", "eccentricity"),
        ("Diameter", "Area", "Curvature", "Eccentricity"), ("mm", "mm²", "mm⁻¹", ""),
    ):
        axis.plot(distance_axis, [row[key] for row in measurements], color="#3766a0", linewidth=1.7)
        axis.set_title(title); axis.set_xlabel("Centreline distance (mm)"); axis.set_ylabel(units)
        axis.grid(alpha=0.25)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def _plot_cpr(cpr: dict[str, Any], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    extent = [cpr["lateral_axis_mm"][0], cpr["lateral_axis_mm"][-1], cpr["arc_length_mm"][-1], cpr["arc_length_mm"][0]]
    axis.imshow(cpr["image"], cmap="gray", aspect="auto", extent=extent)
    axis.contour(cpr["mask"], levels=[0.5], colors="#c44e52", extent=extent)
    axis.set_title("Straightened vessel reformation")
    axis.set_xlabel("Propagated transverse coordinate (mm)")
    axis.set_ylabel("Centreline arc length (mm)")
    figure.savefig(path, dpi=220)
    plt.close(figure)


def run_centerline_reformat(image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray, centerline_xyz_mm: np.ndarray,
                            output_dir: str | Path, config: ReformatConfig | None = None) -> dict[str, Any]:
    """Create cross-section profile, CPR, figures, and machine-readable output."""
    settings = config or ReformatConfig()
    settings.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    measurements, geometry, sections = measure_centerline_profiles(image_ijk, mask_ijk, affine, centerline_xyz_mm, settings)
    cpr = sample_curved_planar_reformation(image_ijk, mask_ijk, affine, centerline_xyz_mm, geometry, settings)
    np.savez_compressed(output / "curved_planar_reformation.npz", image=cpr["image"], mask=cpr["mask"], lateral_axis_mm=cpr["lateral_axis_mm"], arc_length_mm=cpr["arc_length_mm"])
    _write_csv(measurements, output / "cross_section_measurements.csv")
    _plot_profiles(measurements, output / "longitudinal_profiles.png")
    _plot_cpr(cpr, output / "curved_planar_reformation.png")
    report = {"schema_version": 1, "coordinate_convention": "All centreline and plane coordinates are physical RAS+ [x,y,z] mm.", "config": asdict(settings), "measurements": measurements, "outputs": {"measurements_csv": str(output / "cross_section_measurements.csv"), "profiles_figure": str(output / "longitudinal_profiles.png"), "cpr": str(output / "curved_planar_reformation.npz"), "cpr_figure": str(output / "curved_planar_reformation.png")}}
    (output / "reformat_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["outputs"]["metrics"] = str(output / "reformat_metrics.json")
    return {"report": report, "geometry": geometry, "sections": sections, "cpr": cpr}


def _experiment_figure(rows: list[dict[str, Any]], path: Path) -> None:
    angles = sorted({row["angle_deg"] for row in rows})
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    methods = (("axial", "#c44e52"), ("orthogonal", "#4c72b0"))
    for axis, metric, title, ylabel in zip(
        axes.ravel(), ("diameter_error_percent", "diameter_mm", "area_mm2", "area_error_percent"),
        ("Diameter error versus orientation", "Axial versus orthogonal diameter", "Axial versus orthogonal area", "Area error versus orientation"),
        ("Error (%)", "Diameter (mm)", "Area (mm²)", "Error (%)"),
    ):
        for method, color in methods:
            means = []
            for angle in angles:
                values = [row[f"{method}_{metric}"] for row in rows if row["angle_deg"] == angle]
                means.append(float(np.mean(values)))
                axis.scatter([angle] * len(values), values, color=color, alpha=0.2, s=16)
            axis.plot(angles, means, marker="o", color=color, linewidth=2, label=method)
        if "error" in metric:
            axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(title); axis.set_xlabel("Tilt angle from axial normal (degrees)"); axis.set_ylabel(ylabel); axis.grid(alpha=0.25); axis.legend()
    figure.savefig(path, dpi=220)
    plt.close(figure)


def _representative_figure(image: np.ndarray, mask: np.ndarray, affine: np.ndarray, true_centerline: np.ndarray,
                           extracted_centerline: np.ndarray, frames: dict[str, np.ndarray], axial: dict[str, Any], orthogonal: dict[str, Any], path: Path) -> None:
    index = len(true_centerline) // 2
    figure = plt.figure(figsize=(13, 10), constrained_layout=True)
    axis = figure.add_subplot(2, 2, 1)
    axis.imshow(axial["image"], cmap="gray", origin="lower", extent=[axial["u_axis_mm"][0], axial["u_axis_mm"][-1], axial["v_axis_mm"][0], axial["v_axis_mm"][-1]])
    axis.contour(axial["mask"], levels=[0.5], colors="#c44e52", extent=[axial["u_axis_mm"][0], axial["u_axis_mm"][-1], axial["v_axis_mm"][0], axial["v_axis_mm"][-1]])
    axis.set_title("Conventional axial CT and mask contour"); axis.set_xlabel("x (mm)"); axis.set_ylabel("y (mm)")
    axis = figure.add_subplot(2, 2, 2)
    axis.imshow(orthogonal["image"], cmap="gray", origin="lower", extent=[orthogonal["u_axis_mm"][0], orthogonal["u_axis_mm"][-1], orthogonal["v_axis_mm"][0], orthogonal["v_axis_mm"][-1]])
    axis.contour(orthogonal["mask"], levels=[0.5], colors="#4c72b0", extent=[orthogonal["u_axis_mm"][0], orthogonal["u_axis_mm"][-1], orthogonal["v_axis_mm"][0], orthogonal["v_axis_mm"][-1]])
    axis.set_title("Centreline-orthogonal CT and contour"); axis.set_xlabel("u (mm)"); axis.set_ylabel("v (mm)")
    axis3d = figure.add_subplot(2, 2, 3, projection="3d")
    vessel = voxel_to_physical(np.argwhere(mask), affine)
    axis3d.scatter(vessel[::max(1, len(vessel)//5000), 0], vessel[::max(1, len(vessel)//5000), 1], vessel[::max(1, len(vessel)//5000), 2], s=1, c="#9aa9bc", alpha=0.28)
    axis3d.plot(true_centerline[:, 0], true_centerline[:, 1], true_centerline[:, 2], color="#3b6ea5", label="known centreline")
    axis3d.plot(extracted_centerline[:, 0], extracted_centerline[:, 1], extracted_centerline[:, 2], color="#c44e52", linestyle="--", label="extracted centreline")
    half = 6.0
    center = true_centerline[index]; u, v = frames["normal_u_xyz"][index], frames["normal_v_xyz"][index]
    corners = np.array([center + sx * half * u + sy * half * v for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    axis3d.add_collection3d(Poly3DCollection([corners], facecolor="#4c72b0", alpha=0.3))
    axis3d.set_title("Extracted centreline and measurement plane"); axis3d.set_xlabel("x (mm)"); axis3d.set_ylabel("y (mm)"); axis3d.set_zlabel("z (mm)"); axis3d.legend(fontsize=8)
    axis = figure.add_subplot(2, 2, 4)
    axial_contour = _contour_points(axial["mask"], axial["u_axis_mm"], axial["v_axis_mm"])
    orth_contour = _contour_points(orthogonal["mask"], orthogonal["u_axis_mm"], orthogonal["v_axis_mm"])
    if len(axial_contour): axis.plot(axial_contour[:, 0], axial_contour[:, 1], color="#c44e52", label="axial")
    if len(orth_contour): axis.plot(orth_contour[:, 0], orth_contour[:, 1], color="#4c72b0", label="orthogonal")
    axis.set_aspect("equal"); axis.set_title("Cross-sectional contours"); axis.set_xlabel("in-plane u (mm)"); axis.set_ylabel("in-plane v (mm)"); axis.legend(); axis.grid(alpha=0.25)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def run_obliquity_experiment(output_dir: str | Path, config: ObliquityExperimentConfig | None = None) -> dict[str, Any]:
    """Measure axial-versus-orthogonal bias on known tilted-cylinder phantoms."""
    settings = config or ObliquityExperimentConfig()
    settings.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    representative: tuple[Any, ...] | None = None
    for spacing in settings.spacings_zyx_mm:
        for diameter in settings.diameters_mm:
            for angle in settings.angles_deg:
                phantom = PhantomConfig(name="tilted", phantom_type="tilted_cylinder", dimensions_zyx=settings.dimensions_zyx, spacing_zyx_mm=spacing, diameter_mm=diameter, length_mm=settings.vessel_length_mm, angle_deg=angle, noise_std_hu=0, partial_volume_blur_mm=0, centerline_samples=101)
                image_zyx, mask_zyx, truth = generate_phantom(phantom)
                image, mask = image_zyx.transpose(2, 1, 0), mask_zyx.transpose(2, 1, 0)
                affine = np.asarray(truth["affine_xyz_mm"], float)
                centerline = np.asarray(truth["centerline_xyz_mm"], float)
                frames = centerline_geometry(centerline)
                midpoint = len(centerline) // 2
                sampling = ReformatConfig(in_plane_spacing_mm=settings.in_plane_spacing_mm, field_of_view_mm=max(24.0, diameter * 3.0))
                axial = sample_axial_section(image, mask, affine, centerline[midpoint], sampling)
                orthogonal = sample_centerline_section(image, mask, affine, centerline[midpoint], frames["tangent_xyz"][midpoint], frames["normal_u_xyz"][midpoint], sampling)
                axial_measurement = measure_mask_cross_section(axial, np.array([0.0, 0.0, 1.0]), 0.0, 0.0)
                orthogonal_measurement = measure_mask_cross_section(orthogonal, frames["tangent_xyz"][midpoint], 0.0, 0.0)
                true_area = float(np.pi * (diameter / 2.0) ** 2)
                row = {
                    "angle_deg": float(angle), "diameter_true_mm": float(diameter), "area_true_mm2": true_area, "spacing_zyx_mm": list(spacing),
                    "axial_diameter_mm": axial_measurement["area_equivalent_diameter_mm"], "orthogonal_diameter_mm": orthogonal_measurement["area_equivalent_diameter_mm"],
                    "axial_area_mm2": axial_measurement["cross_sectional_area_mm2"], "orthogonal_area_mm2": orthogonal_measurement["cross_sectional_area_mm2"],
                }
                for method in ("axial", "orthogonal"):
                    row[f"{method}_diameter_error_percent"] = 100.0 * (row[f"{method}_diameter_mm"] - diameter) / diameter
                    row[f"{method}_area_error_percent"] = 100.0 * (row[f"{method}_area_mm2"] - true_area) / true_area
                rows.append(row)
                if representative is None and angle == 45.0 and diameter == max(settings.diameters_mm):
                    extracted = extract_centerline(mask, affine, VesselPipelineConfig(centerline_resample_mm=1.0, render_figure=False))["centerline_mm"]
                    representative = (image, mask, affine, centerline, extracted, frames, axial, orthogonal)
    _write_csv(rows, output / "obliquity_measurements.csv")
    _experiment_figure(rows, output / "obliquity_measurement_bias.png")
    if representative is not None:
        _representative_figure(*representative, output / "obliquity_representative.png")
    summary = {
        "schema_version": 1, "experiment": asdict(settings), "measurements": rows,
        "outputs": {"measurements_csv": str(output / "obliquity_measurements.csv"), "bias_figure": str(output / "obliquity_measurement_bias.png"), "representative_figure": str(output / "obliquity_representative.png")},
    }
    (output / "obliquity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["outputs"]["summary"] = str(output / "obliquity_summary.json")
    return summary
