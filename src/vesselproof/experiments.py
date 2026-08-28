"""Deterministic, incremental experiments for vascular measurement sensitivity.

The experiment layer deliberately operates on already available image, mask, and
smoothed centreline data.  It does not segment an image or write intermediate
volumes.  Public spatial quantities are physical RAS+ ``(x, y, z)`` millimetres;
NIfTI arrays supplied to this module remain in ``(i, j, k)`` order.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from .phantoms import PhantomConfig, generate_phantom
from .resampling import (
    ReformatConfig,
    centerline_geometry,
    measure_mask_cross_section,
    sample_axial_section,
    sample_centerline_section,
    sample_plane,
)


CSV_FIELDS = (
    "experiment_id", "case_id", "case_indicator", "phantom_type", "seed", "replicate",
    "centerline_sample_index", "centerline_position_mm", "vessel_diameter_mm", "vessel_angle_deg",
    "configured_curvature_amplitude_mm", "configured_tortuosity_amplitude_mm", "local_curvature_mm_inv",
    "true_diameter_mm", "true_area_mm2", "baseline_diameter_mm", "baseline_area_mm2",
    "perturbation_type", "perturbation_magnitude", "perturbation_unit", "perturbation_direction",
    "interpolation_method", "effective_through_plane_mm", "measurement_plane",
    "measured_diameter_mm", "measured_area_mm2", "absolute_diameter_difference_mm",
    "percent_diameter_difference", "absolute_area_difference_mm2", "percent_area_difference",
    "image_mean_hu", "qc_status", "qc_detail", "run_key",
)


@dataclass
class PerturbationExperimentConfig:
    """Controls for a bounded, physical-space perturbation experiment."""

    centerline_fractions: tuple[float, ...] = (0.25, 0.5, 0.75)
    plane_angle_degrees: tuple[float, ...] = (2.0, 5.0, 10.0, 15.0)
    centerline_position_offsets_mm: tuple[float, ...] = (1.0, 2.0, 3.0)
    segmentation_offsets_mm: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)
    through_plane_mm: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0)
    image_interpolation_methods: tuple[str, ...] = ("linear", "bspline")
    in_plane_spacing_mm: float = 0.4
    field_of_view_mm: float = 26.0
    seed: int = 20260827
    replicate: int = 0

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "PerturbationExperimentConfig":
        values = dict(mapping)
        for key in (
            "centerline_fractions", "plane_angle_degrees", "centerline_position_offsets_mm",
            "segmentation_offsets_mm", "through_plane_mm", "image_interpolation_methods",
        ):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)

    def validate(self) -> None:
        if not self.centerline_fractions or any(value <= 0 or value >= 1 for value in self.centerline_fractions):
            raise ValueError("centerline_fractions must be strictly between 0 and 1")
        if any(value <= 0 for value in self.plane_angle_degrees + self.centerline_position_offsets_mm + self.through_plane_mm):
            raise ValueError("angle, position, and resolution perturbations must be positive")
        if not {"linear", "bspline"}.issuperset(self.image_interpolation_methods):
            raise ValueError("image interpolation methods must be 'linear' and/or 'bspline'")
        ReformatConfig(in_plane_spacing_mm=self.in_plane_spacing_mm, field_of_view_mm=self.field_of_view_mm).validate()


@dataclass
class SyntheticSensitivityConfig(PerturbationExperimentConfig):
    """Synthetic case expansion used to probe diameter/angle/shape sensitivity."""

    phantom_config: str = "configs/phantoms.yaml"
    tilted_angles_deg: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 60.0)
    diameter_sweep_mm: tuple[float, ...] = (5.0, 8.0, 12.0)
    curvature_amplitudes_mm: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0)
    tortuosity_amplitudes_mm: tuple[float, ...] = (0.0, 3.0, 6.0, 9.0)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "SyntheticSensitivityConfig":
        values = dict(mapping)
        for key in (
            "centerline_fractions", "plane_angle_degrees", "centerline_position_offsets_mm",
            "segmentation_offsets_mm", "through_plane_mm", "image_interpolation_methods",
            "tilted_angles_deg", "diameter_sweep_mm", "curvature_amplitudes_mm", "tortuosity_amplitudes_mm",
        ):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize a zero-length physical vector")
    return vector / norm


def _rotate(vector: np.ndarray, axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rodrigues rotation of a physical vector around a physical unit axis."""
    axis = _unit(axis)
    angle = np.deg2rad(angle_deg)
    return (
        vector * np.cos(angle)
        + np.cross(axis, vector) * np.sin(angle)
        + axis * np.dot(axis, vector) * (1.0 - np.cos(angle))
    )


def _arc_frame(centerline: np.ndarray, frames: Mapping[str, np.ndarray], target_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Interpolate a physical centreline frame at arc length ``target_mm``."""
    arc = np.asarray(frames["arc_length_mm"], float)
    if target_mm < arc[0] - 1e-8 or target_mm > arc[-1] + 1e-8:
        raise ValueError("requested centreline position lies outside the centreline")
    target = float(np.clip(target_mm, arc[0], arc[-1]))
    upper = int(np.searchsorted(arc, target, side="right"))
    upper = min(max(upper, 1), len(arc) - 1)
    lower = upper - 1
    fraction = 0.0 if arc[upper] == arc[lower] else (target - arc[lower]) / (arc[upper] - arc[lower])
    point = centerline[lower] * (1.0 - fraction) + centerline[upper] * fraction
    tangent = _unit(frames["tangent_xyz"][lower] * (1.0 - fraction) + frames["tangent_xyz"][upper] * fraction)
    transported_u = frames["normal_u_xyz"][lower] * (1.0 - fraction) + frames["normal_u_xyz"][upper] * fraction
    normal_u = _unit(transported_u - tangent * np.dot(transported_u, tangent))
    curvature = float(frames["curvature_mm_inv"][lower] * (1.0 - fraction) + frames["curvature_mm_inv"][upper] * fraction)
    nearest = lower if fraction < 0.5 else upper
    return point, tangent, normal_u, curvature, nearest


def _spacing_ijk_mm(affine: np.ndarray) -> np.ndarray:
    spacing = np.linalg.norm(np.asarray(affine, float)[:3, :3], axis=0)
    if np.any(spacing <= 0):
        raise ValueError("affine has a degenerate voxel axis")
    return spacing


def physically_offset_mask(mask_ijk: np.ndarray, affine: np.ndarray, offset_mm: float) -> np.ndarray:
    """Approximate an isotropic physical boundary offset using signed EDT.

    A positive offset expands the mask and a negative offset erodes it.  EDT is
    evaluated with the affine-column spacings so it is not an index-space
    structuring element.  The output remains a discrete binary mask and is
    subsequently sampled only with nearest-neighbour interpolation.
    """
    mask = np.asarray(mask_ijk, bool)
    if offset_mm == 0:
        return mask
    spacing = _spacing_ijk_mm(affine)
    signed_distance = ndimage.distance_transform_edt(mask, sampling=spacing) - ndimage.distance_transform_edt(~mask, sampling=spacing)
    return signed_distance >= -float(offset_mm)


def simulate_effective_through_plane(
    image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray, target_mm: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Apply a source-k PSF and threshold occupancy to emulate slice resolution.

    ``target_mm`` is an effective Gaussian FWHM along the NIfTI k axis.  It is
    valid only when no finer resolution than the acquired k spacing is claimed.
    Image values are filtered continuously; the binary mask is first converted
    to an occupancy field, filtered, thresholded, and then treated as a new
    discrete mask.  It is never B-spline-interpolated as a label image.
    """
    native_mm = float(_spacing_ijk_mm(affine)[2])
    if target_mm < native_mm - 1e-8:
        raise ValueError(f"target through-plane resolution {target_mm:g} mm is finer than source k spacing {native_mm:g} mm")
    sigma_mm = np.sqrt(max(0.0, target_mm**2 - native_mm**2)) / 2.354820045
    sigma_k = sigma_mm / native_mm
    if sigma_k <= 1e-10:
        return np.asarray(image_ijk), np.asarray(mask_ijk, bool), "native_or_equal_resolution"
    sigma = (0.0, 0.0, float(sigma_k))
    filtered_image = ndimage.gaussian_filter(np.asarray(image_ijk, float), sigma=sigma, mode="nearest")
    occupancy = ndimage.gaussian_filter(np.asarray(mask_ijk, float), sigma=sigma, mode="nearest")
    return filtered_image, occupancy >= 0.5, "source_k_gaussian_psf_then_occupancy_threshold"


def _image_order(method: str) -> int:
    if method == "linear":
        return 1
    if method == "bspline":
        return 3
    raise ValueError(f"unsupported interpolation method {method!r}")


def _measure(
    image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray, center: np.ndarray, tangent: np.ndarray,
    normal_u: np.ndarray, curvature: float, distance_mm: float, config: PerturbationExperimentConfig,
    *, image_method: str = "linear", plane: str = "orthogonal",
) -> dict[str, Any]:
    sampling = ReformatConfig(
        in_plane_spacing_mm=config.in_plane_spacing_mm,
        field_of_view_mm=config.field_of_view_mm,
        image_interpolation_order=_image_order(image_method),
        mask_interpolation_order=0,
    )
    if plane == "axial":
        section = sample_axial_section(image_ijk, mask_ijk, affine, center, sampling)
        measurement_tangent = np.array([0.0, 0.0, 1.0])
    else:
        section = sample_plane(image_ijk, mask_ijk, affine, center, tangent, sampling, normal_u)
        measurement_tangent = tangent
    measurement = measure_mask_cross_section(section, measurement_tangent, curvature, distance_mm)
    image_values = np.asarray(section["image"], float)
    measurement["image_mean_hu"] = float(np.nanmean(image_values)) if np.isfinite(image_values).any() else np.nan
    measurement["section_nonempty"] = bool(np.any(section["mask"]))
    return measurement


def _true_values(truth: Mapping[str, Any] | None, distance_mm: float) -> tuple[float, float]:
    if not truth:
        return np.nan, np.nan
    positions = np.asarray(truth.get("centerline_position_mm", []), float)
    diameters = np.asarray(truth.get("local_diameter_mm", []), float)
    areas = np.asarray(truth.get("cross_sectional_area_mm2", []), float)
    if len(positions) < 2 or len(diameters) != len(positions) or len(areas) != len(positions):
        return np.nan, np.nan
    return float(np.interp(distance_mm, positions, diameters)), float(np.interp(distance_mm, positions, areas))


def _finite_difference(value: float, baseline: float) -> tuple[float, float]:
    if not (np.isfinite(value) and np.isfinite(baseline)):
        return np.nan, np.nan
    absolute = abs(float(value) - float(baseline))
    return absolute, (100.0 * absolute / abs(float(baseline))) if abs(float(baseline)) > 1e-12 else np.nan


class _IncrementalWriter:
    """Append-only CSV writer with deterministic resume keys."""

    def __init__(self, output_dir: str | Path, manifest: Mapping[str, Any]):
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=str)
        self.experiment_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        self.path = self.output / "perturbation_measurements.csv"
        self.manifest_path = self.output / "experiment_manifest.json"
        self.completed: set[str] = set()
        self.case_counts: dict[str, int] = {}
        if self.manifest_path.exists():
            prior = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if prior.get("experiment_id") != self.experiment_id:
                raise ValueError("output directory holds a different experiment configuration; choose a new output directory")
        else:
            payload = dict(manifest)
            payload.update({"schema_version": 1, "experiment_id": self.experiment_id, "results_csv": str(self.path)})
            self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if self.path.exists():
            with self.path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if tuple(reader.fieldnames or ()) != CSV_FIELDS:
                    raise ValueError("existing results CSV has an incompatible schema")
                for row in reader:
                    if row.get("experiment_id") == self.experiment_id:
                        self.completed.add(row["run_key"])
                        case = row.get("case_id", "")
                        self.case_counts[case] = self.case_counts.get(case, 0) + 1

    def append(self, row: Mapping[str, Any]) -> bool:
        if row["run_key"] in self.completed:
            return False
        write_header = not self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="raise")
            if write_header:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})
        self.completed.add(str(row["run_key"]))
        case = str(row["case_id"])
        self.case_counts[case] = self.case_counts.get(case, 0) + 1
        return True


def _run_key(case_id: str, position: int, perturbation: str, magnitude: float | str, direction: str, method: str) -> str:
    raw = json.dumps((case_id, int(position), perturbation, magnitude, direction, method), separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _case_properties(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "case_indicator": str(metadata.get("case_indicator", "patient")),
        "phantom_type": str(metadata.get("phantom_type", "")),
        "seed": int(metadata.get("seed", 0)),
        "vessel_diameter_mm": float(metadata.get("vessel_diameter_mm", np.nan)),
        "vessel_angle_deg": float(metadata.get("vessel_angle_deg", np.nan)),
        "configured_curvature_amplitude_mm": float(metadata.get("configured_curvature_amplitude_mm", np.nan)),
        "configured_tortuosity_amplitude_mm": float(metadata.get("configured_tortuosity_amplitude_mm", np.nan)),
    }


def _row(
    writer: _IncrementalWriter, case_id: str, position_index: int, position_mm: float, local_curvature: float,
    baseline: Mapping[str, Any], measurement: Mapping[str, Any], metadata: Mapping[str, Any], settings: PerturbationExperimentConfig,
    perturbation_type: str, magnitude: float, unit: str, direction: str, interpolation: str, through_plane: float,
    plane: str, detail: str = "",
) -> dict[str, Any]:
    diameter = float(measurement["area_equivalent_diameter_mm"])
    area = float(measurement["cross_sectional_area_mm2"])
    baseline_diameter = float(baseline["area_equivalent_diameter_mm"])
    baseline_area = float(baseline["cross_sectional_area_mm2"])
    diameter_abs, diameter_pct = _finite_difference(diameter, baseline_diameter)
    area_abs, area_pct = _finite_difference(area, baseline_area)
    true_diameter, true_area = _true_values(metadata.get("truth"), position_mm)
    qc = "ok" if measurement.get("section_nonempty") and np.isfinite(diameter) else "empty_or_invalid_section"
    return {
        "experiment_id": writer.experiment_id, "case_id": case_id, **_case_properties(metadata), "replicate": int(settings.replicate),
        "centerline_sample_index": int(position_index), "centerline_position_mm": float(position_mm),
        "local_curvature_mm_inv": float(local_curvature), "true_diameter_mm": true_diameter, "true_area_mm2": true_area,
        "baseline_diameter_mm": baseline_diameter, "baseline_area_mm2": baseline_area,
        "perturbation_type": perturbation_type, "perturbation_magnitude": float(magnitude), "perturbation_unit": unit,
        "perturbation_direction": direction, "interpolation_method": interpolation,
        "effective_through_plane_mm": float(through_plane) if np.isfinite(through_plane) else "",
        "measurement_plane": plane, "measured_diameter_mm": diameter, "measured_area_mm2": area,
        "absolute_diameter_difference_mm": diameter_abs, "percent_diameter_difference": diameter_pct,
        "absolute_area_difference_mm2": area_abs, "percent_area_difference": area_pct,
        "image_mean_hu": float(measurement.get("image_mean_hu", np.nan)), "qc_status": qc,
        "qc_detail": detail, "run_key": _run_key(case_id, position_index, perturbation_type, magnitude, direction, interpolation + plane),
    }


def _unsupported_row(
    writer: _IncrementalWriter, case_id: str, position_index: int, position_mm: float, local_curvature: float,
    baseline: Mapping[str, Any], metadata: Mapping[str, Any], settings: PerturbationExperimentConfig,
    perturbation_type: str, magnitude: float, unit: str, direction: str, interpolation: str, through_plane: float, detail: str,
) -> dict[str, Any]:
    row = _row(writer, case_id, position_index, position_mm, local_curvature, baseline, baseline, metadata, settings,
               perturbation_type, magnitude, unit, direction, interpolation, through_plane, "orthogonal", detail)
    row["qc_status"] = "unsupported"
    row["measured_diameter_mm"] = ""
    row["measured_area_mm2"] = ""
    row["absolute_diameter_difference_mm"] = ""
    row["percent_diameter_difference"] = ""
    row["absolute_area_difference_mm2"] = ""
    row["percent_area_difference"] = ""
    return row


def _selected_positions(centerline: np.ndarray, frames: Mapping[str, np.ndarray], fractions: Iterable[float]) -> list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray, float]]:
    arc = np.asarray(frames["arc_length_mm"], float)
    selected = []
    for index, fraction in enumerate(fractions):
        target = float(arc[-1] * fraction)
        point, tangent, normal_u, curvature, _ = _arc_frame(centerline, frames, target)
        selected.append((index, target, point, tangent, normal_u, curvature))
    return selected


def _expected_rows_per_case(settings: PerturbationExperimentConfig) -> int:
    """Rows are fixed even if a resolution is unsupported (it gets a QC row)."""
    per_position = (
        1  # baseline
        + 4 * len(settings.plane_angle_degrees)  # two frame axes, both signs
        + 2 * len(settings.centerline_position_offsets_mm)
        + len(settings.image_interpolation_methods)
        + 2  # axial and orthogonal records
        + len(settings.segmentation_offsets_mm)
        + len(settings.through_plane_mm)
    )
    return len(settings.centerline_fractions) * per_position


def _execute_case(
    writer: _IncrementalWriter, case_id: str, image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray,
    centerline_xyz: np.ndarray, metadata: Mapping[str, Any], settings: PerturbationExperimentConfig,
) -> int:
    """Execute all perturbations for one case, retaining only current arrays."""
    expected = _expected_rows_per_case(settings)
    if writer.case_counts.get(case_id, 0) == expected:
        return 0
    frames = centerline_geometry(centerline_xyz)
    positions = _selected_positions(centerline_xyz, frames, settings.centerline_fractions)
    baselines: dict[int, dict[str, Any]] = {}
    writes = 0
    # Baselines, plane angle, centreline position, interpolation, and axial/orthogonal comparisons.
    for position_index, distance_mm, center, tangent, normal_u, curvature in positions:
        baseline = _measure(image_ijk, mask_ijk, affine, center, tangent, normal_u, curvature, distance_mm, settings)
        baselines[position_index] = baseline
        writes += int(writer.append(_row(writer, case_id, position_index, distance_mm, curvature, baseline, baseline, metadata, settings,
                                         "baseline", 0.0, "mm", "ideal", "linear", np.nan, "orthogonal")))
        for axis_name, axis in (("normal_u", normal_u), ("normal_v", np.cross(tangent, normal_u))):
            for angle in settings.plane_angle_degrees:
                for sign, sign_name in ((-1.0, "negative"), (1.0, "positive")):
                    rotated_tangent = _unit(_rotate(tangent, axis, sign * angle))
                    rotated_u = _unit(_rotate(normal_u, axis, sign * angle))
                    measured = _measure(image_ijk, mask_ijk, affine, center, rotated_tangent, rotated_u, curvature, distance_mm, settings)
                    writes += int(writer.append(_row(writer, case_id, position_index, distance_mm, curvature, baseline, measured, metadata, settings,
                                                     "plane_angle_error", sign * angle, "degrees", f"{axis_name}_{sign_name}", "linear", np.nan, "oblique")))
        for offset in settings.centerline_position_offsets_mm:
            for sign, direction in ((-1.0, "proximal"), (1.0, "distal")):
                target = distance_mm + sign * offset
                try:
                    shifted_center, shifted_tangent, shifted_u, shifted_curvature, _ = _arc_frame(centerline_xyz, frames, target)
                except ValueError as exc:
                    row = _unsupported_row(writer, case_id, position_index, distance_mm, curvature, baseline, metadata, settings,
                                           "centerline_position_error", sign * offset, "mm", direction, "linear", np.nan, str(exc))
                else:
                    measured = _measure(image_ijk, mask_ijk, affine, shifted_center, shifted_tangent, shifted_u, shifted_curvature, target, settings)
                    row = _row(writer, case_id, position_index, distance_mm, curvature, baseline, measured, metadata, settings,
                               "centerline_position_error", sign * offset, "mm", direction, "linear", np.nan, "orthogonal")
                writes += int(writer.append(row))
        for method in settings.image_interpolation_methods:
            measured = _measure(image_ijk, mask_ijk, affine, center, tangent, normal_u, curvature, distance_mm, settings, image_method=method)
            writes += int(writer.append(_row(writer, case_id, position_index, distance_mm, curvature, baseline, measured, metadata, settings,
                                             "image_interpolation", 0.0, "mm", "ideal", method, np.nan, "orthogonal",
                                             "mask interpolation fixed to nearest-neighbour")))
        axial = _measure(image_ijk, mask_ijk, affine, center, tangent, normal_u, curvature, distance_mm, settings, plane="axial")
        writes += int(writer.append(_row(writer, case_id, position_index, distance_mm, curvature, baseline, axial, metadata, settings,
                                         "measurement_plane", 0.0, "degrees", "world_z_axial", "linear", np.nan, "axial")))
        writes += int(writer.append(_row(writer, case_id, position_index, distance_mm, curvature, baseline, baseline, metadata, settings,
                                         "measurement_plane", 0.0, "degrees", "centerline_orthogonal", "linear", np.nan, "orthogonal")))
    # Boundary variations: materialise exactly one temporary binary volume at a time.
    for offset in settings.segmentation_offsets_mm:
        varied_mask = physically_offset_mask(mask_ijk, affine, offset)
        for position_index, distance_mm, center, tangent, normal_u, curvature in positions:
            measured = _measure(image_ijk, varied_mask, affine, center, tangent, normal_u, curvature, distance_mm, settings)
            writes += int(writer.append(_row(writer, case_id, position_index, distance_mm, curvature, baselines[position_index], measured, metadata, settings,
                                             "segmentation_boundary_offset", offset, "mm", "outward_positive", "linear", np.nan, "orthogonal",
                                             "physical signed-distance offset")))
        del varied_mask
    # Through-plane simulation likewise retains one filtered image/mask pair at a time.
    for thickness in settings.through_plane_mm:
        try:
            filtered_image, filtered_mask, detail = simulate_effective_through_plane(image_ijk, mask_ijk, affine, thickness)
        except ValueError as exc:
            for position_index, distance_mm, _, _, _, curvature in positions:
                writes += int(writer.append(_unsupported_row(writer, case_id, position_index, distance_mm, curvature, baselines[position_index], metadata, settings,
                                                             "through_plane_resolution", thickness, "mm", "source_k", "linear", thickness, str(exc))))
            continue
        for position_index, distance_mm, center, tangent, normal_u, curvature in positions:
            measured = _measure(filtered_image, filtered_mask, affine, center, tangent, normal_u, curvature, distance_mm, settings)
            writes += int(writer.append(_row(writer, case_id, position_index, distance_mm, curvature, baselines[position_index], measured, metadata, settings,
                                             "through_plane_resolution", thickness, "mm", "source_k", "linear", thickness, "orthogonal", detail)))
        del filtered_image, filtered_mask
    return writes


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _as_float(row: Mapping[str, str], key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except (TypeError, ValueError):
        return np.nan


def _plot_experiment_outputs(rows: list[dict[str, str]], output_dir: Path) -> dict[str, str]:
    """Plot observed effects; invalid/unsupported rows are excluded visibly."""
    valid = [row for row in rows if row.get("qc_status") == "ok" and row.get("perturbation_type") != "baseline"]
    effects_path = output_dir / "perturbation_effects.png"
    stratified_path = output_dir / "sensitivity_by_vessel_features.png"
    if not valid:
        return {"effects_figure": str(effects_path), "feature_figure": str(stratified_path)}
    types = [
        "plane_angle_error", "centerline_position_error", "segmentation_boundary_offset",
        "through_plane_resolution", "image_interpolation", "measurement_plane",
    ]
    labels = ["plane angle", "centreline position", "boundary", "through-plane", "interpolation", "axial vs orthogonal"]
    values = []
    area_values = []
    for item in types:
        current = [_as_float(row, "percent_diameter_difference") for row in valid if row.get("perturbation_type") == item]
        current = [value for value in current if np.isfinite(value)]
        values.append(float(np.mean(current)) if current else np.nan)
        current_area = [_as_float(row, "percent_area_difference") for row in valid if row.get("perturbation_type") == item]
        current_area = [value for value in current_area if np.isfinite(value)]
        area_values.append(float(np.mean(current_area)) if current_area else np.nan)
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    colors = ["#4c72b0" if np.isfinite(value) else "#c5c5c5" for value in values]
    axes[0].bar(labels, values, color=colors)
    axes[0].tick_params(axis="x", rotation=28)
    axes[0].set_ylabel("Mean absolute diameter difference (%)")
    axes[0].set_title("Observed measurement sensitivity by perturbation")
    axes[0].grid(axis="y", alpha=0.25)
    area_colors = ["#55a868" if np.isfinite(value) else "#c5c5c5" for value in area_values]
    axes[1].bar(labels, area_values, color=area_colors)
    axes[1].tick_params(axis="x", rotation=28)
    axes[1].set_ylabel("Mean absolute area difference (%)")
    axes[1].set_title("Observed area sensitivity by perturbation")
    axes[1].grid(axis="y", alpha=0.25)
    for item, label, color in (("plane_angle_error", "plane angle", "#c44e52"), ("segmentation_boundary_offset", "boundary", "#4c72b0"), ("through_plane_resolution", "through-plane", "#55a868")):
        selected = [row for row in valid if row.get("perturbation_type") == item]
        x = [abs(_as_float(row, "perturbation_magnitude")) for row in selected]
        y = [_as_float(row, "percent_diameter_difference") for row in selected]
        keep = [(a, b) for a, b in zip(x, y) if np.isfinite(a) and np.isfinite(b)]
        if keep:
            axes[2].scatter(*zip(*keep), alpha=0.35, s=18, label=label, color=color)
    axes[2].set_xlabel("Magnitude (degrees for angle; mm otherwise)")
    axes[2].set_ylabel("Absolute diameter difference (%)")
    axes[2].set_title("Magnitude-response observations")
    axes[2].legend(); axes[2].grid(alpha=0.25)
    figure.savefig(effects_path, dpi=220)
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    features = (
        ("vessel_diameter_mm", "Configured vessel diameter (mm)"),
        ("vessel_angle_deg", "Tilt angle (degrees)"),
        ("local_curvature_mm_inv", "Local curvature (mm⁻¹)"),
        ("configured_tortuosity_amplitude_mm", "Tortuosity amplitude (mm)"),
    )
    palette = {item: color for item, color in zip(types, ("#c44e52", "#8172b2", "#4c72b0", "#55a868", "#ccb974", "#64b5cd"))}
    for axis, (feature, title) in zip(axes.ravel(), features):
        for item in types:
            selected = [row for row in valid if row.get("perturbation_type") == item]
            x = [_as_float(row, feature) for row in selected]
            y = [_as_float(row, "percent_diameter_difference") for row in selected]
            keep = [(a, b) for a, b in zip(x, y) if np.isfinite(a) and np.isfinite(b)]
            if keep:
                axis.scatter(*zip(*keep), s=13, alpha=0.30, label=item.replace("_", " "), color=palette[item])
        axis.set_xlabel(title); axis.set_ylabel("Absolute diameter difference (%)"); axis.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, fontsize=8)
    figure.savefig(stratified_path, dpi=220)
    plt.close(figure)
    return {"effects_figure": str(effects_path), "feature_figure": str(stratified_path)}


def _load_phantom_configs(path: str | Path) -> list[PhantomConfig]:
    import yaml

    content = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = content.get("phantoms", content if isinstance(content, list) else [])
    if not isinstance(entries, list):
        raise ValueError("synthetic experiment phantom configuration must contain a 'phantoms' list")
    return [PhantomConfig.from_mapping(entry) for entry in entries]


def _case_metadata(config: PhantomConfig, truth: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "case_indicator": "synthetic", "phantom_type": config.phantom_type, "seed": config.seed,
        "vessel_diameter_mm": config.diameter_mm,
        "vessel_angle_deg": config.angle_deg if config.phantom_type == "tilted_cylinder" else np.nan,
        "configured_curvature_amplitude_mm": config.curvature_amplitude_mm if config.phantom_type == "curved_tube" else np.nan,
        "configured_tortuosity_amplitude_mm": config.tortuosity_amplitude_mm if config.phantom_type == "tortuous_tube" else np.nan,
        "truth": truth,
    }


def _expanded_synthetic_cases(settings: SyntheticSensitivityConfig) -> list[PhantomConfig]:
    base = _load_phantom_configs(settings.phantom_config)
    lookup = {config.phantom_type: config for config in base}
    required = ("tilted_cylinder", "straight_cylinder", "curved_tube", "tortuous_tube")
    if any(item not in lookup for item in required):
        raise ValueError("synthetic experiment needs straight, tilted, curved, and tortuous phantom definitions")
    expanded = list(base)
    for angle in settings.tilted_angles_deg:
        expanded.append(replace(lookup["tilted_cylinder"], name=f"tilted_angle_{angle:g}", angle_deg=float(angle)))
    for diameter in settings.diameter_sweep_mm:
        expanded.append(replace(lookup["straight_cylinder"], name=f"straight_diameter_{diameter:g}", diameter_mm=float(diameter)))
    for amplitude in settings.curvature_amplitudes_mm:
        expanded.append(replace(lookup["curved_tube"], name=f"curved_amplitude_{amplitude:g}", curvature_amplitude_mm=float(amplitude)))
    for amplitude in settings.tortuosity_amplitudes_mm:
        expanded.append(replace(lookup["tortuous_tube"], name=f"tortuous_amplitude_{amplitude:g}", tortuosity_amplitude_mm=float(amplitude)))
    # Retain named base cases but discard exact physical duplicates introduced by a sweep.
    unique: list[PhantomConfig] = []
    seen: set[str] = set()
    for config in expanded:
        identity = json.dumps({key: value for key, value in asdict(config).items() if key not in ("name", "metadata")}, sort_keys=True, default=str)
        if identity not in seen:
            unique.append(config)
            seen.add(identity)
    return unique


def _finish(writer: _IncrementalWriter, output_dir: str | Path, writes: int) -> dict[str, Any]:
    output = Path(output_dir)
    rows = _read_rows(writer.path)
    figures = _plot_experiment_outputs(rows, output)
    valid = [row for row in rows if row.get("qc_status") == "ok"]
    summary = {
        "schema_version": 1, "experiment_id": writer.experiment_id, "rows_total": len(rows), "rows_written_this_run": writes,
        "rows_ok": len(valid), "rows_unsupported": sum(row.get("qc_status") == "unsupported" for row in rows),
        "outputs": {"measurements_csv": str(writer.path), "manifest": str(writer.manifest_path), **figures},
        "storage_policy": "Measurements and figures only; source and perturbation volumes are generated or transformed lazily in memory.",
    }
    summary_path = output / "perturbation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["outputs"]["summary"] = str(summary_path)
    return summary


def run_perturbation_experiment(
    image_ijk: np.ndarray, mask_ijk: np.ndarray, affine: np.ndarray, centerline_xyz_mm: np.ndarray, output_dir: str | Path,
    config: PerturbationExperimentConfig | None = None, *, case_id: str = "case", metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a resumable experiment for one already-measured vessel case."""
    settings = config or PerturbationExperimentConfig()
    settings.validate()
    info = dict(metadata or {})
    manifest = {"kind": "single_case_perturbation", "config": asdict(settings), "case_id": case_id, "metadata": {key: value for key, value in info.items() if key != "truth"}}
    writer = _IncrementalWriter(output_dir, manifest)
    writes = _execute_case(writer, case_id, np.asarray(image_ijk), np.asarray(mask_ijk, bool), np.asarray(affine, float), np.asarray(centerline_xyz_mm, float), info, settings)
    return _finish(writer, output_dir, writes)


def run_synthetic_sensitivity_experiment(output_dir: str | Path, config: SyntheticSensitivityConfig | None = None) -> dict[str, Any]:
    """Generate phantoms one at a time and execute the full perturbation study."""
    settings = config or SyntheticSensitivityConfig()
    settings.validate()
    cases = _expanded_synthetic_cases(settings)
    manifest = {"kind": "synthetic_perturbation_sensitivity", "config": asdict(settings), "expanded_cases": [asdict(case) for case in cases]}
    writer = _IncrementalWriter(output_dir, manifest)
    writes = 0
    for phantom in cases:
        # Avoid even regenerating a phantom once every deterministic row for it
        # is already present. Partial cases still regenerate only that one case
        # and preserve their completed rows through run-key de-duplication.
        if writer.case_counts.get(phantom.name, 0) == _expected_rows_per_case(settings):
            continue
        image_zyx, mask_zyx, truth = generate_phantom(phantom)
        writes += _execute_case(writer, phantom.name, image_zyx.transpose(2, 1, 0), mask_zyx.transpose(2, 1, 0),
                                np.asarray(truth["affine_xyz_mm"], float), np.asarray(truth["centerline_xyz_mm"], float),
                                _case_metadata(phantom, truth), settings)
        del image_zyx, mask_zyx
    return _finish(writer, output_dir, writes)
