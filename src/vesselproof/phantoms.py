"""Mathematically defined, physical-space vascular phantoms.

Generation arrays use ``(z, y, x)``; saved NIfTI arrays use the conventional
``(x, y, z)`` order. All ground-truth coordinates use physical ``(x, y, z)``
millimetres and the NIfTI affine follows those same physical axes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter


PHANTOM_TYPES = (
    "straight_cylinder", "tilted_cylinder", "elliptical_tube", "tapering_tube",
    "curved_tube", "tortuous_tube", "focal_bulge",
)


@dataclass
class PhantomConfig:
    """A single phantom specification; dimensional values are millimetres."""

    name: str = "phantom"
    phantom_type: str = "straight_cylinder"
    dimensions_zyx: tuple[int, int, int] = (64, 64, 64)
    spacing_zyx_mm: tuple[float, float, float] = (1.0, 1.0, 1.0)
    diameter_mm: float = 10.0
    length_mm: float | None = None
    angle_deg: float = 25.0
    ellipse_ratio: float = 0.65
    taper_ratio: float = 0.55
    curvature_amplitude_mm: float = 9.0
    tortuosity_amplitude_mm: float = 5.0
    tortuosity_cycles: float = 2.0
    bulge_ratio: float = 1.6
    bulge_width_fraction: float = 0.14
    vessel_intensity_hu: float = 250.0
    background_intensity_hu: float = -100.0
    noise_std_hu: float = 12.0
    partial_volume_blur_mm: float = 0.75
    seed: int = 0
    centerline_samples: int = 401
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "PhantomConfig":
        values = dict(values)
        for key in ("dimensions_zyx", "spacing_zyx_mm"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)

    def validate(self) -> None:
        if self.phantom_type not in PHANTOM_TYPES:
            raise ValueError(f"Unknown phantom type {self.phantom_type!r}; choose from {PHANTOM_TYPES}")
        if len(self.dimensions_zyx) != 3 or any(v < 8 for v in self.dimensions_zyx):
            raise ValueError("dimensions_zyx must contain three integers >= 8")
        if len(self.spacing_zyx_mm) != 3 or any(v <= 0 for v in self.spacing_zyx_mm):
            raise ValueError("spacing_zyx_mm must contain three positive values")
        if self.diameter_mm <= 0 or self.centerline_samples < 5:
            raise ValueError("diameter_mm must be positive and centerline_samples >= 5")
        if self.partial_volume_blur_mm < 0 or self.noise_std_hu < 0:
            raise ValueError("blur and noise must be non-negative")


def _extent_xyz(config: PhantomConfig) -> np.ndarray:
    return np.asarray(config.dimensions_zyx[::-1], float) * np.asarray(config.spacing_zyx_mm[::-1], float)


def _normalise_rows(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _centreline_and_radii(config: PhantomConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    extent = _extent_xyz(config)
    t = np.linspace(-0.5, 0.5, config.centerline_samples)
    length = float(config.length_mm or (extent[2] - 2.5 * config.diameter_mm))
    length = max(length, config.diameter_mm * 2.0)
    z = extent[2] / 2.0 + length * t
    x = np.full_like(t, extent[0] / 2.0)
    y = np.full_like(t, extent[1] / 2.0)
    radius = np.full_like(t, config.diameter_mm / 2.0)
    minor_radius = radius.copy()
    if config.phantom_type == "tilted_cylinder":
        theta = np.deg2rad(config.angle_deg)
        x += length * t * np.sin(theta)
        z = extent[2] / 2.0 + length * t * np.cos(theta)
    elif config.phantom_type == "elliptical_tube":
        minor_radius = radius * config.ellipse_ratio
    elif config.phantom_type == "tapering_tube":
        radius *= 1.0 + (config.taper_ratio - 1.0) * (t + 0.5)
        minor_radius = radius.copy()
    elif config.phantom_type == "curved_tube":
        x += config.curvature_amplitude_mm * (4.0 * t**2 - 1.0)
    elif config.phantom_type == "tortuous_tube":
        phase = 2.0 * np.pi * config.tortuosity_cycles * (t + 0.5)
        x += config.tortuosity_amplitude_mm * np.sin(phase)
        y += config.tortuosity_amplitude_mm * 0.55 * np.cos(phase)
    elif config.phantom_type == "focal_bulge":
        sigma = max(config.bulge_width_fraction, 0.02)
        radius *= 1.0 + (config.bulge_ratio - 1.0) * np.exp(-0.5 * (t / sigma) ** 2)
        minor_radius = radius.copy()
    return np.column_stack([x, y, z]), radius, minor_radius


def _local_orientation(centerline: np.ndarray) -> np.ndarray:
    return _normalise_rows(np.gradient(centerline, axis=0))


def _signed_boundary(
    points: np.ndarray, centerline: np.ndarray, radii: np.ndarray, minor_radii: np.ndarray,
    orientations: np.ndarray, elliptical: bool,
) -> np.ndarray:
    """Evaluate a one-slice tube field, limiting working memory to one slice."""
    delta = points[:, :, None, :] - centerline[None, None, :, :]
    nearest = np.argmin(np.einsum("...i,...i->...", delta, delta), axis=2)
    local_delta = points - centerline[nearest]
    tangent = orientations[nearest]
    axial = np.sum(local_delta * tangent, axis=2)
    radial = local_delta - axial[:, :, None] * tangent
    # A normal-plane field alone would indefinitely extend the two endpoint
    # discs. Treat terminal points as spherical caps for circular tubes, and
    # reject them for the ellipse's planar terminal sections.
    outside_endpoints = ((nearest == 0) & (axial < 0.0)) | ((nearest == len(centerline) - 1) & (axial > 0.0))
    if not elliptical:
        regular = np.linalg.norm(radial, axis=2) - radii[nearest]
        end_cap = np.linalg.norm(local_delta, axis=2) - radii[nearest]
        return np.where(outside_endpoints, end_cap, regular)
    # Major axis is projected physical x; this remains stable for the z-aligned ellipse.
    major = np.broadcast_to(np.array([1.0, 0.0, 0.0]), tangent.shape).copy()
    major -= np.sum(major * tangent, axis=2)[:, :, None] * tangent
    fallback = np.linalg.norm(major, axis=2) < 1e-5
    major[fallback] = np.array([0.0, 1.0, 0.0])
    major /= np.linalg.norm(major, axis=2)[:, :, None]
    minor = np.cross(tangent, major)
    a = np.sum(radial * major, axis=2)
    b = np.sum(radial * minor, axis=2)
    regular = (a / radii[nearest]) ** 2 + (b / minor_radii[nearest]) ** 2 - 1.0
    return np.where(outside_endpoints, 1.0, regular)


def _affine(config: PhantomConfig) -> np.ndarray:
    sz, sy, sx = config.spacing_zyx_mm
    # Generation samples at (index + 1/2) * spacing. NIfTI affines map voxel
    # *centres* at integer indices, so the half-voxel translation is essential
    # for physical agreement with the mathematical ground truth.
    affine = np.diag([sx, sy, sz, 1.0]).astype(float)
    affine[:3, 3] = [sx / 2.0, sy / 2.0, sz / 2.0]
    return affine


def generate_phantom(config: PhantomConfig) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return CT-like image, binary mask, and serialisable physical ground truth."""
    config.validate()
    nz, ny, nx = config.dimensions_zyx
    sz, sy, sx = config.spacing_zyx_mm
    centerline, radii, minor_radii = _centreline_and_radii(config)
    orientation = _local_orientation(centerline)
    mask = np.zeros((nz, ny, nx), dtype=bool)
    xx, yy = np.meshgrid((np.arange(nx) + 0.5) * sx, (np.arange(ny) + 0.5) * sy, indexing="xy")
    elliptical = config.phantom_type == "elliptical_tube"
    for z_index in range(nz):
        points = np.stack([xx, yy, np.full_like(xx, (z_index + 0.5) * sz)], axis=-1)
        mask[z_index] = _signed_boundary(points, centerline, radii, minor_radii, orientation, elliptical) <= 0.0
    partial_volume = mask.astype(np.float32)
    if config.partial_volume_blur_mm > 0:
        partial_volume = gaussian_filter(partial_volume, sigma=np.asarray(config.partial_volume_blur_mm) / np.asarray(config.spacing_zyx_mm), mode="nearest")
    image = config.background_intensity_hu + (config.vessel_intensity_hu - config.background_intensity_hu) * partial_volume
    if config.noise_std_hu:
        image += np.random.default_rng(config.seed).normal(0.0, config.noise_std_hu, size=image.shape)
    lengths = np.linalg.norm(np.diff(centerline, axis=0), axis=1)
    positions = np.r_[0.0, np.cumsum(lengths)]
    area = np.pi * radii**2 if not elliptical else np.pi * radii * minor_radii
    truth: dict[str, Any] = {
        "schema_version": 1,
        "coordinate_convention": "Physical points and saved NIfTI axes are [x, y, z] mm; generation arrays are [z, y, x].",
        "phantom_type": config.phantom_type,
        "config": asdict(config),
        "true_diameter_mm": float(config.diameter_mm),
        "centerline_xyz_mm": centerline.tolist(),
        "local_orientation_xyz": orientation.tolist(),
        "centerline_position_mm": positions.tolist(),
        "local_diameter_mm": (2.0 * radii).tolist(),
        "cross_sectional_area_mm2": area.tolist(),
        "vessel_length_mm": float(positions[-1]),
        "affine_xyz_mm": _affine(config).tolist(),
    }
    if elliptical:
        truth["local_minor_diameter_mm"] = (2.0 * minor_radii).tolist()
    return image.astype(np.float32), mask, truth


def save_phantom(output_dir: str | Path, config: PhantomConfig) -> dict[str, Path]:
    """Generate and write image, mask, and ground truth with a shared basename."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    image, mask, truth = generate_phantom(config)
    paths = {
        "image": out / f"{config.name}_image.nii.gz",
        "mask": out / f"{config.name}_mask.nii.gz",
        "ground_truth": out / f"{config.name}_ground_truth.json",
    }
    affine = _affine(config)
    # NIfTI axis 0/1/2 convention is x/y/z. Generation remains z/y/x internally,
    # so transpose before writing rather than publishing a misleading affine.
    for data, path in ((image, paths["image"]), (mask.astype(np.uint8), paths["mask"])):
        nifti = nib.Nifti1Image(data.transpose(2, 1, 0), affine)
        nifti.set_qform(affine, code=1)
        nifti.set_sform(affine, code=1)
        nib.save(nifti, path)
    paths["ground_truth"].write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return paths


def validate_phantom(output_dir: str | Path, name: str) -> dict[str, Any]:
    """Check generated data against its configuration and physical sidecar."""
    out = Path(output_dir)
    paths = [out / f"{name}_{suffix}" for suffix in ("image.nii.gz", "mask.nii.gz", "ground_truth.json")]
    if not all(path.exists() for path in paths):
        raise FileNotFoundError("Missing phantom outputs: " + ", ".join(str(p) for p in paths if not p.exists()))
    image, mask = nib.load(paths[0]), nib.load(paths[1])
    truth = json.loads(paths[2].read_text(encoding="utf-8"))
    config = PhantomConfig.from_mapping(truth["config"])
    errors: list[str] = []
    expected_shape_xyz = tuple(config.dimensions_zyx[::-1])
    if image.shape != expected_shape_xyz or mask.shape != expected_shape_xyz:
        errors.append("image or mask dimensions do not match configuration")
    if not np.allclose(image.affine, _affine(config)) or not np.allclose(mask.affine, _affine(config)):
        errors.append("NIfTI affine does not match configured physical spacing")
    data = np.asanyarray(mask.dataobj)
    if not np.all(np.isin(data, [0, 1])) or not np.any(data):
        errors.append("mask must be non-empty and binary")
    if len(truth["centerline_xyz_mm"]) != config.centerline_samples:
        errors.append("ground-truth centerline has unexpected sample count")
    if not np.isclose(truth["vessel_length_mm"], truth["centerline_position_mm"][-1]):
        errors.append("ground-truth length does not match centerline positions")
    return {"valid": not errors, "errors": errors, "name": name, "shape_xyz": list(image.shape), "vessel_voxels": int(data.sum())}
