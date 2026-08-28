"""Physical-coordinate geometry utilities and NIfTI quality control.

All transformations use homogeneous affines mapping voxel coordinates ordered
``(i, j, k)`` to physical millimetres ordered ``(x, y, z)``. NIfTI affine
coordinates are conventionally RAS+; DICOM reports use DICOM patient LPS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


class GeometryValidationError(ValueError):
    """Raised in strict mode when a QC report contains an error."""

    def __init__(self, report: dict[str, Any]):
        self.report = report
        super().__init__("Geometry QC failed: " + "; ".join(issue["code"] for issue in report["issues"] if issue["severity"] == "error"))


def voxel_to_physical(voxels_ijk: np.ndarray | list[float], affine: np.ndarray) -> np.ndarray:
    """Map one or more voxel ``(i,j,k)`` coordinates to physical millimetres."""
    points = np.asarray(voxels_ijk, dtype=float)
    if points.shape[-1] != 3:
        raise ValueError("voxel coordinates must have a final dimension of length 3")
    matrix = np.asarray(affine, dtype=float)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("affine must be a finite 4x4 matrix")
    homogeneous = np.concatenate([points, np.ones(points.shape[:-1] + (1,))], axis=-1)
    return (homogeneous @ matrix.T)[..., :3]


def physical_to_voxel(points_xyz_mm: np.ndarray | list[float], affine: np.ndarray) -> np.ndarray:
    """Map one or more physical ``(x,y,z)`` mm coordinates to voxel coordinates."""
    points = np.asarray(points_xyz_mm, dtype=float)
    matrix = np.asarray(affine, dtype=float)
    if points.shape[-1] != 3:
        raise ValueError("physical coordinates must have a final dimension of length 3")
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("affine is not invertible") from exc
    return voxel_to_physical(points, inverse)


def affine_geometry(affine: np.ndarray) -> dict[str, Any]:
    """Expose origin, spacing, directions, and orientation of a voxel affine."""
    matrix = np.asarray(affine, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError("affine must be 4x4")
    vectors = matrix[:3, :3]
    spacing = np.linalg.norm(vectors, axis=0)
    if np.any(spacing <= 0) or not np.all(np.isfinite(spacing)):
        raise ValueError("affine has zero-length or non-finite spatial axes")
    direction = vectors / spacing
    return {
        "origin_mm": matrix[:3, 3].tolist(),
        "spacing_mm": spacing.tolist(),
        "direction_cosines": direction.tolist(),
        "orientation": list(nib.orientations.aff2axcodes(matrix)),
        "affine": matrix.tolist(),
    }


def _issue(severity: str, code: str, message: str, **details: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"severity": severity, "code": code, "message": message}
    if details:
        result["details"] = details
    return result


def report_has_errors(report: dict[str, Any]) -> bool:
    return any(issue["severity"] == "error" for issue in report["issues"])


def enforce_strict(report: dict[str, Any]) -> dict[str, Any]:
    """Raise when a report contains unsafe geometry errors; otherwise return it."""
    if report_has_errors(report):
        raise GeometryValidationError(report)
    return report


def _nifti_summary(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    image = nib.load(str(path))
    issues: list[dict[str, Any]] = []
    if image.ndim != 3:
        issues.append(_issue("error", "NON_3D_VOLUME", "Only 3-D NIfTI images are supported", ndim=image.ndim))
    affine = np.asarray(image.affine, dtype=float)
    try:
        geometry = affine_geometry(affine)
    except ValueError as exc:
        geometry = {"affine": affine.tolist()}
        issues.append(_issue("error", "INVALID_AFFINE", str(exc)))
    data = np.asanyarray(image.dataobj)
    finite = np.isfinite(data)
    if not finite.all():
        issues.append(_issue("error", "NONFINITE_VALUES", "Image contains NaN or infinite values", nonfinite_voxels=int((~finite).sum())))
    finite_data = data[finite]
    intensity = {
        "dtype": str(data.dtype),
        "finite_voxels": int(finite.sum()),
        "nonfinite_voxels": int((~finite).sum()),
    }
    if finite_data.size:
        intensity.update({
            "min": float(finite_data.min()), "max": float(finite_data.max()),
            "mean": float(finite_data.mean()), "std": float(finite_data.std()),
            "percentiles": {str(q): float(np.percentile(finite_data, q)) for q in (1, 50, 99)},
        })
    return {
        "path": str(path),
        "shape_ijk": list(image.shape),
        "geometry": geometry,
        "intensity": intensity,
    }, issues


def inspect_nifti(path: str | Path, mask_path: str | Path | None = None, *, strict: bool = False,
                  affine_tolerance_mm: float = 1e-4) -> dict[str, Any]:
    """Inspect NIfTI image geometry, optional mask agreement, and intensities."""
    volume, issues = _nifti_summary(path)
    report: dict[str, Any] = {
        "schema_version": 1, "kind": "nifti_geometry_qc", "mode": "strict" if strict else "permissive",
        "volume": volume, "issues": issues,
    }
    if mask_path is not None:
        mask, mask_issues = _nifti_summary(mask_path)
        report["mask"] = mask
        issues.extend(mask_issues)
        shape_match = volume["shape_ijk"] == mask["shape_ijk"]
        image_affine = np.asarray(volume["geometry"].get("affine", np.eye(4)))
        mask_affine = np.asarray(mask["geometry"].get("affine", np.eye(4)))
        affine_match = np.allclose(image_affine, mask_affine, rtol=0.0, atol=affine_tolerance_mm)
        report["image_mask_geometry_agreement"] = {
            "shape_match": bool(shape_match), "affine_match": bool(affine_match), "affine_tolerance_mm": affine_tolerance_mm,
        }
        if not shape_match:
            issues.append(_issue("error", "MASK_SHAPE_MISMATCH", "Image and mask shapes differ", image_shape=volume["shape_ijk"], mask_shape=mask["shape_ijk"]))
        if not affine_match:
            issues.append(_issue("error", "MASK_AFFINE_MISMATCH", "Image and mask physical geometry differs", tolerance_mm=affine_tolerance_mm))
    report["status"] = "error" if report_has_errors(report) else "ok"
    return enforce_strict(report) if strict else report


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    """Write a stable, human-readable JSON QC report."""
    import json

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return target
