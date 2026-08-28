"""Conventional single-frame CT DICOM inspection and synthetic test fixtures.

Files are ordered by projection of ``ImagePositionPatient`` onto the normal
derived from ``ImageOrientationPatient``; ``InstanceNumber`` is never used for
geometric ordering. DICOM physical coordinates are patient LPS millimetres.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import shutil

import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from .geometry import _issue, enforce_strict, report_has_errors


POSITION_TOLERANCE_MM = 1e-2
ORIENTATION_TOLERANCE = 1e-4
SPACING_RELATIVE_TOLERANCE = 1e-2


def _as_vector(dataset: Any, attribute: str, length: int) -> np.ndarray | None:
    value = getattr(dataset, attribute, None)
    if value is None or len(value) != length:
        return None
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return result if np.all(np.isfinite(result)) else None


def _record(path: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    try:
        dataset = pydicom.dcmread(str(path), stop_before_pixels=True, force=False)
    except Exception as exc:  # Filesystem directories commonly contain non-DICOM files.
        return None, _issue("warning", "UNREADABLE_NON_DICOM_FILE", "File is not readable as DICOM", path=str(path), error=str(exc))
    iop = _as_vector(dataset, "ImageOrientationPatient", 6)
    ipp = _as_vector(dataset, "ImagePositionPatient", 3)
    pixel_spacing = _as_vector(dataset, "PixelSpacing", 2)
    required = {"ImagePositionPatient": ipp, "ImageOrientationPatient": iop, "PixelSpacing": pixel_spacing}
    missing = [name for name, value in required.items() if value is None]
    if missing:
        return None, _issue("error", "MISSING_GEOMETRY_ATTRIBUTE", "Slice lacks required CT geometry", path=str(path), attributes=missing)
    if not hasattr(dataset, "Rows") or not hasattr(dataset, "Columns"):
        return None, _issue("error", "MISSING_MATRIX_DIMENSIONS", "Slice lacks Rows or Columns", path=str(path))
    row = iop[:3]
    column = iop[3:]
    normal = np.cross(row, column)
    if np.linalg.norm(row) == 0 or np.linalg.norm(column) == 0 or np.linalg.norm(normal) < 1e-8:
        return None, _issue("error", "INVALID_ORIENTATION", "ImageOrientationPatient is degenerate", path=str(path))
    return {
        "path": str(path),
        "series_instance_uid": str(getattr(dataset, "SeriesInstanceUID", "")),
        "sop_instance_uid": str(getattr(dataset, "SOPInstanceUID", "")),
        "image_position_patient": ipp,
        "image_orientation_patient": iop,
        "pixel_spacing": pixel_spacing,
        "rows": int(dataset.Rows),
        "columns": int(dataset.Columns),
        "normal": normal / np.linalg.norm(normal),
    }, None


def inspect_dicom_directory(directory: str | Path, *, series_uid: str | None = None, strict: bool = False,
                            position_tolerance_mm: float = POSITION_TOLERANCE_MM,
                            orientation_tolerance: float = ORIENTATION_TOLERANCE,
                            spacing_relative_tolerance: float = SPACING_RELATIVE_TOLERANCE) -> dict[str, Any]:
    """Inspect a conventional CT series and return structured physical geometry QC.

    A mixed directory is unsafe unless a single series is explicitly selected.
    Strict mode raises ``GeometryValidationError`` if any error is discovered.
    """
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"DICOM directory does not exist: {root}")
    issues: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        record, issue = _record(path)
        if issue:
            issues.append(issue)
        if record:
            records.append(record)
    report: dict[str, Any] = {
        "schema_version": 1, "kind": "dicom_geometry_qc", "mode": "strict" if strict else "permissive",
        "directory": str(root), "issues": issues,
    }
    if not records:
        issues.append(_issue("error", "NO_DICOM_SLICES", "No readable conventional CT slices found"))
        report["status"] = "error"
        return enforce_strict(report) if strict else report
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["series_instance_uid"]].append(record)
    report["series_found"] = {uid: len(items) for uid, items in sorted(groups.items())}
    if len(groups) > 1 and series_uid is None:
        issues.append(_issue("error", "MIXED_SERIES", "Directory contains more than one SeriesInstanceUID", series_uids=list(groups)))
    selected_uid = series_uid or next(iter(groups))
    if selected_uid not in groups:
        issues.append(_issue("error", "SERIES_NOT_FOUND", "Requested SeriesInstanceUID was not found", series_uid=selected_uid))
        selected: list[dict[str, Any]] = []
    else:
        selected = groups[selected_uid]
    report["selected_series_instance_uid"] = selected_uid
    if selected:
        _inspect_series(selected, report, issues, position_tolerance_mm, orientation_tolerance, spacing_relative_tolerance)
    report["status"] = "error" if report_has_errors(report) else "ok"
    return enforce_strict(report) if strict else report


def _inspect_series(records: list[dict[str, Any]], report: dict[str, Any], issues: list[dict[str, Any]],
                    position_tolerance_mm: float, orientation_tolerance: float, spacing_relative_tolerance: float) -> None:
    reference = records[0]
    row = reference["image_orientation_patient"][:3]
    column = reference["image_orientation_patient"][3:]
    normal = np.cross(row, column)
    normal /= np.linalg.norm(normal)
    orientation = reference["image_orientation_patient"]
    dimensions = (reference["rows"], reference["columns"])
    pixel_spacing = reference["pixel_spacing"]
    for record in records:
        if not np.allclose(record["image_orientation_patient"], orientation, rtol=0.0, atol=orientation_tolerance):
            issues.append(_issue("error", "INCONSISTENT_ORIENTATION", "ImageOrientationPatient differs within series", path=record["path"]))
        if (record["rows"], record["columns"]) != dimensions:
            issues.append(_issue("error", "INCONSISTENT_MATRIX_DIMENSIONS", "Rows/Columns differ within series", path=record["path"], expected=list(dimensions), observed=[record["rows"], record["columns"]]))
        if not np.allclose(record["pixel_spacing"], pixel_spacing, rtol=0.0, atol=position_tolerance_mm):
            issues.append(_issue("error", "INCONSISTENT_PIXEL_SPACING", "PixelSpacing differs within series", path=record["path"]))
    sop_counts = Counter(record["sop_instance_uid"] for record in records)
    duplicates = [uid for uid, count in sop_counts.items() if uid and count > 1]
    if duplicates:
        issues.append(_issue("error", "DUPLICATE_SOP_INSTANCE_UID", "Duplicate SOPInstanceUID values found", values=duplicates))
    ordered = sorted(records, key=lambda item: float(np.dot(item["image_position_patient"], normal)))
    positions = np.asarray([float(np.dot(item["image_position_patient"], normal)) for item in ordered])
    duplicate_indices = np.flatnonzero(np.diff(positions) <= position_tolerance_mm)
    if duplicate_indices.size:
        issues.append(_issue("error", "DUPLICATE_SLICE_POSITION", "Multiple slices occupy the same physical position", positions_mm=[float(positions[i]) for i in duplicate_indices]))
    unique_positions = np.unique(np.round(positions / position_tolerance_mm).astype(np.int64)) * position_tolerance_mm
    differences = np.diff(unique_positions)
    physical_slice_spacing = float(np.median(differences)) if differences.size else None
    if differences.size:
        tolerance = max(position_tolerance_mm, abs(physical_slice_spacing) * spacing_relative_tolerance)
        if np.any(np.abs(differences - physical_slice_spacing) > tolerance):
            issues.append(_issue("error", "NONUNIFORM_SLICE_SPACING", "Slice-to-slice physical spacing is nonuniform", spacing_values_mm=differences.tolist(), median_mm=physical_slice_spacing))
        if np.any(differences > physical_slice_spacing + tolerance):
            issues.append(_issue("error", "GAPPED_OR_MISSING_SLICES", "A physical slice-position gap exceeds expected spacing", spacing_values_mm=differences.tolist(), expected_mm=physical_slice_spacing))
    geometry = {
        "coordinate_system": "DICOM patient LPS millimetres",
        "matrix_dimensions_rows_columns": list(dimensions),
        "pixel_spacing_row_column_mm": pixel_spacing.tolist(),
        "physical_slice_spacing_mm": physical_slice_spacing,
        "image_orientation_patient": orientation.tolist(),
        "slice_normal_lps": normal.tolist(),
        "slice_count": len(records),
        "slice_order": [
            {
                "path": item["path"], "sop_instance_uid": item["sop_instance_uid"],
                "image_position_patient_lps_mm": item["image_position_patient"].tolist(),
                "projection_mm": float(position),
            }
            for item, position in zip(ordered, positions)
        ],
    }
    if ordered:
        geometry["physical_origin_lps_mm"] = ordered[0]["image_position_patient"].tolist()
        geometry["voxel_to_lps_affine"] = _dicom_affine(ordered[0], normal, physical_slice_spacing).tolist()
    report["series"] = geometry


def _dicom_affine(record: dict[str, Any], normal: np.ndarray, slice_spacing: float | None) -> np.ndarray:
    """Affine for DICOM voxel coordinates (column, row, sorted-slice) -> LPS."""
    row = record["image_orientation_patient"][:3]
    column = record["image_orientation_patient"][3:]
    row_spacing, column_spacing = record["pixel_spacing"]
    affine = np.eye(4)
    affine[:3, 0] = row * column_spacing
    affine[:3, 1] = column * row_spacing
    affine[:3, 2] = normal * (slice_spacing or 1.0)
    affine[:3, 3] = record["image_position_patient"]
    return affine


def write_synthetic_dicom_series(nifti_path: str | Path, output_dir: str | Path, *, variant: str = "valid",
                                 series_instance_uid: str | None = None) -> Path:
    """Write a CT DICOM fixture from a VesselProof NIfTI volume.

    ``variant`` may be ``valid``, ``shuffled``, ``reversed``, ``duplicate``,
    ``missing``, ``inconsistent_orientation``, or ``nonuniform_spacing``.
    File names intentionally do not encode physical slice order for shuffled and
    reversed variants.
    """
    variants = {"valid", "shuffled", "reversed", "duplicate", "missing", "inconsistent_orientation", "nonuniform_spacing"}
    if variant not in variants:
        raise ValueError(f"Unknown synthetic DICOM variant {variant!r}")
    image = nib.load(str(nifti_path))
    if image.ndim != 3:
        raise ValueError("Synthetic DICOM source must be a 3-D NIfTI")
    data = np.asanyarray(image.dataobj)
    affine_ras = np.asarray(image.affine, dtype=float)
    ras_to_lps = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine_lps = ras_to_lps @ affine_ras
    x_vector, y_vector, z_vector = affine_lps[:3, 0], affine_lps[:3, 1], affine_lps[:3, 2]
    sx, sy, sz = (np.linalg.norm(vector) for vector in (x_vector, y_vector, z_vector))
    row_direction, column_direction = x_vector / sx, y_vector / sy
    orientation = np.r_[row_direction, column_direction]
    origin = affine_lps[:3, 3]
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    uid = series_instance_uid or generate_uid()
    study_uid, frame_uid = generate_uid(), generate_uid()
    indices = list(range(data.shape[2]))
    if variant == "missing" and len(indices) > 3:
        indices.pop(len(indices) // 2)
    if variant == "shuffled":
        indices = list(reversed(indices[::2])) + indices[1::2]
    elif variant == "reversed":
        indices = list(reversed(indices))
    for file_index, slice_index in enumerate(indices):
        position = origin + z_vector * slice_index
        if variant == "nonuniform_spacing" and slice_index >= data.shape[2] // 2:
            position = position + (0.35 * sz) * (z_vector / sz)
        iop = orientation.copy()
        if variant == "inconsistent_orientation" and file_index == len(indices) // 2:
            iop[1] += 0.02
            iop[:3] /= np.linalg.norm(iop[:3])
        destination = target / f"slice_{file_index:04d}.dcm"
        _write_ct_slice(destination, data[:, :, slice_index].T, uid, study_uid, frame_uid, generate_uid(), position, iop, sy, sx, sz)
    if variant == "duplicate" and indices:
        source = target / "slice_0000.dcm"
        duplicate = target / "duplicate_position.dcm"
        shutil.copyfile(source, duplicate)
        duplicated = pydicom.dcmread(str(duplicate))
        duplicated.SOPInstanceUID = generate_uid()
        duplicated.file_meta.MediaStorageSOPInstanceUID = duplicated.SOPInstanceUID
        duplicated.save_as(str(duplicate), write_like_original=False)
    return target


def _write_ct_slice(path: Path, pixels_yx: np.ndarray, series_uid: str, study_uid: str, frame_uid: str, sop_uid: str,
                    position_lps: np.ndarray, orientation: np.ndarray, row_spacing: float, column_spacing: float,
                    slice_thickness: float) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()
    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = CTImageStorage
    dataset.SOPInstanceUID = sop_uid
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = series_uid
    dataset.FrameOfReferenceUID = frame_uid
    dataset.Modality = "CT"
    dataset.PatientName = "VesselProof^Synthetic"
    dataset.PatientID = "VESSELPROOF_SYNTHETIC"
    dataset.StudyDate = "20260101"
    dataset.SeriesNumber = 1
    dataset.InstanceNumber = 1  # Deliberately non-informative: QC must not use this for order.
    dataset.Rows, dataset.Columns = pixels_yx.shape
    dataset.ImagePositionPatient = [float(value) for value in position_lps]
    dataset.ImageOrientationPatient = [float(value) for value in orientation]
    dataset.PixelSpacing = [float(row_spacing), float(column_spacing)]
    dataset.SliceThickness = float(slice_thickness)
    dataset.SpacingBetweenSlices = float(slice_thickness)
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = dataset.BitsStored = dataset.HighBit = 16
    dataset.PixelRepresentation = 1
    dataset.RescaleIntercept = 0
    dataset.RescaleSlope = 1
    dataset.PixelData = np.rint(np.clip(pixels_yx, -32768, 32767)).astype("<i2").tobytes()
    dataset.is_little_endian = True
    dataset.is_implicit_VR = False
    dataset.save_as(str(path), write_like_original=False)
