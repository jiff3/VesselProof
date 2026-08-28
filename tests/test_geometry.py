import shutil

import nibabel as nib
import numpy as np
import pytest

from vesselproof.dicom import inspect_dicom_directory, write_synthetic_dicom_series
from vesselproof.geometry import GeometryValidationError, inspect_nifti, physical_to_voxel, voxel_to_physical
from vesselproof.phantoms import PhantomConfig, save_phantom


def _source_nifti(tmp_path):
    return save_phantom(
        tmp_path,
        PhantomConfig(name="source", dimensions_zyx=(12, 16, 20), spacing_zyx_mm=(1.5, 1.2, 0.7), diameter_mm=5.0, noise_std_hu=0),
    )["image"]


def _error_codes(report):
    return {issue["code"] for issue in report["issues"] if issue["severity"] == "error"}


def test_voxel_physical_round_trip_with_anisotropic_rotated_affine():
    angle = np.deg2rad(31.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([0.7, 1.4, 2.6])
    affine[:3, 3] = [13.2, -7.5, 40.1]
    voxels = np.array([[0.0, 0.0, 0.0], [3.25, 7.5, 1.75], [19.0, 4.0, 11.0]])
    physical = voxel_to_physical(voxels, affine)
    assert np.allclose(physical_to_voxel(physical, affine), voxels, atol=1e-10)
    assert np.allclose(voxel_to_physical([0, 0, 0], affine), affine[:3, 3])


def test_nifti_qc_reports_physical_geometry_and_mask_agreement(tmp_path):
    paths = save_phantom(tmp_path, PhantomConfig(name="paired", dimensions_zyx=(12, 16, 20), spacing_zyx_mm=(1.5, 1.2, 0.7), diameter_mm=5.0, noise_std_hu=0))
    report = inspect_nifti(paths["image"], paths["mask"])
    assert report["status"] == "ok"
    assert report["volume"]["shape_ijk"] == [20, 16, 12]
    assert report["volume"]["geometry"]["spacing_mm"] == pytest.approx([0.7, 1.2, 1.5])
    assert report["volume"]["geometry"]["orientation"] == ["R", "A", "S"]
    assert report["image_mask_geometry_agreement"]["affine_match"]


def test_nifti_strict_rejects_mask_geometry_mismatch(tmp_path):
    paths = save_phantom(tmp_path, PhantomConfig(name="bad_pair", dimensions_zyx=(12, 16, 20), diameter_mm=5.0, noise_std_hu=0))
    mask = nib.load(paths["mask"])
    shifted = mask.affine.copy()
    shifted[0, 3] = 1.0
    nib.save(nib.Nifti1Image(np.asanyarray(mask.dataobj), shifted), paths["mask"])
    report = inspect_nifti(paths["image"], paths["mask"])
    assert "MASK_AFFINE_MISMATCH" in _error_codes(report)
    with pytest.raises(GeometryValidationError):
        inspect_nifti(paths["image"], paths["mask"], strict=True)


@pytest.mark.parametrize("variant", ["valid", "shuffled", "reversed"])
def test_valid_dicom_file_orders_reconstruct_by_physical_position(tmp_path, variant):
    directory = write_synthetic_dicom_series(_source_nifti(tmp_path), tmp_path / variant, variant=variant)
    report = inspect_dicom_directory(directory, strict=True)
    assert report["status"] == "ok"
    projections = [entry["projection_mm"] for entry in report["series"]["slice_order"]]
    assert projections == sorted(projections)
    assert report["series"]["slice_count"] == 12
    assert report["series"]["physical_slice_spacing_mm"] == pytest.approx(1.5)


@pytest.mark.parametrize(
    "variant, expected_code",
    [
        ("duplicate", "DUPLICATE_SLICE_POSITION"),
        ("missing", "GAPPED_OR_MISSING_SLICES"),
        ("inconsistent_orientation", "INCONSISTENT_ORIENTATION"),
        ("nonuniform_spacing", "NONUNIFORM_SLICE_SPACING"),
    ],
)
def test_invalid_dicom_fixtures_emit_expected_qc_errors(tmp_path, variant, expected_code):
    directory = write_synthetic_dicom_series(_source_nifti(tmp_path), tmp_path / variant, variant=variant)
    report = inspect_dicom_directory(directory)
    assert expected_code in _error_codes(report)
    with pytest.raises(GeometryValidationError):
        inspect_dicom_directory(directory, strict=True)


def test_dicom_duplicate_sop_and_mixed_series_are_detected(tmp_path):
    source = _source_nifti(tmp_path)
    duplicate_directory = write_synthetic_dicom_series(source, tmp_path / "duplicate_sop")
    shutil.copyfile(duplicate_directory / "slice_0000.dcm", duplicate_directory / "same_sop.dcm")
    assert "DUPLICATE_SOP_INSTANCE_UID" in _error_codes(inspect_dicom_directory(duplicate_directory))
    mixed_root = tmp_path / "mixed"
    write_synthetic_dicom_series(source, mixed_root / "one")
    write_synthetic_dicom_series(source, mixed_root / "two")
    assert "MIXED_SERIES" in _error_codes(inspect_dicom_directory(mixed_root))
