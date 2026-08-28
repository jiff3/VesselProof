from pathlib import Path

import nibabel as nib
import numpy as np

from vesselproof.cohort import AortaSegCohortConfig, discover_nifti_pairs, run_aortaseg_cohort
from vesselproof.phantoms import PhantomConfig, generate_phantom


def _write_case(root: Path):
    image, mask, truth = generate_phantom(PhantomConfig(
        name="cohort", phantom_type="straight_cylinder", dimensions_zyx=(56, 56, 56), spacing_zyx_mm=(0.7, 0.7, 0.7),
        diameter_mm=8.0, length_mm=25.0, noise_std_hu=0, partial_volume_blur_mm=0, centerline_samples=101,
    ))
    case = root / "case_001"
    case.mkdir(parents=True)
    affine = np.asarray(truth["affine_xyz_mm"])
    nib.save(nib.Nifti1Image(image.transpose(2, 1, 0), affine), case / "CT.nii.gz")
    nib.save(nib.Nifti1Image(mask.transpose(2, 1, 0).astype(np.uint8), affine), case / "aorta.nii.gz")


def _config(root: Path):
    return AortaSegCohortConfig(
        dataset_root=str(root), max_cases=1, min_mask_volume_mm3=50.0, central_centerline_fractions=(0.5,),
        cross_section_spacing_mm=0.5, cross_section_fov_mm=24.0,
        vessel_pipeline={
            "min_component_volume_mm3": 10.0, "keep_largest_component": True, "fill_holes": False,
            "closing_radius_mm": 0.0, "bounding_box_padding_mm": 3.0, "skeleton_spur_length_mm": 3.0,
            "centerline_resample_mm": 1.0, "spline_smoothing_mm": 0.25, "mesh_format": "ply",
            "figure_face_limit": 1000, "render_figure": True, "export_mesh": False, "save_cropped_volumes": False,
        },
        perturbation={
            "centerline_fractions": (0.5,), "plane_angle_degrees": (5.0,), "centerline_position_offsets_mm": (1.0,),
            "segmentation_offsets_mm": (0.0,), "through_plane_mm": (1.0,), "image_interpolation_methods": ("linear",),
            "in_plane_spacing_mm": 0.5, "field_of_view_mm": 24.0,
        },
    )


def test_case_folder_discovery_and_missing_root_manifest(tmp_path):
    _write_case(tmp_path / "dataset")
    pairs, exclusions = discover_nifti_pairs(tmp_path / "dataset")
    assert len(pairs) == 1
    assert not exclusions
    assert pairs[0]["image_path"].name == "CT.nii.gz"
    missing = run_aortaseg_cohort(tmp_path / "missing_out", _config(tmp_path / "does_not_exist"))
    assert missing["selected_cases"] == 0
    assert missing["excluded_cases"] == 1


def test_cohort_processes_one_case_without_persisting_cropped_volumes(tmp_path):
    root = tmp_path / "dataset"
    _write_case(root)
    output = tmp_path / "output"
    result = run_aortaseg_cohort(output, _config(root))
    assert result["processed_cases"] == 1
    case_dir = next((output / "cases").iterdir())
    assert (case_dir / "vessel_geometry_qc.png").exists()
    assert (case_dir / "selected_cross_sections.png").exists()
    assert (case_dir / "perturbations" / "perturbation_measurements.csv").exists()
    assert not (case_dir / "cropped_image.nii.gz").exists()
    assert not list(case_dir.glob("*.ply"))
