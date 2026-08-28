import csv

import numpy as np
import pytest

from vesselproof.experiments import (
    PerturbationExperimentConfig,
    physically_offset_mask,
    run_perturbation_experiment,
)
from vesselproof.phantoms import PhantomConfig, generate_phantom
from vesselproof.resampling import ReformatConfig, centerline_geometry, measure_mask_cross_section, sample_centerline_section


def _case():
    config = PhantomConfig(
        name="experiment_test", phantom_type="tilted_cylinder", dimensions_zyx=(52, 52, 52),
        spacing_zyx_mm=(0.6, 0.6, 0.6), diameter_mm=8.0, length_mm=24.0, angle_deg=35.0,
        noise_std_hu=0, partial_volume_blur_mm=0, centerline_samples=101, seed=123,
    )
    image, mask, truth = generate_phantom(config)
    return image.transpose(2, 1, 0), mask.transpose(2, 1, 0), np.asarray(truth["affine_xyz_mm"]), np.asarray(truth["centerline_xyz_mm"])


def _settings():
    return PerturbationExperimentConfig(
        centerline_fractions=(0.5,), plane_angle_degrees=(2.0,), centerline_position_offsets_mm=(1.0,),
        segmentation_offsets_mm=(-1.0, 0.0, 1.0), through_plane_mm=(1.0,),
        image_interpolation_methods=("linear", "bspline"), in_plane_spacing_mm=0.3, field_of_view_mm=22.0, seed=7,
    )


def _rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_zero_perturbation_matches_baseline_and_result_units(tmp_path):
    image, mask, affine, centerline = _case()
    result = run_perturbation_experiment(image, mask, affine, centerline, tmp_path, _settings(), case_id="known")
    rows = _rows(tmp_path / "perturbation_measurements.csv")
    baseline = next(row for row in rows if row["perturbation_type"] == "baseline")
    zero_boundary = next(row for row in rows if row["perturbation_type"] == "segmentation_boundary_offset" and float(row["perturbation_magnitude"]) == 0)
    assert float(zero_boundary["measured_diameter_mm"]) == pytest.approx(float(baseline["measured_diameter_mm"]))
    assert float(zero_boundary["measured_area_mm2"]) == pytest.approx(float(baseline["measured_area_mm2"]))
    assert float(zero_boundary["absolute_diameter_difference_mm"]) == pytest.approx(0.0)
    assert "_mm" in " ".join(rows[0].keys()) and "_mm2" in " ".join(rows[0].keys())
    assert result["rows_total"] == len(rows)


def test_identical_seed_configuration_is_deterministic_and_resume_is_incremental(tmp_path):
    image, mask, affine, centerline = _case()
    first = run_perturbation_experiment(image, mask, affine, centerline, tmp_path / "first", _settings(), case_id="known")
    second = run_perturbation_experiment(image, mask, affine, centerline, tmp_path / "second", _settings(), case_id="known")
    assert first["rows_total"] == second["rows_total"]
    first_rows, second_rows = _rows(tmp_path / "first" / "perturbation_measurements.csv"), _rows(tmp_path / "second" / "perturbation_measurements.csv")
    for left, right in zip(first_rows, second_rows):
        assert {key: value for key, value in left.items() if key not in ("experiment_id", "run_key")} == {key: value for key, value in right.items() if key not in ("experiment_id", "run_key")}
    resumed = run_perturbation_experiment(image, mask, affine, centerline, tmp_path / "first", _settings(), case_id="known")
    assert resumed["rows_written_this_run"] == 0
    assert resumed["rows_total"] == first["rows_total"]


def test_physical_boundary_offsets_have_sensible_monotonic_effect_on_straight_tube():
    image, mask, affine, centerline = _case()
    frames = centerline_geometry(centerline)
    index = len(centerline) // 2
    sampling = ReformatConfig(in_plane_spacing_mm=0.25, field_of_view_mm=24.0)
    values = []
    for offset in (-1.0, 0.0, 1.0, 2.0):
        changed = physically_offset_mask(mask, affine, offset)
        section = sample_centerline_section(image, changed, affine, centerline[index], frames["tangent_xyz"][index], frames["normal_u_xyz"][index], sampling)
        values.append(measure_mask_cross_section(section, frames["tangent_xyz"][index], 0.0, 0.0)["cross_sectional_area_mm2"])
    assert values == sorted(values)
    assert values[-1] > values[1] > values[0]
