"""Lightweight end-to-end test of the public command-line workflow."""

from __future__ import annotations

import csv

import yaml

from vesselproof.cli import main


def test_cli_synthetic_geometry_and_perturbation_workflow(tmp_path):
    phantom_config = {
        "phantoms": [{
            "name": "e2e_straight", "phantom_type": "straight_cylinder",
            "dimensions_zyx": [40, 40, 40], "spacing_zyx_mm": [0.8, 0.8, 0.8],
            "diameter_mm": 6.0, "length_mm": 22.0, "noise_std_hu": 0.0,
            "partial_volume_blur_mm": 0.0, "seed": 123,
        }],
    }
    vessel_config = {"vessel_pipeline": {"render_figure": False, "export_mesh": False, "save_cropped_volumes": False}}
    perturbation_config = {"perturbation_experiment": {
        "centerline_fractions": [0.5], "plane_angle_degrees": [2.0],
        "centerline_position_offsets_mm": [1.0], "segmentation_offsets_mm": [-1.0, 0.0, 1.0],
        "through_plane_mm": [1.0], "image_interpolation_methods": ["linear"],
        "in_plane_spacing_mm": 0.4, "field_of_view_mm": 20.0, "seed": 123,
    }}
    phantom_yaml = tmp_path / "phantoms.yaml"
    vessel_yaml = tmp_path / "vessel.yaml"
    perturbation_yaml = tmp_path / "perturbation.yaml"
    for path, contents in ((phantom_yaml, phantom_config), (vessel_yaml, vessel_config), (perturbation_yaml, perturbation_config)):
        path.write_text(yaml.safe_dump(contents), encoding="utf-8")

    inputs, geometry, perturbations = tmp_path / "inputs", tmp_path / "geometry", tmp_path / "perturbations"
    assert main(["phantom", "generate", "--config", str(phantom_yaml), "--output-dir", str(inputs)]) == 0
    assert main([
        "vessel", "analyze", "--image", str(inputs / "e2e_straight_image.nii.gz"),
        "--mask", str(inputs / "e2e_straight_mask.nii.gz"), "--ground-truth", str(inputs / "e2e_straight_ground_truth.json"),
        "--config", str(vessel_yaml), "--output-dir", str(geometry), "--require-trustworthy",
    ]) == 0
    assert main([
        "vessel", "perturbation-experiment", "--image", str(inputs / "e2e_straight_image.nii.gz"),
        "--mask", str(inputs / "e2e_straight_mask.nii.gz"), "--centerline-metrics", str(geometry / "vessel_metrics.json"),
        "--config", str(perturbation_yaml), "--output-dir", str(perturbations), "--case-id", "e2e_straight", "--case-indicator", "synthetic",
    ]) == 0
    with (perturbations / "perturbation_measurements.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 14
    assert {row["qc_status"] for row in rows} == {"ok"}
