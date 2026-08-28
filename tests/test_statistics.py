import csv
import json

from vesselproof.statistics import StatisticsConfig, run_statistical_analysis


FIELDS = (
    "case_id", "centerline_sample_index", "qc_status", "perturbation_type", "perturbation_direction",
    "measurement_plane", "perturbation_magnitude", "perturbation_unit", "percent_diameter_difference",
    "percent_area_difference", "measured_diameter_mm", "measured_area_mm2", "local_curvature_mm_inv",
    "vessel_diameter_mm", "configured_tortuosity_amplitude_mm",
)


def _rows():
    rows = []
    for case, diameter in (("one", 8.0), ("two", 10.0)):
        common = {"case_id": case, "centerline_sample_index": "0", "qc_status": "ok", "local_curvature_mm_inv": "0.02", "vessel_diameter_mm": str(diameter), "configured_tortuosity_amplitude_mm": "3"}
        rows.extend([
            {**common, "perturbation_type": "measurement_plane", "perturbation_direction": "world_z_axial", "measurement_plane": "axial", "perturbation_magnitude": "0", "perturbation_unit": "degrees", "percent_diameter_difference": "10", "percent_area_difference": "20", "measured_diameter_mm": str(diameter + 1), "measured_area_mm2": "60"},
            {**common, "perturbation_type": "measurement_plane", "perturbation_direction": "centerline_orthogonal", "measurement_plane": "orthogonal", "perturbation_magnitude": "0", "perturbation_unit": "degrees", "percent_diameter_difference": "0", "percent_area_difference": "0", "measured_diameter_mm": str(diameter), "measured_area_mm2": "50"},
            {**common, "perturbation_type": "plane_angle_error", "perturbation_direction": "normal_u_positive", "measurement_plane": "oblique", "perturbation_magnitude": "5", "perturbation_unit": "degrees", "percent_diameter_difference": "3", "percent_area_difference": "6", "measured_diameter_mm": str(diameter), "measured_area_mm2": "50"},
            {**common, "perturbation_type": "centerline_position_error", "perturbation_direction": "distal", "measurement_plane": "orthogonal", "perturbation_magnitude": "1", "perturbation_unit": "mm", "percent_diameter_difference": "2", "percent_area_difference": "4", "measured_diameter_mm": str(diameter), "measured_area_mm2": "50"},
            {**common, "perturbation_type": "segmentation_boundary_offset", "perturbation_direction": "outward_positive", "measurement_plane": "orthogonal", "perturbation_magnitude": "1", "perturbation_unit": "mm", "percent_diameter_difference": "15", "percent_area_difference": "30", "measured_diameter_mm": str(diameter), "measured_area_mm2": "50"},
            {**common, "perturbation_type": "through_plane_resolution", "perturbation_direction": "source_k", "measurement_plane": "orthogonal", "perturbation_magnitude": "3", "perturbation_unit": "mm", "percent_diameter_difference": "1", "percent_area_difference": "2", "measured_diameter_mm": str(diameter), "measured_area_mm2": "50"},
        ])
    return rows


def _write_rows(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(_rows())


def test_statistics_writes_clustered_tables_report_and_real_branch(tmp_path):
    synthetic = tmp_path / "synthetic.csv"
    _write_rows(synthetic)
    obliquity = tmp_path / "obliquity.json"
    obliquity.write_text(json.dumps({"measurements": [
        {"angle_deg": angle, "diameter_true_mm": diameter, "spacing_zyx_mm": [1, 1, 1], "axial_diameter_mm": diameter * (1 + angle / 100), "orthogonal_diameter_mm": diameter}
        for diameter in (5, 8) for angle in (0, 30, 60)
    ]}), encoding="utf-8")
    cohort = tmp_path / "cohort"
    (cohort / "cases" / "cta_one" / "perturbations").mkdir(parents=True)
    _write_rows(cohort / "cases" / "cta_one" / "perturbations" / "perturbation_measurements.csv")
    (cohort / "cohort_manifest.csv").write_text("case_id,processing_status,exclusion_reason\ncta_one,processed,\n", encoding="utf-8")
    output = tmp_path / "results"
    report = tmp_path / "report.md"
    result = run_statistical_analysis(StatisticsConfig(
        synthetic_perturbations_csv=str(synthetic), synthetic_obliquity_csv=str(tmp_path / "unused.csv"),
        synthetic_obliquity_summary_json=str(obliquity), real_cohort_dir=str(cohort), output_dir=str(output), report_path=str(report),
        bootstrap_replicates=100, seed=2,
    ))
    assert result["real_cta"]["status"]["availability"] == "available"
    assert (output / "summary.json").exists()
    assert (output / "tables" / "synthetic_axial_orthogonal_statistics.csv").exists()
    assert (output / "tables" / "real_cta_axial_orthogonal_statistics.csv").exists()
    assert (output / "figures" / "synthetic_axial_orthogonal_bland_altman.png").exists()
    assert report.exists()
