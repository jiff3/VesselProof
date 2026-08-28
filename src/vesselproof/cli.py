"""Configuration-driven command line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from .cohort import AortaSegCohortConfig, run_aortaseg_cohort
from .dicom import inspect_dicom_directory
from .experiments import (
    PerturbationExperimentConfig,
    SyntheticSensitivityConfig,
    run_perturbation_experiment,
    run_synthetic_sensitivity_experiment,
)
from .geometry import inspect_nifti, report_has_errors, write_report
from .phantoms import PhantomConfig, save_phantom, validate_phantom
from .resampling import ObliquityExperimentConfig, ReformatConfig, run_centerline_reformat, run_obliquity_experiment
from .statistics import StatisticsConfig, run_statistical_analysis
from .vessels import VesselPipelineConfig, run_vessel_pipeline


def _load_configs(path: str | Path) -> list[PhantomConfig]:
    content = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = content.get("phantoms", content if isinstance(content, list) else [])
    if not isinstance(entries, list):
        raise ValueError("YAML must contain a 'phantoms' list")
    return [PhantomConfig.from_mapping(entry) for entry in entries]


def _generate(args: argparse.Namespace) -> int:
    configs = _load_configs(args.config)
    if args.name:
        configs = [config for config in configs if config.name == args.name]
    if not configs:
        raise ValueError("No phantom configuration selected")
    for config in configs:
        paths = save_phantom(args.output_dir, config)
        print(f"generated {config.name}: {paths['image']}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    report = validate_phantom(args.output_dir, args.name)
    if report["valid"]:
        print(f"valid {report['name']}: shape_xyz={tuple(report['shape_xyz'])}, vessel_voxels={report['vessel_voxels']}")
        return 0
    print("invalid " + report["name"] + ": " + "; ".join(report["errors"]), file=sys.stderr)
    return 1


def _inspect_nifti(args: argparse.Namespace) -> int:
    report = inspect_nifti(args.image, args.mask, strict=False)
    report["mode"] = "strict" if args.strict else "permissive"
    if args.report:
        write_report(report, args.report)
    print(f"{report['status']} NIfTI QC: {args.image} ({len(report['issues'])} issue(s))")
    return 1 if args.strict and report_has_errors(report) else 0


def _inspect_dicom(args: argparse.Namespace) -> int:
    report = inspect_dicom_directory(args.directory, series_uid=args.series_uid, strict=False)
    report["mode"] = "strict" if args.strict else "permissive"
    if args.report:
        write_report(report, args.report)
    print(f"{report['status']} DICOM QC: {args.directory} ({len(report['issues'])} issue(s))")
    return 1 if args.strict and report_has_errors(report) else 0


def _load_vessel_config(path: str | Path | None) -> VesselPipelineConfig:
    if path is None:
        return VesselPipelineConfig()
    content = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    values = content.get("vessel_pipeline", content)
    if not isinstance(values, dict):
        raise ValueError("Vessel configuration must be a mapping or contain a 'vessel_pipeline' mapping")
    return VesselPipelineConfig.from_mapping(values)


def _analyze_vessel(args: argparse.Namespace) -> int:
    config = _load_vessel_config(args.config)
    if args.mesh_format:
        config.mesh_format = args.mesh_format
    if args.resample_step_mm is not None:
        config.centerline_resample_mm = args.resample_step_mm
    result = run_vessel_pipeline(args.image, args.mask, args.output_dir, config, args.ground_truth)
    metrics = result["metrics"]
    print(f"vessel analysis complete: volume={metrics['physical_mask_volume_mm3']:.3f} mm3, area={metrics['mesh_surface_area_mm2']:.3f} mm2, length={metrics['approximate_vessel_length_mm']}")
    if "phantom_validation" in result:
        validation = result["phantom_validation"]
        print(f"centreline validation: p95={validation.get('p95_distance_mm')} mm, length_error={validation.get('recovered_length_error_mm')} mm")
    return 0 if result["centerline_qc"]["trustworthy"] or not args.require_trustworthy else 1


def _load_reformat_config(path: str | Path | None) -> ReformatConfig:
    if path is None:
        return ReformatConfig()
    content = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    values = content.get("reformat", content)
    if not isinstance(values, dict):
        raise ValueError("Reformat configuration must be a mapping or contain a 'reformat' mapping")
    return ReformatConfig.from_mapping(values)


def _reformat_vessel(args: argparse.Namespace) -> int:
    centerline_file = json.loads(Path(args.centerline_metrics).read_text(encoding="utf-8"))
    points = centerline_file.get("centerline", {}).get("points_mm", [])
    if len(points) < 2:
        raise ValueError("Centreline metrics file does not contain a usable centreline")
    import nibabel as nib
    import numpy as np

    image, mask = nib.load(args.image), nib.load(args.mask)
    result = run_centerline_reformat(np.asanyarray(image.dataobj), np.asanyarray(mask.dataobj) > 0, image.affine, np.asarray(points, float), args.output_dir, _load_reformat_config(args.config))
    print(f"reformat complete: {len(result['report']['measurements'])} centreline cross sections")
    return 0


def _obliquity_experiment(args: argparse.Namespace) -> int:
    if args.config:
        content = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        values = content.get("obliquity_experiment", content)
        if not isinstance(values, dict):
            raise ValueError("Experiment configuration must be a mapping")
        values = dict(values)
        for key in ("angles_deg", "diameters_mm", "dimensions_zyx"):
            if key in values:
                values[key] = tuple(values[key])
        if "spacings_zyx_mm" in values:
            values["spacings_zyx_mm"] = tuple(tuple(item) for item in values["spacings_zyx_mm"])
        config = ObliquityExperimentConfig(**values)
    else:
        config = ObliquityExperimentConfig()
    result = run_obliquity_experiment(args.output_dir, config)
    print(f"obliquity experiment complete: {len(result['measurements'])} measurements")
    return 0


def _load_perturbation_config(path: str | Path | None, *, synthetic: bool = False) -> PerturbationExperimentConfig:
    if path is None:
        return SyntheticSensitivityConfig() if synthetic else PerturbationExperimentConfig()
    content = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    key = "synthetic_sensitivity_experiment" if synthetic else "perturbation_experiment"
    values = content.get(key, content)
    if not isinstance(values, dict):
        raise ValueError(f"{key} configuration must be a mapping")
    return (SyntheticSensitivityConfig if synthetic else PerturbationExperimentConfig).from_mapping(values)


def _perturbation_experiment(args: argparse.Namespace) -> int:
    centerline_file = json.loads(Path(args.centerline_metrics).read_text(encoding="utf-8"))
    points = centerline_file.get("centerline", {}).get("points_mm", [])
    if len(points) < 2:
        raise ValueError("Centreline metrics file does not contain a usable centreline")
    import nibabel as nib
    import numpy as np

    image, mask = nib.load(args.image), nib.load(args.mask)
    result = run_perturbation_experiment(
        np.asanyarray(image.dataobj), np.asanyarray(mask.dataobj) > 0, image.affine, np.asarray(points, float),
        args.output_dir, _load_perturbation_config(args.config), case_id=args.case_id,
        metadata={"case_indicator": args.case_indicator},
    )
    print(f"perturbation experiment complete: {result['rows_total']} rows ({result['rows_written_this_run']} newly written)")
    return 0


def _synthetic_sensitivity_experiment(args: argparse.Namespace) -> int:
    result = run_synthetic_sensitivity_experiment(args.output_dir, _load_perturbation_config(args.config, synthetic=True))
    print(f"synthetic sensitivity experiment complete: {result['rows_total']} rows ({result['rows_written_this_run']} newly written)")
    return 0


def _aortaseg_cohort(args: argparse.Namespace) -> int:
    if args.config:
        content = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        values = content.get("aortaseg_cohort", content)
        if not isinstance(values, dict):
            raise ValueError("AortaSeg cohort configuration must be a mapping")
        config = AortaSegCohortConfig.from_mapping(values)
    else:
        config = AortaSegCohortConfig()
    result = run_aortaseg_cohort(args.output_dir, config, dataset_root=args.dataset_root)
    print(f"AortaSeg cohort complete: selected={result['selected_cases']}, processed={result['processed_cases']}, excluded={result['excluded_cases']}")
    return 0


def _statistics_run(args: argparse.Namespace) -> int:
    if args.config:
        content = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        values = content.get("statistics", content)
        if not isinstance(values, dict):
            raise ValueError("Statistics configuration must be a mapping")
        config = StatisticsConfig.from_mapping(values)
    else:
        config = StatisticsConfig()
    result = run_statistical_analysis(config)
    print(f"statistical analysis complete: synthetic rows={result['inputs']['synthetic_perturbation_rows']}, CTA rows={result['inputs']['real_cta_perturbation_rows']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vesselproof",
        description="VesselProof: physical-space reproducibility research for 3D vascular measurements.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    phantom = commands.add_parser("phantom", help="generate or validate phantom volumes")
    subcommands = phantom.add_subparsers(dest="phantom_command", required=True)
    generate = subcommands.add_parser("generate", help="generate one or more configured phantoms")
    generate.add_argument("--config", required=True, help="YAML configuration path")
    generate.add_argument("--output-dir", required=True, help="directory for NIfTI and JSON outputs")
    generate.add_argument("--name", help="optional configured phantom name")
    generate.set_defaults(func=_generate)
    validate = subcommands.add_parser("validate", help="validate saved NIfTI files and ground truth")
    validate.add_argument("--output-dir", required=True)
    validate.add_argument("--name", required=True)
    validate.set_defaults(func=_validate)
    inspect = commands.add_parser("inspect", help="inspect medical-image physical geometry and write QC reports")
    inspect_commands = inspect.add_subparsers(dest="inspect_command", required=True)
    nifti = inspect_commands.add_parser("nifti", help="inspect NIfTI image and optional mask")
    nifti.add_argument("--image", required=True)
    nifti.add_argument("--mask")
    nifti.add_argument("--report", help="optional JSON report path")
    nifti.add_argument("--strict", action="store_true", help="return nonzero when QC contains unsafe errors")
    nifti.set_defaults(func=_inspect_nifti)
    dicom = inspect_commands.add_parser("dicom", help="inspect conventional CT DICOM series")
    dicom.add_argument("--directory", required=True)
    dicom.add_argument("--series-uid", help="required to select one series from a mixed directory")
    dicom.add_argument("--report", help="optional JSON report path")
    dicom.add_argument("--strict", action="store_true", help="return nonzero when QC contains unsafe errors")
    dicom.set_defaults(func=_inspect_dicom)
    vessel = commands.add_parser("vessel", help="physical-space vessel geometry and centreline analysis")
    vessel_commands = vessel.add_subparsers(dest="vessel_command", required=True)
    analyze = vessel_commands.add_parser("analyze", help="clean a vessel mask, export mesh, and recover a centreline")
    analyze.add_argument("--image", required=True, help="CT NIfTI volume")
    analyze.add_argument("--mask", required=True, help="binary vessel-mask NIfTI")
    analyze.add_argument("--output-dir", required=True)
    analyze.add_argument("--config", help="YAML vessel-pipeline configuration")
    analyze.add_argument("--ground-truth", help="optional phantom ground-truth JSON for validation")
    analyze.add_argument("--mesh-format", choices=("ply", "stl"))
    analyze.add_argument("--resample-step-mm", type=float)
    analyze.add_argument("--require-trustworthy", action="store_true", help="return nonzero if centreline QC is not trustworthy")
    analyze.set_defaults(func=_analyze_vessel)
    reformat = vessel_commands.add_parser("reformat", help="sample physical MPR, centreline cross sections, and CPR")
    reformat.add_argument("--image", required=True)
    reformat.add_argument("--mask", required=True)
    reformat.add_argument("--centerline-metrics", required=True, help="vessel_metrics.json containing smoothed centreline points")
    reformat.add_argument("--output-dir", required=True)
    reformat.add_argument("--config", help="YAML reformat configuration")
    reformat.set_defaults(func=_reformat_vessel)
    experiment = vessel_commands.add_parser("obliquity-experiment", help="compare axial and centreline-orthogonal measurements on phantoms")
    experiment.add_argument("--output-dir", required=True)
    experiment.add_argument("--config", help="YAML orientation-sweep configuration")
    experiment.set_defaults(func=_obliquity_experiment)
    perturbation = vessel_commands.add_parser("perturbation-experiment", help="rerun one measured vessel under deterministic physical perturbations")
    perturbation.add_argument("--image", required=True)
    perturbation.add_argument("--mask", required=True)
    perturbation.add_argument("--centerline-metrics", required=True, help="vessel_metrics.json containing smoothed centreline points")
    perturbation.add_argument("--output-dir", required=True)
    perturbation.add_argument("--config", help="YAML perturbation configuration")
    perturbation.add_argument("--case-id", default="case")
    perturbation.add_argument("--case-indicator", choices=("phantom", "patient", "synthetic"), default="patient")
    perturbation.set_defaults(func=_perturbation_experiment)
    sensitivity = vessel_commands.add_parser("synthetic-sensitivity-experiment", help="run the full perturbation study on generated phantoms")
    sensitivity.add_argument("--output-dir", required=True)
    sensitivity.add_argument("--config", help="YAML synthetic sensitivity configuration")
    sensitivity.set_defaults(func=_synthetic_sensitivity_experiment)
    cohort = commands.add_parser("cohort", help="discover and process external public NIfTI cohorts")
    cohort_commands = cohort.add_subparsers(dest="cohort_command", required=True)
    aortaseg = cohort_commands.add_parser("aortaseg60", help="run the bounded AortaSeg-60 CTA/mask cohort")
    aortaseg.add_argument("--dataset-root", help="external root containing manually extracted AortaSeg-60 NIfTI files")
    aortaseg.add_argument("--config", help="YAML cohort configuration")
    aortaseg.add_argument("--output-dir", required=True)
    aortaseg.set_defaults(func=_aortaseg_cohort)
    statistics_command = commands.add_parser("statistics", help="cluster-aware analysis of generated experiment outputs")
    statistics_subcommands = statistics_command.add_subparsers(dest="statistics_command", required=True)
    statistics_run = statistics_subcommands.add_parser("run", help="write tables, figures, summary JSON, and report")
    statistics_run.add_argument("--config", help="YAML statistics configuration")
    statistics_run.set_defaults(func=_statistics_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
