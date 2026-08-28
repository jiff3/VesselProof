"""Reproduce VesselProof's deterministic synthetic study on a local CPU.

The default run creates only compact CSV, JSON, and figure outputs below the
chosen directory.  It generates one phantom volume at a time and is resumable:
rerunning with the same output directory skips completed perturbation rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vesselproof.experiments import (
    PerturbationExperimentConfig,
    SyntheticSensitivityConfig,
    run_perturbation_experiment,
    run_synthetic_sensitivity_experiment,
)
from vesselproof.phantoms import PhantomConfig, save_phantom
from vesselproof.resampling import ObliquityExperimentConfig, run_obliquity_experiment
from vesselproof.statistics import StatisticsConfig, run_statistical_analysis
from vesselproof.vessels import VesselPipelineConfig, run_vessel_pipeline


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def run_complete(output_root: Path) -> None:
    """Run the configured synthetic orientation, perturbation, and statistics study."""
    output_root.mkdir(parents=True, exist_ok=True)
    run_obliquity_experiment(output_root / "obliquity", ObliquityExperimentConfig())
    sensitivity = SyntheticSensitivityConfig(
        phantom_config=str(REPOSITORY_ROOT / "configs" / "phantoms.yaml"),
    )
    run_synthetic_sensitivity_experiment(output_root / "sensitivity", sensitivity)
    run_statistical_analysis(
        StatisticsConfig(
            synthetic_perturbations_csv=str(output_root / "sensitivity" / "perturbation_measurements.csv"),
            synthetic_obliquity_csv=str(output_root / "obliquity" / "obliquity_measurements.csv"),
            synthetic_obliquity_summary_json=str(output_root / "obliquity" / "obliquity_summary.json"),
            real_cohort_dir=str(output_root / "no_cta_cohort"),
            output_dir=str(output_root / "statistics"),
            report_path=str(output_root / "report.md"),
        )
    )


def run_smoke(output_root: Path) -> None:
    """Exercise generation, geometry, centreline, and perturbation on one small phantom."""
    output_root.mkdir(parents=True, exist_ok=True)
    files = save_phantom(
        output_root / "phantom",
        PhantomConfig(
            name="smoke_straight",
            dimensions_zyx=(40, 40, 40),
            spacing_zyx_mm=(0.8, 0.8, 0.8),
            diameter_mm=6.0,
            length_mm=22.0,
            noise_std_hu=0.0,
            partial_volume_blur_mm=0.0,
            seed=20260827,
        ),
    )
    geometry = run_vessel_pipeline(
        files["image"],
        files["mask"],
        output_root / "geometry",
        VesselPipelineConfig(render_figure=False, export_mesh=False, save_cropped_volumes=False),
        files["ground_truth"],
    )
    points = geometry["centerline"]["points_mm"]
    import nibabel as nib
    import numpy as np

    image = nib.load(files["image"])
    mask = nib.load(files["mask"])
    run_perturbation_experiment(
        np.asanyarray(image.dataobj),
        np.asanyarray(mask.dataobj) > 0,
        image.affine,
        np.asarray(points, dtype=float),
        output_root / "perturbations",
        PerturbationExperimentConfig(
            centerline_fractions=(0.5,),
            plane_angle_degrees=(2.0,),
            centerline_position_offsets_mm=(1.0,),
            segmentation_offsets_mm=(-1.0, 0.0, 1.0),
            through_plane_mm=(1.0,),
            image_interpolation_methods=("linear",),
            in_plane_spacing_mm=0.4,
            field_of_view_mm=20.0,
            seed=20260827,
        ),
        case_id="smoke_straight",
        metadata={"case_indicator": "synthetic"},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce the VesselProof synthetic study.")
    parser.add_argument("--output-root", type=Path, default=Path("results") / "synthetic_study")
    parser.add_argument("--smoke", action="store_true", help="run a small end-to-end geometry and perturbation check")
    args = parser.parse_args()
    if args.smoke:
        run_smoke(args.output_root)
        print(f"synthetic smoke workflow complete: {args.output_root}")
    else:
        run_complete(args.output_root)
        print(f"complete synthetic study reproduced: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
