"""Public NIfTI cohort discovery, QC, and one-case-at-a-time processing.

Raw imaging stays in a user-provided data root.  This module writes only CSV/
JSON summaries and QC figures under the requested results directory.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from .experiments import PerturbationExperimentConfig, run_perturbation_experiment
from .geometry import affine_geometry, inspect_nifti
from .resampling import ReformatConfig, centerline_geometry, sample_centerline_section
from .vessels import VesselPipelineConfig, run_vessel_pipeline


MANIFEST_FIELDS = (
    "case_id", "image_path", "mask_path", "volume_dimensions_ijk", "spacing_x_mm", "spacing_y_mm", "spacing_z_mm",
    "mask_volume_mm3", "qc_status", "exclusion_reason", "qc_issue_codes", "processing_status", "processing_reason",
    "mesh_surface_area_mm2", "centerline_length_mm", "centerline_qc_flags",
)


@dataclass
class AortaSegCohortConfig:
    """A bounded default experiment for public paired CTA/mask data."""

    dataset_root: str = "data/aortaseg-60"
    max_cases: int | None = 30
    min_mask_volume_mm3: float = 1000.0
    central_centerline_fractions: tuple[float, ...] = (0.2, 0.5, 0.8)
    cross_section_spacing_mm: float = 0.6
    cross_section_fov_mm: float = 80.0
    vessel_pipeline: dict[str, Any] = field(default_factory=lambda: {
        "min_component_volume_mm3": 1000.0, "keep_largest_component": True, "fill_holes": False,
        "closing_radius_mm": 0.0, "bounding_box_padding_mm": 8.0, "skeleton_spur_length_mm": 8.0,
        "centerline_resample_mm": 2.0, "spline_smoothing_mm": 1.0, "mesh_format": "ply",
        "figure_face_limit": 15000, "render_figure": True, "export_mesh": False, "save_cropped_volumes": False,
    })
    perturbation: dict[str, Any] = field(default_factory=lambda: {
        "centerline_fractions": (0.2, 0.5, 0.8), "plane_angle_degrees": (5.0, 10.0),
        "centerline_position_offsets_mm": (1.0, 2.0), "segmentation_offsets_mm": (-1.0, 0.0, 1.0),
        "through_plane_mm": (1.0, 3.0, 5.0), "image_interpolation_methods": ("linear",),
        "in_plane_spacing_mm": 0.6, "field_of_view_mm": 80.0, "seed": 20260827, "replicate": 0,
    })

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "AortaSegCohortConfig":
        values = dict(mapping)
        for key in ("central_centerline_fractions",):
            if key in values:
                values[key] = tuple(values[key])
        for nested in ("vessel_pipeline", "perturbation"):
            if nested in values:
                values[nested] = dict(values[nested])
        return cls(**values)

    def validate(self) -> None:
        if self.max_cases is not None and self.max_cases <= 0:
            raise ValueError("max_cases must be positive or null for the complete cohort")
        if self.min_mask_volume_mm3 <= 0 or self.cross_section_spacing_mm <= 0 or self.cross_section_fov_mm <= 0:
            raise ValueError("mask-volume threshold and cross-section sampling dimensions must be positive")
        if not self.central_centerline_fractions or any(value <= 0 or value >= 1 for value in self.central_centerline_fractions):
            raise ValueError("central_centerline_fractions must lie strictly inside (0, 1)")


def resolve_dataset_root(value: str) -> Path:
    """Expand environment variables without inventing a download location."""
    expanded = os.path.expandvars(value)
    if expanded.startswith("$") or expanded.startswith("%"):
        raise ValueError("dataset_root references an unset environment variable")
    return Path(expanded).expanduser()


def _nifti_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and (path.name.lower().endswith(".nii") or path.name.lower().endswith(".nii.gz")))


def _stem(path: Path) -> str:
    name = path.name.lower()
    return name[:-7] if name.endswith(".nii.gz") else path.stem.lower()


def _kind(path: Path) -> str:
    name = _stem(path)
    image_tokens = ("cta", "ct", "image", "volume", "scan")
    mask_tokens = ("mask", "seg", "label", "aorta")
    if any(re.search(rf"(^|[_\-.]){token}($|[_\-.])", name) for token in image_tokens):
        return "image"
    if any(re.search(rf"(^|[_\-.]){token}", name) for token in mask_tokens):
        return "mask"
    return "unknown"


def _pair_key(root: Path, path: Path) -> str:
    """Stable grouping key for conventional ``case_ct`` / ``case_aorta`` names."""
    try:
        parent = str(path.parent.relative_to(root)).lower()
    except ValueError:
        parent = str(path.parent).lower()
    parent_parts = [part for part in parent.replace("\\", "/").split("/") if part]
    if parent_parts and parent_parts[-1] in {"images", "image", "ct", "cta", "masks", "mask", "labels", "label", "segmentations", "segmentation"}:
        parent_parts.pop()
    parent = "/".join(parent_parts)
    name = _stem(path)
    tokens = [token for token in re.split(r"[_\-.\s]+", name) if token]
    ignored = {"ct", "cta", "image", "volume", "scan", "mask", "seg", "segmentation", "label", "aorta", "total", "segmentator"}
    kept = [token for token in tokens if token not in ignored]
    # Numeric identifiers are particularly useful when filenames use different
    # image/mask prefixes. Preserve other case tokens too.
    identifier = "_".join(kept) or name
    return f"{parent}/{identifier}"


def discover_nifti_pairs(root: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Discover image/mask pairs without assuming a particular archive layout.

    The first output contains unvalidated pairs; the second preserves unpaired
    or ambiguous files as explicit exclusions rather than silently ignoring
    them.  A dataset with nonstandard names can still be indexed by renaming
    only its exported copies or extending this conservative matcher.
    """
    dataset = Path(root)
    if not dataset.exists():
        return [], [{"case_id": "__dataset_root__", "image_path": "", "mask_path": "", "qc_status": "excluded", "exclusion_reason": f"DATASET_ROOT_MISSING: {dataset}"}]
    groups: dict[str, dict[str, list[Path]]] = {}
    parent_groups: dict[str, dict[str, list[Path]]] = {}
    unknown: list[Path] = []
    for path in _nifti_files(dataset):
        kind = _kind(path)
        if kind == "unknown":
            unknown.append(path)
            continue
        grouped = groups.setdefault(_pair_key(dataset, path), {"image": [], "mask": []})
        grouped[kind].append(path)
        grouped_parent = parent_groups.setdefault(str(path.parent.resolve()).lower(), {"image": [], "mask": []})
        grouped_parent[kind].append(path)
    pairs: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    consumed: set[Path] = set()
    # Common layout: one case directory containing e.g. ``CT.nii.gz`` and
    # ``aorta.nii.gz``. Pairing by basename alone cannot match that layout.
    for parent, grouped in sorted(parent_groups.items()):
        images, masks = grouped["image"], grouped["mask"]
        if len(images) == 1 and len(masks) == 1:
            case_id = _pair_key(dataset, images[0]).replace("/", "__")
            if case_id.endswith("__ct") or case_id.endswith("__cta"):
                case_id = str(Path(parent).name)
            pairs.append({"case_id": case_id, "image_path": images[0], "mask_path": masks[0]})
            consumed.update(images + masks)
    for key, grouped in sorted(groups.items()):
        images = [path for path in grouped["image"] if path not in consumed]
        masks = [path for path in grouped["mask"] if path not in consumed]
        if not images and not masks:
            continue
        if len(images) == 1 and len(masks) == 1:
            pairs.append({"case_id": key.replace("/", "__"), "image_path": images[0], "mask_path": masks[0]})
        else:
            reason = "UNPAIRED_OR_AMBIGUOUS_FILES"
            exclusions.append({"case_id": key.replace("/", "__"), "image_path": str(images[0]) if images else "", "mask_path": str(masks[0]) if masks else "", "qc_status": "excluded", "exclusion_reason": reason})
    for path in unknown:
        exclusions.append({"case_id": f"unknown__{_stem(path)}", "image_path": str(path), "mask_path": "", "qc_status": "excluded", "exclusion_reason": "UNRECOGNIZED_NIFTI_ROLE"})
    return pairs, exclusions


def _base_manifest_row(case_id: str, image_path: str | Path = "", mask_path: str | Path = "") -> dict[str, Any]:
    row = {key: "" for key in MANIFEST_FIELDS}
    row.update({"case_id": case_id, "image_path": str(image_path), "mask_path": str(mask_path)})
    return row


def validate_discovered_case(pair: Mapping[str, Any], min_mask_volume_mm3: float) -> dict[str, Any]:
    """Load one paired case, perform strict geometry QC, and calculate mask volume."""
    row = _base_manifest_row(str(pair["case_id"]), pair["image_path"], pair["mask_path"])
    try:
        report = inspect_nifti(pair["image_path"], pair["mask_path"], strict=False)
        issues = report.get("issues", [])
        row["qc_issue_codes"] = ";".join(str(issue.get("code", "")) for issue in issues)
        if report.get("status") != "ok":
            row.update({"qc_status": "excluded", "exclusion_reason": "GEOMETRY_QC_ERROR", "processing_status": "not_run"})
            return row
        image = nib.load(str(pair["image_path"]))
        mask = nib.load(str(pair["mask_path"]))
        geometry = affine_geometry(image.affine)
        mask_data = np.asanyarray(mask.dataobj) > 0
        volume = float(mask_data.sum() * abs(np.linalg.det(np.asarray(image.affine, float)[:3, :3])))
        row.update({
            "volume_dimensions_ijk": json.dumps(list(image.shape)), "spacing_x_mm": geometry["spacing_mm"][0],
            "spacing_y_mm": geometry["spacing_mm"][1], "spacing_z_mm": geometry["spacing_mm"][2], "mask_volume_mm3": volume,
        })
        if not mask_data.any():
            row.update({"qc_status": "excluded", "exclusion_reason": "EMPTY_MASK", "processing_status": "not_run"})
        elif volume < min_mask_volume_mm3:
            row.update({"qc_status": "excluded", "exclusion_reason": "MASK_VOLUME_BELOW_THRESHOLD", "processing_status": "not_run"})
        else:
            row.update({"qc_status": "eligible", "exclusion_reason": "", "processing_status": "pending"})
        return row
    except Exception as exc:  # Invalid third-party file: retain reason in cohort manifest.
        row.update({"qc_status": "excluded", "exclusion_reason": f"READ_OR_QC_FAILURE: {type(exc).__name__}: {exc}", "processing_status": "not_run"})
        return row


def build_cohort_manifest(root: str | Path, config: AortaSegCohortConfig) -> list[dict[str, Any]]:
    pairs, exclusions = discover_nifti_pairs(root)
    rows = [validate_discovered_case(pair, config.min_mask_volume_mm3) for pair in pairs]
    for excluded in exclusions:
        row = _base_manifest_row(str(excluded.get("case_id", "unknown")), excluded.get("image_path", ""), excluded.get("mask_path", ""))
        row.update(excluded)
        row.setdefault("processing_status", "not_run")
        rows.append(row)
    return sorted(rows, key=lambda row: str(row["case_id"]))


def _write_csv(rows: Iterable[Mapping[str, Any]], path: Path, fields: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _render_cross_sections(image: np.ndarray, mask: np.ndarray, affine: np.ndarray, centerline: np.ndarray,
                           fractions: tuple[float, ...], spacing_mm: float, fov_mm: float, output: Path) -> Path:
    """Render reproducible central-percentile orthogonal sections for QC."""
    frames = centerline_geometry(centerline)
    arc = frames["arc_length_mm"]
    sampling = ReformatConfig(in_plane_spacing_mm=spacing_mm, field_of_view_mm=fov_mm, image_interpolation_order=1, mask_interpolation_order=0)
    figure, axes = plt.subplots(1, len(fractions), figsize=(5.2 * len(fractions), 4.6), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for axis, fraction in zip(axes, fractions):
        index = int(np.argmin(np.abs(arc - arc[-1] * fraction)))
        section = sample_centerline_section(image, mask, affine, centerline[index], frames["tangent_xyz"][index], frames["normal_u_xyz"][index], sampling)
        extent = [section["u_axis_mm"][0], section["u_axis_mm"][-1], section["v_axis_mm"][0], section["v_axis_mm"][-1]]
        axis.imshow(section["image"], cmap="gray", origin="lower", extent=extent)
        if np.any(section["mask"]):
            axis.contour(section["mask"], levels=[0.5], colors="#c44e52", linewidths=1.3, extent=extent)
        axis.set_title(f"Orthogonal section\n{fraction * 100:.0f}% centreline")
        axis.set_xlabel("u (mm)"); axis.set_ylabel("v (mm)")
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def _cohort_effect_figure(case_rows: list[dict[str, Any]], output: Path) -> Path | None:
    entries = [(row["case_id"], row.get("perturbation_summary")) for row in case_rows if row.get("perturbation_summary")]
    if not entries:
        return None
    values: dict[str, list[float]] = {}
    for _, source in entries:
        path = Path(str(source)) / "perturbation_measurements.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("qc_status") != "ok" or row.get("perturbation_type") == "baseline":
                    continue
                try:
                    value = float(row["percent_diameter_difference"])
                except (TypeError, ValueError):
                    continue
                values.setdefault(row["perturbation_type"], []).append(value)
    if not values:
        return None
    labels = sorted(values)
    means = [float(np.mean(values[label])) for label in labels]
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    axis.bar([label.replace("_", " ") for label in labels], means, color="#4c72b0")
    axis.tick_params(axis="x", rotation=28); axis.set_ylabel("Mean absolute diameter difference (%)")
    axis.set_title("Public-cohort perturbation sensitivity")
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def run_aortaseg_cohort(output_dir: str | Path, config: AortaSegCohortConfig | None = None, *, dataset_root: str | None = None) -> dict[str, Any]:
    """Run discovery and a practical default cohort, preserving all exclusions."""
    settings = config or AortaSegCohortConfig()
    settings.validate()
    root = resolve_dataset_root(dataset_root or settings.dataset_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = build_cohort_manifest(root, settings)
    eligible = [row for row in rows if row["qc_status"] == "eligible"]
    selected = eligible if settings.max_cases is None else eligible[:settings.max_cases]
    selected_ids = {row["case_id"] for row in selected}
    for row in eligible:
        if row["case_id"] not in selected_ids:
            row.update({"processing_status": "not_selected", "processing_reason": "COHORT_LIMIT"})
    vessel_settings = VesselPipelineConfig.from_mapping(settings.vessel_pipeline)
    vessel_settings.save_cropped_volumes = False
    vessel_settings.export_mesh = False
    perturb_settings = PerturbationExperimentConfig.from_mapping(settings.perturbation)
    processed: list[dict[str, Any]] = []
    for row in selected:  # One volume/case remains live at a time.
        case_output = output / "cases" / str(row["case_id"])
        try:
            pipeline = run_vessel_pipeline(row["image_path"], row["mask_path"], case_output, vessel_settings)
            centerline_qc = pipeline["centerline_qc"]
            if not centerline_qc.get("trustworthy", False):
                row.update({"qc_status": "excluded", "exclusion_reason": "CENTERLINE_UNTRUSTWORTHY", "processing_status": "excluded_after_pipeline", "processing_reason": ";".join(centerline_qc.get("qc_flags", []))})
                continue
            working = pipeline.pop("working_data")
            centerline = np.asarray(pipeline["centerline"]["points_mm"], float)
            cross_sections = _render_cross_sections(working["image_ijk"], working["mask_ijk"], working["affine"], centerline,
                                                     settings.central_centerline_fractions, settings.cross_section_spacing_mm,
                                                     settings.cross_section_fov_mm, case_output / "selected_cross_sections.png")
            perturb_output = case_output / "perturbations"
            perturb = run_perturbation_experiment(
                working["image_ijk"], working["mask_ijk"], working["affine"], centerline, perturb_output, perturb_settings,
                case_id=str(row["case_id"]), metadata={"case_indicator": "public_real_cta"},
            )
            row.update({
                "processing_status": "processed", "processing_reason": "", "mesh_surface_area_mm2": pipeline["metrics"]["mesh_surface_area_mm2"],
                "centerline_length_mm": pipeline["metrics"]["approximate_vessel_length_mm"], "centerline_qc_flags": ";".join(centerline_qc.get("qc_flags", [])),
            })
            case_report = {
                "schema_version": 1, "case_id": row["case_id"], "input": {"image_path": row["image_path"], "mask_path": row["mask_path"]},
                "vessel_metrics": pipeline["outputs"]["metrics"], "vessel_qc_figure": pipeline["outputs"].get("figure"),
                "selected_cross_sections": str(cross_sections), "perturbation_summary": perturb["outputs"]["summary"],
            }
            (case_output / "case_summary.json").write_text(json.dumps(case_report, indent=2), encoding="utf-8")
            processed.append({"case_id": row["case_id"], "perturbation_summary": str(perturb_output), "case_summary": str(case_output / "case_summary.json")})
            del working
        except Exception as exc:  # Preserve real topological failures rather than hiding them.
            row.update({"qc_status": "excluded", "exclusion_reason": "PIPELINE_FAILURE", "processing_status": "failed", "processing_reason": f"{type(exc).__name__}: {exc}"})
    manifest_csv = output / "cohort_manifest.csv"
    _write_csv(rows, manifest_csv, MANIFEST_FIELDS)
    manifest_json = output / "cohort_manifest.json"
    manifest_json.write_text(json.dumps({"schema_version": 1, "dataset_root": str(root), "config": asdict(settings), "cases": rows}, indent=2), encoding="utf-8")
    effect_figure = _cohort_effect_figure(processed, output / "cohort_perturbation_effects.png")
    summary = {
        "schema_version": 1, "dataset_root": str(root), "configured_case_limit": settings.max_cases,
        "discovered_pairs": len([row for row in rows if row["image_path"] and row["mask_path"]]), "eligible_cases": len(eligible),
        "selected_cases": len(selected), "processed_cases": sum(row["processing_status"] == "processed" for row in rows),
        "excluded_cases": sum(row["qc_status"] == "excluded" for row in rows),
        "outputs": {"manifest_csv": str(manifest_csv), "manifest_json": str(manifest_json), "effect_figure": str(effect_figure) if effect_figure else ""},
    }
    summary_path = output / "cohort_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["outputs"]["summary"] = str(summary_path)
    return summary
