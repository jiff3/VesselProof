"""Cluster-aware statistical summaries for generated VesselProof outputs only."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


@dataclass
class StatisticsConfig:
    synthetic_perturbations_csv: str = "results/synthetic_sensitivity_experiment/perturbation_measurements.csv"
    synthetic_obliquity_csv: str = "results/obliquity_experiment/obliquity_measurements.csv"
    synthetic_obliquity_summary_json: str = "results/obliquity_experiment/obliquity_summary.json"
    real_cohort_dir: str = "results/aortaseg60_cohort"
    output_dir: str = "results"
    report_path: str = "docs/report.md"
    bootstrap_replicates: int = 2000
    confidence_level: float = 0.95
    seed: int = 20260827

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "StatisticsConfig":
        return cls(**dict(mapping))

    def validate(self) -> None:
        if self.bootstrap_replicates < 100:
            raise ValueError("bootstrap_replicates must be at least 100")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must lie strictly between 0 and 1")


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    target = Path(path)
    if not target.exists():
        return []
    with target.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_obliquity_rows(csv_path: str | Path, summary_path: str | Path) -> list[Mapping[str, Any]]:
    """Prefer the JSON because its generated records retain spacing metadata."""
    source = Path(summary_path)
    if source.exists():
        try:
            rows = json.loads(source.read_text(encoding="utf-8")).get("measurements", [])
            if isinstance(rows, list):
                return rows
        except (json.JSONDecodeError, OSError):
            pass
    return _read_csv(csv_path)


def _number(row: Mapping[str, Any], key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except (TypeError, ValueError):
        return np.nan


def _mean(values: Iterable[float]) -> float:
    values = np.asarray(list(values), float)
    return float(np.mean(values)) if len(values) else np.nan


def _median(values: Iterable[float]) -> float:
    values = np.asarray(list(values), float)
    return float(np.median(values)) if len(values) else np.nan


def _case_means(rows: Iterable[Mapping[str, Any]], value: str, group_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Average repeated centreline values inside each case before inference."""
    groups: dict[tuple[Any, ...], list[float]] = {}
    for row in rows:
        number = _number(row, value)
        if not np.isfinite(number):
            continue
        key = (row.get("case_id", ""),) + tuple(row.get(item, "") for item in group_keys)
        groups.setdefault(key, []).append(number)
    output = []
    for key, values in groups.items():
        record = {"case_id": key[0], "value": _mean(values)}
        record.update({name: key[index + 1] for index, name in enumerate(group_keys)})
        output.append(record)
    return output


def _bootstrap_mean(values: Iterable[float], config: StatisticsConfig, rng: np.random.Generator) -> tuple[float, float]:
    data = np.asarray([value for value in values if np.isfinite(value)], float)
    if not len(data):
        return np.nan, np.nan
    indices = rng.integers(0, len(data), size=(config.bootstrap_replicates, len(data)))
    estimates = data[indices].mean(axis=1)
    alpha = (1.0 - config.confidence_level) / 2.0
    return float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1.0 - alpha))


def _summary(values: Iterable[float], config: StatisticsConfig, rng: np.random.Generator) -> dict[str, float | int]:
    data = np.asarray([value for value in values if np.isfinite(value)], float)
    low, high = _bootstrap_mean(data, config, rng)
    return {"n_cases": int(len(data)), "mean": _mean(data), "median": _median(data), "ci_low": low, "ci_high": high}


def _write_csv(rows: list[Mapping[str, Any]], path: Path) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    fields = fields or ["status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows or [{"status": "no_rows"}])


def _valid(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row.get("qc_status") == "ok"]


def _effect_summary(rows: list[Mapping[str, Any]], config: StatisticsConfig, rng: np.random.Generator, population: str) -> list[dict[str, Any]]:
    output = []
    for perturbation in ("measurement_plane", "plane_angle_error", "centerline_position_error", "segmentation_boundary_offset", "through_plane_resolution"):
        subset = [row for row in _valid(rows) if row.get("perturbation_type") == perturbation]
        if perturbation == "measurement_plane":
            subset = [row for row in subset if row.get("measurement_plane") == "axial"]
        diameter = _case_means(subset, "percent_diameter_difference", tuple())
        area = _case_means(subset, "percent_area_difference", tuple())
        result = {"population": population, "perturbation_type": perturbation}
        for prefix, values in (("diameter", diameter), ("area", area)):
            summary = _summary((item["value"] for item in values), config, rng)
            result.update({f"{prefix}_{key}": value for key, value in summary.items()})
        output.append(result)
    return output


def _pairs_axial_orthogonal(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    paired: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
    for row in _valid(rows):
        if row.get("perturbation_type") != "measurement_plane":
            continue
        key = (str(row.get("case_id")), str(row.get("centerline_sample_index")))
        direction = row.get("perturbation_direction")
        if direction == "world_z_axial":
            paired.setdefault(key, {})["axial"] = row
        elif direction == "centerline_orthogonal":
            paired.setdefault(key, {})["orthogonal"] = row
    output = []
    for (case_id, position), pair in paired.items():
        if set(pair) != {"axial", "orthogonal"}:
            continue
        axial, orthogonal = pair["axial"], pair["orthogonal"]
        output.append({
            "case_id": case_id, "position": position,
            "axial_diameter_mm": _number(axial, "measured_diameter_mm"), "orthogonal_diameter_mm": _number(orthogonal, "measured_diameter_mm"),
            "axial_area_mm2": _number(axial, "measured_area_mm2"), "orthogonal_area_mm2": _number(orthogonal, "measured_area_mm2"),
        })
    return output


def _bland_altman(pairs: list[dict[str, Any]], config: StatisticsConfig, rng: np.random.Generator) -> tuple[dict[str, Any], list[dict[str, float]]]:
    # Case means are the inferential units; raw paired sections are retained for the plot only.
    grouped: dict[str, list[dict[str, Any]]] = {}
    for pair in pairs:
        grouped.setdefault(pair["case_id"], []).append(pair)
    case_rows = []
    for case_id, entries in grouped.items():
        axial = _mean(item["axial_diameter_mm"] for item in entries)
        orthogonal = _mean(item["orthogonal_diameter_mm"] for item in entries)
        case_rows.append({"case_id": case_id, "mean": (axial + orthogonal) / 2.0, "difference": axial - orthogonal})
    differences = [row["difference"] for row in case_rows]
    bias = _mean(differences)
    standard_deviation = float(np.std(differences, ddof=1)) if len(differences) > 1 else np.nan
    low, high = _bootstrap_mean(differences, config, rng)
    return {
        "n_cases": len(case_rows), "bias_mm": bias, "bias_ci_low_mm": low, "bias_ci_high_mm": high,
        "difference_sd_mm": standard_deviation, "lower_limit_mm": bias - 1.96 * standard_deviation if np.isfinite(standard_deviation) else np.nan,
        "upper_limit_mm": bias + 1.96 * standard_deviation if np.isfinite(standard_deviation) else np.nan,
        "repeatability_coefficient_mm": 1.96 * standard_deviation if np.isfinite(standard_deviation) else np.nan,
        "interpretation": "case-level paired axial minus orthogonal diameter; repeated centreline locations were averaged within case",
    }, case_rows


def _plot_bland_altman(pairs: list[dict[str, Any]], summary: Mapping[str, Any], output: Path) -> Path | None:
    if not pairs:
        return None
    means = np.array([(row["axial_diameter_mm"] + row["orthogonal_diameter_mm"]) / 2.0 for row in pairs])
    differences = np.array([row["axial_diameter_mm"] - row["orthogonal_diameter_mm"] for row in pairs])
    figure, axis = plt.subplots(figsize=(7, 5.2), constrained_layout=True)
    axis.scatter(means, differences, alpha=0.48, s=26, color="#4c72b0")
    for value, label, color in ((summary["bias_mm"], "case-level bias", "#c44e52"), (summary["lower_limit_mm"], "limits of agreement", "#555555"), (summary["upper_limit_mm"], None, "#555555")):
        if np.isfinite(value):
            axis.axhline(value, color=color, linestyle="--", linewidth=1.25, label=label)
    axis.set_xlabel("Mean axial / orthogonal diameter (mm)")
    axis.set_ylabel("Axial − orthogonal diameter (mm)")
    axis.set_title("Synthetic axial versus orthogonal Bland–Altman view")
    axis.legend(); axis.grid(alpha=0.25)
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def _synthetic_obliquity(rows: list[Mapping[str, Any]], config: StatisticsConfig, rng: np.random.Generator, figures: Path, tables: Path) -> dict[str, Any]:
    if not rows:
        return {"available": False}
    records = []
    for row in rows:
        spacing = str(row.get("spacing_zyx_mm", ""))
        case_id = f"d{row.get('diameter_true_mm')}__s{spacing}"
        records.append({
            "case_id": case_id, "angle_deg": _number(row, "angle_deg"),
            "axial_error_percent": _number(row, "axial_diameter_error_percent"),
            "orthogonal_error_percent": _number(row, "orthogonal_diameter_error_percent"),
            "difference_percent": 100.0 * (_number(row, "axial_diameter_mm") - _number(row, "orthogonal_diameter_mm")) / _number(row, "orthogonal_diameter_mm"),
        })
    slopes, correlations = [], []
    for case_id in sorted({row["case_id"] for row in records}):
        current = [row for row in records if row["case_id"] == case_id]
        x = np.array([row["angle_deg"] for row in current]); y = np.array([row["difference_percent"] for row in current])
        if len(x) >= 3 and np.ptp(x) > 0:
            slopes.append(float(np.polyfit(x, y, 1)[0]))
            correlations.append(float(stats.spearmanr(x, y).correlation))
    slope_summary = _summary(slopes, config, rng)
    orientation = {"available": bool(slopes), "n_synthetic_cases": len(slopes), "mean_case_slope_percent_per_degree": slope_summary["mean"], "slope_ci_low": slope_summary["ci_low"], "slope_ci_high": slope_summary["ci_high"], "median_case_spearman_rho": _median(correlations)}
    _write_csv([orientation], tables / "synthetic_orientation_association.csv")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    angles = sorted({row["angle_deg"] for row in records})
    for method, color, key in (("axial", "#c44e52", "axial_error_percent"), ("orthogonal", "#4c72b0", "orthogonal_error_percent")):
        means = [_mean(row[key] for row in records if row["angle_deg"] == angle) for angle in angles]
        axes[0].plot(angles, means, marker="o", label=method, color=color)
    axes[0].axhline(0, color="black", linewidth=0.8); axes[0].set_xlabel("Tilt from axial normal (degrees)")
    axes[0].set_ylabel("Diameter error versus known truth (%)"); axes[0].set_title("Synthetic ground-truth accuracy"); axes[0].legend(); axes[0].grid(alpha=0.25)
    axes[1].scatter([row["angle_deg"] for row in records], [row["difference_percent"] for row in records], alpha=0.55, color="#4c72b0")
    axes[1].set_xlabel("Local synthetic vessel tilt (degrees)"); axes[1].set_ylabel("Axial − orthogonal diameter (%)")
    axes[1].set_title("Difference versus vessel orientation"); axes[1].grid(alpha=0.25)
    figure.savefig(figures / "synthetic_ground_truth_and_orientation.png", dpi=220)
    plt.close(figure)
    return {"available": True, "orientation": orientation, "figure": str(figures / "synthetic_ground_truth_and_orientation.png")}


def _sensitivity_by_level(rows: list[Mapping[str, Any]], config: StatisticsConfig, rng: np.random.Generator, figures: Path, tables: Path,
                          population: str = "synthetic", prefix: str = "synthetic") -> list[dict[str, Any]]:
    definitions = (
        ("plane_angle_error", True, "Plane-angle sensitivity", "Plane-angle magnitude (degrees)"),
        ("centerline_position_error", True, "Centreline-position sensitivity", "Displacement magnitude (mm)"),
        ("segmentation_boundary_offset", False, "Segmentation-boundary sensitivity", "Boundary offset (mm; outward positive)"),
        ("through_plane_resolution", False, "Through-plane resolution sensitivity", "Effective through-plane resolution (mm)"),
    )
    summary_rows = []
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for axis, (kind, absolute_x, title, xlabel) in zip(axes.ravel(), definitions):
        subset = [row for row in _valid(rows) if row.get("perturbation_type") == kind]
        raw_levels = {_number(row, "perturbation_magnitude") for row in subset if np.isfinite(_number(row, "perturbation_magnitude"))}
        levels = sorted({abs(level) for level in raw_levels} if absolute_x else raw_levels)
        y_values, lower, upper = [], [], []
        for level in levels:
            selected = [row for row in subset if np.isclose(abs(_number(row, "perturbation_magnitude")), level)] if absolute_x else [row for row in subset if np.isclose(_number(row, "perturbation_magnitude"), level)]
            case_values = _case_means(selected, "percent_diameter_difference", tuple())
            result = _summary((item["value"] for item in case_values), config, rng)
            summary_rows.append({"analysis_population": population, "perturbation_type": kind, "magnitude": level, "unit": selected[0].get("perturbation_unit", ""), **result})
            y_values.append(result["mean"]); lower.append(result["ci_low"]); upper.append(result["ci_high"])
        if levels:
            x = [abs(level) if absolute_x else level for level in levels]
            axis.plot(x, y_values, marker="o", color="#4c72b0")
            axis.fill_between(x, lower, upper, color="#4c72b0", alpha=0.18)
        axis.set_title(title); axis.set_xlabel(xlabel); axis.set_ylabel("Case-mean absolute diameter difference (%)"); axis.grid(alpha=0.25)
    figure.savefig(figures / f"{prefix}_perturbation_sensitivity.png", dpi=220)
    plt.close(figure)
    _write_csv(summary_rows, tables / f"{prefix}_sensitivity_by_level.csv")
    return summary_rows


def _geometry_associations(rows: list[Mapping[str, Any]], figures: Path, tables: Path) -> list[dict[str, Any]]:
    subset = [row for row in _valid(rows) if row.get("perturbation_type") not in {"baseline", "image_interpolation"}]
    by_case: dict[str, list[Mapping[str, Any]]] = {}
    for row in subset:
        by_case.setdefault(str(row.get("case_id")), []).append(row)
    cases = []
    for case_id, entries in by_case.items():
        cases.append({
            "case_id": case_id, "instability_percent": _mean(_number(row, "percent_diameter_difference") for row in entries),
            "local_curvature_mm_inv": _mean(_number(row, "local_curvature_mm_inv") for row in entries),
            "vessel_diameter_mm": _mean(_number(row, "vessel_diameter_mm") for row in entries),
            "tortuosity_amplitude_mm": _mean(_number(row, "configured_tortuosity_amplitude_mm") for row in entries),
        })
    rows_out = []
    features = (("local_curvature_mm_inv", "local curvature"), ("vessel_diameter_mm", "vessel diameter"), ("tortuosity_amplitude_mm", "configured tortuosity amplitude"), ("eccentricity", "eccentricity"))
    for field, label in features:
        if field == "eccentricity":
            rows_out.append({"analysis_population": "synthetic", "feature": label, "n_cases": 0, "spearman_rho": "", "p_value": "", "status": "not_available_in_perturbation_output"})
            continue
        x = np.asarray([item[field] for item in cases], float); y = np.asarray([item["instability_percent"] for item in cases], float)
        keep = np.isfinite(x) & np.isfinite(y)
        if keep.sum() >= 3 and np.ptp(x[keep]) > 0:
            result = stats.spearmanr(x[keep], y[keep])
            rows_out.append({"analysis_population": "synthetic", "feature": label, "n_cases": int(keep.sum()), "spearman_rho": float(result.correlation), "p_value": float(result.pvalue), "status": "computed_at_case_level"})
        else:
            rows_out.append({"analysis_population": "synthetic", "feature": label, "n_cases": int(keep.sum()), "spearman_rho": "", "p_value": "", "status": "insufficient_variation"})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for axis, field, label in zip(axes, ("local_curvature_mm_inv", "tortuosity_amplitude_mm"), ("Local curvature (mm⁻¹)", "Configured tortuosity amplitude (mm)")):
        x = [_number(item, field) for item in cases]; y = [_number(item, "instability_percent") for item in cases]
        axis.scatter(x, y, color="#4c72b0", alpha=0.7)
        axis.set_xlabel(label); axis.set_ylabel("Case-mean instability (%)"); axis.grid(alpha=0.25)
    figure.savefig(figures / "synthetic_instability_vs_geometry.png", dpi=220)
    plt.close(figure)
    _write_csv(rows_out, tables / "synthetic_geometry_associations.csv")
    return rows_out


def _real_rows(cohort_dir: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    manifest = _read_csv(cohort_dir / "cohort_manifest.csv")
    rows: list[dict[str, str]] = []
    for path in sorted((cohort_dir / "cases").glob("*/perturbations/perturbation_measurements.csv")) if (cohort_dir / "cases").exists() else []:
        rows.extend(_read_csv(path))
    status = {
        "manifest_cases": len(manifest), "processed_cases": sum(row.get("processing_status") == "processed" for row in manifest),
        "perturbation_rows": len(rows), "availability": "available" if rows else "not_available",
        "reason": "" if rows else "; ".join(sorted({row.get("exclusion_reason", "") for row in manifest if row.get("exclusion_reason")})),
    }
    return rows, status


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
        return f"{number:.{digits}f}" if np.isfinite(number) else "not available"
    except (TypeError, ValueError):
        return "not available"


def _write_report(path: Path, summary: Mapping[str, Any]) -> None:
    synthetic = summary["synthetic"]
    real = summary["real_cta"]
    ba = synthetic["axial_orthogonal_bland_altman"]
    effects = synthetic["effect_summary"]
    effect_lines = "\n".join(
        f"| {row['perturbation_type']} | {_fmt(row['diameter_mean'])} | {_fmt(row['diameter_median'])} | {_fmt(row['diameter_ci_low'])} to {_fmt(row['diameter_ci_high'])} |"
        for row in effects
    )
    orientation = synthetic.get("obliquity", {}).get("orientation", {})
    text = f"""# VesselProof statistical report

## Motivation

VesselProof is a quantitative medical-image-analysis and reproducibility study of how post-processing choices affect three-dimensional vascular measurements. It does not evaluate diagnostic validity, patient outcomes, or clinical readiness.

## Methods

This report was generated from machine-written CSV/JSON outputs listed in `results/summary.json`. Measurements were analysed in physical millimetres and square millimetres. Repeated centreline locations were averaged within synthetic case or CTA case before inferential summaries. Bootstrap confidence intervals used {summary['config']['bootstrap_replicates']} case-level resamples with confidence level {summary['config']['confidence_level']:.2f}.

## Synthetic Validation

Synthetic ground-truth validation was available for {synthetic['obliquity']['orientation']['n_synthetic_cases']} independently configured tilted-cylinder cases. The mean case-level change in axial-minus-orthogonal diameter per degree of tilt was {_fmt(orientation.get('mean_case_slope_percent_per_degree'))}% per degree (bootstrap interval {_fmt(orientation.get('slope_ci_low'))} to {_fmt(orientation.get('slope_ci_high'))}). The median within-case Spearman orientation association was {_fmt(orientation.get('median_case_spearman_rho'))}.

Generated figures: `results/figures/synthetic_ground_truth_and_orientation.png`, `results/figures/synthetic_axial_orthogonal_bland_altman.png`, `results/figures/synthetic_perturbation_sensitivity.png`, and `results/figures/synthetic_instability_vs_geometry.png`.

## CTA Cohort

CTA perturbation rows available for statistical analysis: {real['status']['perturbation_rows']}. CTA cases processed: {real['status']['processed_cases']}. Current cohort status: {real['status']['availability']}. {real['status']['reason'] or 'No additional availability restriction was recorded.'}

{'No CTA representative-aorta, measurement-plane, or CTA statistical figure is generated without processed CTA records.' if real['status']['availability'] != 'available' else 'CTA statistics and figures are available in `results/figures/real_cta_*`.'}

## Perturbation Experiments

| Perturbation | Mean case-level absolute diameter difference (%) | Median (%) | Bootstrap interval (%) |
| --- | ---: | ---: | --- |
{effect_lines}

## Statistical Methods

Axial-versus-orthogonal diameter comparisons use case-level Bland–Altman summaries and a repeatability coefficient. Sensitivity summaries use case-level aggregation followed by nonparametric case bootstrap. Geometry associations use Spearman correlations across case aggregates. ICC is not reported because this design does not provide independent repeated raters or an appropriate reliability design. Coefficients of variation are not reported because different centreline locations reflect anatomy as well as measurement perturbation.

## Results

For synthetic axial-versus-orthogonal diameter, the case-level bias was {_fmt(ba['bias_mm'])} mm, with limits of agreement {_fmt(ba['lower_limit_mm'])} to {_fmt(ba['upper_limit_mm'])} mm and repeatability coefficient {_fmt(ba['repeatability_coefficient_mm'])} mm across {ba['n_cases']} cases. Synthetic geometry-association results are written to `results/tables/synthetic_geometry_associations.csv`; eccentricity was not available in the perturbation input and is therefore not inferred.

## Limitations

The synthetic findings are validation and sensitivity results for mathematically controlled phantoms. The current CTA cohort has status `{real['status']['availability']}`; no clinical cohort effect estimate is reported when no processed CTA perturbation records exist. AortaSeg-60 masks are automated post-processing outputs, so future real-cohort analysis will quantify reproducibility relative to those masks rather than establish anatomical truth.

## Conclusions

The executed analyses provide synthetic measurement-sensitivity evidence and a reproducible statistical framework for future public CTA cohort outputs. Conclusions are restricted to quantitative measurement behavior in the available generated data.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_statistical_analysis(config: StatisticsConfig | None = None) -> dict[str, Any]:
    """Analyse only files already generated by VesselProof experiments."""
    settings = config or StatisticsConfig()
    settings.validate()
    output = Path(settings.output_dir); figures = output / "figures"; tables = output / "tables"
    figures.mkdir(parents=True, exist_ok=True); tables.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(settings.seed)
    synthetic_rows = _read_csv(settings.synthetic_perturbations_csv)
    obliquity_rows = _read_obliquity_rows(settings.synthetic_obliquity_csv, settings.synthetic_obliquity_summary_json)
    effect_summary = _effect_summary(synthetic_rows, settings, rng, "synthetic")
    _write_csv(effect_summary, tables / "synthetic_effect_summary.csv")
    pairs = _pairs_axial_orthogonal(synthetic_rows)
    ba, ba_cases = _bland_altman(pairs, settings, rng)
    _write_csv(ba_cases, tables / "synthetic_axial_orthogonal_case_pairs.csv")
    _write_csv([ba], tables / "synthetic_axial_orthogonal_statistics.csv")
    ba_figure = _plot_bland_altman(pairs, ba, figures / "synthetic_axial_orthogonal_bland_altman.png")
    obliquity = _synthetic_obliquity(obliquity_rows, settings, rng, figures, tables)
    level_rows = _sensitivity_by_level(synthetic_rows, settings, rng, figures, tables)
    geometry = _geometry_associations(synthetic_rows, figures, tables)
    real_rows, real_status = _real_rows(Path(settings.real_cohort_dir))
    real_effects = _effect_summary(real_rows, settings, rng, "real_cta") if real_rows else []
    _write_csv(real_effects, tables / "real_cta_effect_summary.csv")
    real_ba: dict[str, Any] | None = None
    if real_rows:
        real_pairs = _pairs_axial_orthogonal(real_rows)
        real_ba, real_ba_cases = _bland_altman(real_pairs, settings, rng)
        _write_csv(real_ba_cases, tables / "real_cta_axial_orthogonal_case_pairs.csv")
        _write_csv([real_ba], tables / "real_cta_axial_orthogonal_statistics.csv")
        _plot_bland_altman(real_pairs, real_ba, figures / "real_cta_axial_orthogonal_bland_altman.png")
        _sensitivity_by_level(real_rows, settings, rng, figures, tables, population="real_cta", prefix="real_cta")
    cohort_table = [
        {"population": "synthetic", "cases": len({row.get('case_id') for row in synthetic_rows}), "measurement_rows": len(synthetic_rows), "status": "available"},
        {"population": "real_cta", "cases": real_status["processed_cases"], "measurement_rows": real_status["perturbation_rows"], "status": real_status["availability"], "reason": real_status["reason"]},
    ]
    _write_csv(cohort_table, output / "cohort_summary.csv")
    summary = {
        "schema_version": 1, "config": asdict(settings),
        "inputs": {"synthetic_perturbation_rows": len(synthetic_rows), "synthetic_obliquity_rows": len(obliquity_rows), "real_cta_perturbation_rows": len(real_rows)},
        "synthetic": {
            "effect_summary": effect_summary, "axial_orthogonal_bland_altman": ba, "obliquity": obliquity,
            "sensitivity_levels": level_rows, "geometry_associations": geometry,
            "geometry_eccentricity_available": False,
        },
        "real_cta": {"status": real_status, "effect_summary": real_effects, "axial_orthogonal_bland_altman": real_ba},
        "outputs": {
            "cohort_summary_csv": str(output / "cohort_summary.csv"), "tables_dir": str(tables), "figures_dir": str(figures),
            "bland_altman_figure": str(ba_figure) if ba_figure else "", "report": settings.report_path,
        },
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["outputs"]["summary"] = str(summary_path)
    _write_report(Path(settings.report_path), summary)
    return summary
