from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from vesselproof.geometry import voxel_to_physical
from vesselproof.phantoms import PhantomConfig, save_phantom
from vesselproof.vessels import (
    VesselPipelineConfig,
    _principal_path,
    clean_vessel_mask,
    crop_to_vessel,
    extract_centerline,
    generate_surface_mesh,
    run_vessel_pipeline,
)


def test_cleanup_and_crop_preserve_world_coordinates():
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[5:12, 6:14, 7:16] = True
    mask[1, 1, 1] = True
    image = np.zeros(mask.shape, dtype=np.float32)
    affine = np.array([[0.7, 0, 0, 12], [0, 1.2, 0, -5], [0, 0, 2.0, 31], [0, 0, 0, 1]], dtype=float)
    config = VesselPipelineConfig(min_component_volume_mm3=5.0, bounding_box_padding_mm=2.0)
    cleaned, report = clean_vessel_mask(mask, affine, config)
    assert report["removed_tiny_components"] == 1
    crop = crop_to_vessel(cleaned, image, affine, config.bounding_box_padding_mm)
    assert np.allclose(crop["affine"][:3, 3], voxel_to_physical(crop["lower_ijk"], affine))
    assert crop["mask"].any()


def test_loop_and_degenerate_skeletons_are_flagged():
    loop = nx.cycle_graph(4)
    nx.set_edge_attributes(loop, 1.0, "weight")
    path, flags, trustworthy = _principal_path(loop)
    assert path is None and not trustworthy and "LOOP_WITHOUT_ENDPOINTS" in flags
    result = extract_centerline(np.pad(np.ones((1, 1, 1), dtype=bool), 2), np.eye(4), VesselPipelineConfig())
    assert not result["trustworthy"]
    assert "DEGENERATE_SKELETON" in result["qc_flags"]


def test_mesh_vertices_are_transformed_to_oblique_physical_space():
    mask = np.zeros((9, 9, 9), dtype=bool)
    mask[2:7, 2:7, 2:7] = True
    angle = np.deg2rad(25)
    affine = np.eye(4)
    affine[:3, :3] = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]) @ np.diag([0.7, 1.4, 2.2])
    affine[:3, 3] = [11, -3, 27]
    mesh = generate_surface_mesh(mask, affine)
    assert np.allclose(mesh["vertices_mm"], voxel_to_physical(mesh["vertices_ijk"], affine))
    assert mesh["surface_area_mm2"] > 0


@pytest.mark.parametrize(
    "name, phantom_type, spacing",
    [
        ("straight", "straight_cylinder", (1.0, 1.0, 1.0)),
        ("tilted", "tilted_cylinder", (1.3, 0.8, 0.7)),
        ("curved", "curved_tube", (1.0, 1.0, 1.0)),
        ("tapering", "tapering_tube", (1.1, 0.9, 0.8)),
        ("tortuous", "tortuous_tube", (1.1, 0.8, 0.75)),
    ],
)
def test_pipeline_generates_physical_mesh_centerline_and_genuine_phantom_metrics(tmp_path, name, phantom_type, spacing):
    phantom = PhantomConfig(
        name=name, phantom_type=phantom_type, dimensions_zyx=(64, 64, 64), spacing_zyx_mm=spacing,
        diameter_mm=6.0, noise_std_hu=0, partial_volume_blur_mm=0,
        curvature_amplitude_mm=6.0, tortuosity_amplitude_mm=3.5, tortuosity_cycles=1.5,
    )
    files = save_phantom(tmp_path / "input", phantom)
    result = run_vessel_pipeline(
        files["image"], files["mask"], tmp_path / "analysis",
        VesselPipelineConfig(figure_face_limit=1000, render_figure=(name == "straight"), skeleton_isotropic_spacing_mm=(0.5 if name == "tapering" else None)), files["ground_truth"],
    )
    metrics = result["metrics"]
    validation = result["phantom_validation"]
    assert metrics["physical_mask_volume_mm3"] > 0
    assert metrics["mesh_surface_area_mm2"] > 0
    assert metrics["approximate_vessel_length_mm"] is not None
    assert result["centerline_qc"]["trustworthy"]
    assert validation["mean_distance_mm"] < 1.0
    assert validation["p95_distance_mm"] < 2.0
    assert abs(validation["recovered_length_error_mm"]) < 8.0
    assert Path(result["outputs"]["mesh"]).suffix == ".ply"
    for output in result["outputs"].values():
        assert Path(output).exists()
