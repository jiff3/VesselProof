from pathlib import Path

import numpy as np
import pytest

from vesselproof.geometry import voxel_to_physical
from vesselproof.phantoms import PhantomConfig, generate_phantom
from vesselproof.resampling import (
    ReformatConfig,
    centerline_geometry,
    measure_mask_cross_section,
    run_centerline_reformat,
    sample_axial_section,
    sample_centerline_section,
    sample_physical,
)


def test_parallel_transport_frames_are_orthonormal_and_continuous():
    s = np.linspace(0, 24, 121)
    centerline = np.column_stack([3.0 * np.sin(s / 5), 2.0 * np.cos(s / 7), s])
    geometry = centerline_geometry(centerline)
    tangent, u, v = geometry["tangent_xyz"], geometry["normal_u_xyz"], geometry["normal_v_xyz"]
    assert np.allclose(np.sum(tangent * u, axis=1), 0, atol=1e-8)
    assert np.allclose(np.sum(tangent * v, axis=1), 0, atol=1e-8)
    assert np.allclose(np.sum(u * v, axis=1), 0, atol=1e-8)
    assert np.allclose(np.linalg.norm(tangent, axis=1), 1, atol=1e-8)
    assert np.all(np.sum(u[:-1] * u[1:], axis=1) > 0)  # No 180-degree normal flips.


def test_physical_interpolation_respects_oblique_anisotropic_affine():
    angle = np.deg2rad(30)
    affine = np.eye(4)
    affine[:3, :3] = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]) @ np.diag([0.7, 1.2, 2.0])
    affine[:3, 3] = [4, -9, 13]
    indices = np.indices((12, 13, 14), dtype=float)
    image = 1.5 * indices[0] - 2.0 * indices[1] + 0.25 * indices[2] + 7.0
    voxels = np.array([[2.3, 4.2, 5.4], [8.1, 3.7, 9.2]])
    points = voxel_to_physical(voxels, affine)
    expected = 1.5 * voxels[:, 0] - 2.0 * voxels[:, 1] + 0.25 * voxels[:, 2] + 7.0
    assert np.allclose(sample_physical(image, affine, points, order=1), expected, atol=1e-6)


def _tilted_phantom(angle_deg=60.0):
    config = PhantomConfig(phantom_type="tilted_cylinder", dimensions_zyx=(72, 72, 72), spacing_zyx_mm=(0.75, 0.75, 0.75), diameter_mm=8.0, length_mm=36.0, angle_deg=angle_deg, noise_std_hu=0, partial_volume_blur_mm=0, centerline_samples=101)
    image, mask, truth = generate_phantom(config)
    return image.transpose(2, 1, 0), mask.transpose(2, 1, 0), np.asarray(truth["affine_xyz_mm"]), np.asarray(truth["centerline_xyz_mm"])


def test_orthogonal_cross_section_recovers_cylinder_while_axial_shows_obliquity_bias():
    image, mask, affine, centerline = _tilted_phantom()
    geometry = centerline_geometry(centerline)
    index = len(centerline) // 2
    config = ReformatConfig(in_plane_spacing_mm=0.25, field_of_view_mm=24.0)
    axial = measure_mask_cross_section(sample_axial_section(image, mask, affine, centerline[index], config), np.array([0, 0, 1]), 0.0, 0.0)
    orthogonal = measure_mask_cross_section(sample_centerline_section(image, mask, affine, centerline[index], geometry["tangent_xyz"][index], geometry["normal_u_xyz"][index], config), geometry["tangent_xyz"][index], 0.0, 0.0)
    assert orthogonal["area_equivalent_diameter_mm"] == pytest.approx(8.0, abs=0.45)
    assert orthogonal["cross_sectional_area_mm2"] == pytest.approx(np.pi * 16, abs=6.0)
    assert axial["area_equivalent_diameter_mm"] > orthogonal["area_equivalent_diameter_mm"] * 1.25
    assert axial["cross_sectional_area_mm2"] > orthogonal["cross_sectional_area_mm2"] * 1.5


def test_reformat_writes_profile_and_cpr_outputs(tmp_path):
    image, mask, affine, centerline = _tilted_phantom(30.0)
    result = run_centerline_reformat(image, mask, affine, centerline[::10], tmp_path, ReformatConfig(in_plane_spacing_mm=0.5, field_of_view_mm=20))
    assert len(result["report"]["measurements"]) == len(centerline[::10])
    assert result["cpr"]["image"].shape[0] == len(centerline[::10])
    for value in result["report"]["outputs"].values():
        assert Path(value).exists()
