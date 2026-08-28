import json

import nibabel as nib
import numpy as np
import pytest

from vesselproof.phantoms import PHANTOM_TYPES, PhantomConfig, generate_phantom, save_phantom, validate_phantom


@pytest.mark.parametrize("phantom_type", PHANTOM_TYPES)
def test_all_shapes_are_nonempty_and_dimensioned(phantom_type):
    config = PhantomConfig(phantom_type=phantom_type, dimensions_zyx=(40, 40, 40), diameter_mm=6.0, noise_std_hu=0)
    image, mask, truth = generate_phantom(config)
    assert image.shape == mask.shape == (40, 40, 40)
    assert image.dtype == np.float32
    assert mask.dtype == bool
    assert 0 < mask.sum() < mask.size
    assert len(truth["centerline_xyz_mm"]) == config.centerline_samples
    assert truth["vessel_length_mm"] > 0


def test_straight_cylinder_known_area_and_length():
    config = PhantomConfig(dimensions_zyx=(80, 64, 64), diameter_mm=10.0, length_mm=50.0, noise_std_hu=0, partial_volume_blur_mm=0)
    _, _, truth = generate_phantom(config)
    assert np.allclose(truth["cross_sectional_area_mm2"], np.pi * 25.0)
    assert truth["vessel_length_mm"] == pytest.approx(50.0, abs=1e-10)
    assert np.allclose(np.asarray(truth["local_orientation_xyz"]), [0, 0, 1])


def test_straight_cylinder_does_not_extend_past_its_centerline():
    config = PhantomConfig(dimensions_zyx=(80, 64, 64), diameter_mm=8.0, length_mm=40.0, noise_std_hu=0)
    _, mask, _ = generate_phantom(config)
    occupied_z = np.flatnonzero(mask.any(axis=(1, 2)))
    # Spherical terminal caps add at most one radius at each end.
    assert occupied_z.size <= 40 + config.diameter_mm + 2
    assert occupied_z.size >= 40


def test_elliptical_known_analytical_area():
    config = PhantomConfig(phantom_type="elliptical_tube", diameter_mm=10.0, ellipse_ratio=0.6, noise_std_hu=0)
    _, _, truth = generate_phantom(config)
    assert np.allclose(truth["cross_sectional_area_mm2"], np.pi * 5.0 * 3.0)
    assert np.allclose(truth["local_minor_diameter_mm"], 6.0)


def test_seeded_generation_is_reproducible():
    config = PhantomConfig(phantom_type="tortuous_tube", dimensions_zyx=(32, 32, 32), diameter_mm=4.0, seed=42)
    one = generate_phantom(config)
    two = generate_phantom(config)
    assert np.array_equal(one[0], two[0])
    assert np.array_equal(one[1], two[1])
    assert one[2] == two[2]


def test_nifti_metadata_and_validation(tmp_path):
    config = PhantomConfig(name="metadata", dimensions_zyx=(24, 30, 36), spacing_zyx_mm=(2.0, 1.5, 0.75), diameter_mm=5.0, noise_std_hu=0)
    files = save_phantom(tmp_path, config)
    image = nib.load(files["image"])
    assert image.shape == (36, 30, 24)
    assert np.allclose(image.affine, [[0.75, 0, 0, 0.375], [0, 1.5, 0, 0.75], [0, 0, 2.0, 1.0], [0, 0, 0, 1]])
    assert image.header.get_zooms()[:3] == pytest.approx((0.75, 1.5, 2.0))
    report = validate_phantom(tmp_path, "metadata")
    assert report["valid"], report["errors"]
    truth = json.loads(files["ground_truth"].read_text())
    assert truth["coordinate_convention"].startswith("Physical points")
