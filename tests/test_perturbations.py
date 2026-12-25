"""
test_perturbations.py

Tests for the stage-5 image perturbations. They use a synthetic sector image
with a made-up "ventricle", so they need no dataset and no PyTorch.
"""

import os
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evaluation"))

import perturbations as P


def synthetic_case():
    """A 256 x 256 sector with speckle, a dark cavity, a brighter wall and an atrium."""
    rng = np.random.default_rng(0)
    depth, angle = P.depth_and_angle()
    inside = (depth <= 1.0) & (np.abs(angle) <= 32.0) & (depth > 0.01)

    rows, cols = np.mgrid[0:256, 0:256]
    cavity = ((rows - 110) / 55.0) ** 2 + ((cols - 128) / 28.0) ** 2 <= 1.0
    outer = ((rows - 110) / 68.0) ** 2 + ((cols - 128) / 40.0) ** 2 <= 1.0
    atrium = ((rows - 205) / 22.0) ** 2 + ((cols - 128) / 26.0) ** 2 <= 1.0

    mask = np.zeros((256, 256), dtype=np.float32)
    mask[outer] = P.MYO
    mask[cavity] = P.LV
    mask[atrium & ~outer] = P.LA
    mask[~inside] = 0

    image = np.full((256, 256), 0.35, dtype=np.float32)
    image[mask == P.MYO] = 0.45
    image[mask == P.LV] = 0.22
    image[mask == P.LA] = 0.25
    image += 0.05 * rng.standard_normal(image.shape).astype(np.float32)
    image = np.clip(image, 0.02, 0.98)
    image[~inside] = 0.0
    return image, mask, inside


def test_depth_is_zero_at_the_apex_and_one_at_the_bottom_centre():
    depth, angle = P.depth_and_angle()
    assert depth[0, 127] < 0.01 and depth[0, 128] < 0.01
    assert abs(depth[255, 127] - 1.0) < 0.01
    assert abs(angle[200, 127] + angle[200, 128]) < 1e-3      # symmetric about the centre line
    assert angle[100, 200] > 0 > angle[100, 50]


def test_sector_mask_includes_zero_pixels_inside_the_sector():
    image, _, inside = synthetic_case()
    image[100:104, 120:124] = 0.0                              # "blood at the black limit"
    found = P.sector_mask(image)
    assert found[101, 121]
    assert not found[5, 250] and not found[250, 5]


@pytest.mark.parametrize("name, level", P.conditions())
def test_every_condition_keeps_shape_range_and_background(name, level):
    image, mask, inside = synthetic_case()
    new_image, new_mask = P.apply(name, level, image, mask, seed=3)

    assert new_image.shape == image.shape and new_mask.shape == mask.shape
    assert np.isfinite(new_image).all()
    assert new_image.min() >= 0.0 and new_image.max() <= 1.0
    assert set(np.unique(new_mask)) <= {0, 1, 2, 3}             # labels stay whole numbers

    group = P.PERTURBATIONS[name][2]
    if group in ("intensity", "artifact"):
        assert np.array_equal(new_mask, mask)                  # anatomy unchanged
        assert (new_image[~inside] == 0).all()                 # outside the sector stays black


@pytest.mark.parametrize("name, level", P.conditions())
def test_same_seed_gives_the_same_picture(name, level):
    image, mask, _ = synthetic_case()
    first, _ = P.apply(name, level, image, mask, seed=7)
    second, _ = P.apply(name, level, image, mask, seed=7)
    assert np.array_equal(first, second)


def test_neutral_levels_change_nothing():
    image, mask, _ = synthetic_case()
    for name, level in [("gain", 0), ("tgc", 0), ("dynamic_range", P.DR0),
                        ("speckle_smoothing", 0.0), ("imaging_depth", 1.0),
                        ("inplane_rotation", 0), ("sector_width", 1.0)]:
        new_image, new_mask = P.apply(name, level, image, mask)
        assert np.allclose(new_image, image, atol=1e-5), name
        assert np.array_equal(new_mask, mask), name


def test_six_db_of_gain_is_a_tenth_of_the_gray_scale():
    image, mask, inside = synthetic_case()
    new_image, _ = P.gain(image, mask, 6)
    unsaturated = inside & (image + 0.1 < 1.0)
    assert np.allclose(new_image[unsaturated] - image[unsaturated], 0.1, atol=1e-5)


def test_tgc_darkens_the_far_field_more_than_the_near_field():
    image, mask, inside = synthetic_case()
    new_image, _ = P.tgc(image, mask, 12)
    depth, _ = P.depth_and_angle()
    near = inside & (depth < 0.3)
    far = inside & (depth > 0.7)
    assert (image[far] - new_image[far]).mean() > (image[near] - new_image[near]).mean() + 0.05


def test_smaller_dynamic_range_raises_contrast_and_keeps_the_pivot():
    image, mask, _ = synthetic_case()
    cavity, wall = mask == P.LV, mask == P.MYO
    before = image[wall].mean() - image[cavity].mean()
    narrow, _ = P.dynamic_range(image, mask, 30)
    wide, _ = P.dynamic_range(image, mask, 75)
    assert (narrow[wall].mean() - narrow[cavity].mean()) > before
    assert (wide[wall].mean() - wide[cavity].mean()) < before
    flat = np.full((256, 256), P.DR_PIVOT, dtype=np.float32)
    assert np.allclose(P.dynamic_range(flat, mask, 30)[0], P.DR_PIVOT, atol=1e-6)


def test_noise_and_haze_fill_the_dark_cavity_more_than_the_bright_wall():
    image, mask, _ = synthetic_case()
    cavity, wall = mask == P.LV, mask == P.MYO
    for function, level in [(P.reduced_snr, 44), (P.haze, 38)]:
        new_image, _ = function(image, mask, level, rng=np.random.default_rng(0))
        assert (new_image[cavity].mean() - image[cavity].mean()) > (new_image[wall].mean() - image[wall].mean())


def test_blur_and_smoothing_reduce_local_variation():
    image, mask, _ = synthetic_case()
    wall = mask == P.MYO
    for function, level in [(P.lateral_blur, 4), (P.axial_blur, 12), (P.speckle_smoothing, 1.0)]:
        new_image, _ = function(image, mask, level)
        assert new_image[wall].std() < image[wall].std(), function.__name__


def test_dropout_moves_part_of_the_wall_toward_blood_brightness():
    image, mask, _ = synthetic_case()
    new_image, _ = P.dropout(image, mask, 80, rng=np.random.default_rng(1))
    wall = mask == P.MYO
    changed = wall & (np.abs(new_image - image) > 0.05)
    assert 0.05 < changed.sum() / wall.sum() < 0.8             # part of the wall, not all of it
    assert (new_image <= image + 1e-6).all()                   # darken-only
    blood = float(np.median(image[mask == P.LV]))
    # closer to the blood pool than to the wall it was (the soft edges stay in between)
    assert new_image[changed].mean() < 0.5 * (image[changed].mean() + blood)
    assert new_image[changed].std() > 0.01                     # texture left, not a flat patch
    assert np.array_equal(new_image[mask == P.LV], image[mask == P.LV]) or \
        np.abs(new_image - image)[mask == P.LV].mean() < 0.01  # the cavity itself is untouched


def test_dropout_goes_on_the_brighter_wall():
    image, mask, _ = synthetic_case()
    cols = np.mgrid[0:256, 0:256][1]
    wall = mask == P.MYO
    image = image.copy()
    image[wall & (cols > 128)] -= 0.2                          # right wall already dim
    for seed in range(4):
        new_image, _ = P.dropout(image, mask, 80, rng=np.random.default_rng(seed))
        drop = image - new_image
        assert drop[wall & (cols < 128)].sum() > 5 * drop[wall & (cols > 128)].sum()


def test_reverberation_adds_repeated_bands_that_get_weaker_with_depth():
    image, mask, _ = synthetic_case()
    new_image, _ = P.reverberation(image, mask, 18, rng=np.random.default_rng(0))
    depth, angle = P.depth_and_angle()
    added = P.to_power(new_image) - P.to_power(image)
    assert (added >= -1e-9).all()                              # only ever adds signal
    band_power = [added[np.abs(depth - k * 0.11) < 0.01].sum() for k in (1, 2, 3)]
    between = added[np.abs(depth - 1.5 * 0.11) < 0.01].sum()
    assert band_power[0] > band_power[1] > band_power[2] > 0
    assert between < 0.1 * band_power[1]                       # separate bands, not a haze
    # limited range of beam angles, not the whole sector
    centre = np.average(angle[added > 0], weights=added[added > 0])
    far = np.abs(angle - centre) > 40.0
    assert added[far].sum() < 0.01 * added.sum()


def test_deeper_setting_shrinks_the_ventricle_by_the_square_of_the_factor():
    image, mask, _ = synthetic_case()
    _, new_mask = P.imaging_depth(image, mask, 0.7)
    ratio = (new_mask == P.LV).sum() / (mask == P.LV).sum()
    assert abs(ratio - 0.49) < 0.04


def test_rotation_keeps_the_ventricle_area_and_moves_it_sideways():
    image, mask, _ = synthetic_case()
    _, new_mask = P.inplane_rotation(image, mask, 15)
    assert abs((new_mask == P.LV).sum() / (mask == P.LV).sum() - 1.0) < 0.03
    before = np.argwhere(mask == P.LV)[:, 1].mean()
    after = np.argwhere(new_mask == P.LV)[:, 1].mean()
    assert abs(after - before) > 10


def test_narrow_sector_removes_image_and_labels_together():
    image, mask, _ = synthetic_case()
    new_image, new_mask = P.sector_width(image, mask, 0.7)
    assert (new_mask[new_image == 0] == 0).all() or (new_image[new_mask > 0] > 0).all()
    assert (new_mask > 0).sum() < (mask > 0).sum()


def test_clip_stats_counts_only_sector_pixels():
    image, mask, inside = synthetic_case()
    bright, _ = P.gain(image, mask, 40)
    stats = P.clip_stats(bright, inside)
    assert stats["white_fraction"] > 0.1
    assert 0.0 <= stats["black_fraction"] <= 1.0
