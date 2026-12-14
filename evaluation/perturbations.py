"""
perturbations.py

Controlled changes to a B-mode echo image, used to measure how a trained
segmentation model degrades when the image looks different from the training
data (stage 5 of the v2 experiments).

IMPORTANT LIMIT. Only the final, log-compressed, scan-converted image is
available -- not RF or envelope data. Every function here is therefore a
physically motivated approximation applied in the display domain, not a
simulation of image formation.

Working assumption (not calibrated against the scanner): the normalised gray
level I in [0, 1] is linear in decibels with an effective dynamic range of
60 dB and white (I = 1) as the 0 dB reference:

    level_dB = DR0 * (I - 1)          so 0.1 gray units = 6 dB

All "dB" values below are nominal under that assumption. For orientation: in
the CAMUS validation images the myocardium sits near gray level 0.39 (about
37 dB below white) and the blood pool near 0.26 (about 44 dB below white), so
noise, clutter and reverberation levels are chosen around those values.

Geometry. In the preprocessed CAMUS images (256 x 256) the sector apex is at
row 0, column 127.5 in every image, so depth is taken as the distance from the
apex divided by 255 (0 at the probe, about 1 at the deepest point), and the
beam angle as the angle from the vertical through the apex.

Every function takes and returns (image, mask). Intensity and artifact
perturbations leave the mask unchanged: the anatomy is the same, only harder
to see. Geometric perturbations transform image and mask together. Pixels
outside the imaging sector stay exactly zero.
"""

import numpy as np
from scipy import ndimage

DR0 = 60.0                  # assumed effective dynamic range, dB
SIZE = 256
APEX_ROW, APEX_COL = 0.0, 127.5
MAX_DEPTH_PX = 255.0

LV, MYO, LA = 1, 2, 3


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------

def depth_and_angle(shape=(SIZE, SIZE)):
    """Depth (0 at the apex, about 1 at the bottom) and beam angle in degrees."""
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    dy = rows - APEX_ROW
    dx = cols - APEX_COL
    depth = np.sqrt(dx ** 2 + dy ** 2) / MAX_DEPTH_PX
    angle = np.degrees(np.arctan2(dx, dy))
    return depth, angle


def sector_mask(image):
    """
    True inside the imaging sector.

    Blood can be exactly zero inside the sector, so "non-zero" is not enough.
    The sector is convex along every row, so each row is filled between its
    first and last non-zero pixel.
    """
    nonzero = image > 0
    inside = np.zeros_like(nonzero)
    for r in range(image.shape[0]):
        cols = np.flatnonzero(nonzero[r])
        if cols.size:
            inside[r, cols[0]:cols[-1] + 1] = True
    return inside


def sector_half_angle(inside):
    """Half opening angle of the sector in degrees, measured from the mask."""
    _, angle = depth_and_angle(inside.shape)
    if not inside.any():
        return 0.0
    return float(np.percentile(np.abs(angle[inside]), 99.5))


# --------------------------------------------------------------------------
# Domain conversions (under the DR0 assumption)
# --------------------------------------------------------------------------

def to_db(image):
    return DR0 * (image - 1.0)


def from_db(level_db):
    return np.clip(1.0 + level_db / DR0, 0.0, 1.0)


def to_power(image):
    return 10.0 ** (to_db(image) / 10.0)


def from_power(power):
    return from_db(10.0 * np.log10(np.maximum(power, 1e-12)))


def to_amplitude(image):
    return 10.0 ** (to_db(image) / 20.0)


def from_amplitude(amplitude):
    return from_db(20.0 * np.log10(np.maximum(amplitude, 1e-6)))


def _finish(new_image, image, inside):
    """Clip to [0, 1] and keep everything outside the sector at zero."""
    out = np.clip(new_image, 0.0, 1.0).astype(np.float32)
    out[~inside] = 0.0
    return out


def clip_stats(image, inside=None):
    """Share of sector pixels at the black and white limits (reported per run)."""
    if inside is None:
        inside = sector_mask(image)
    n = max(int(inside.sum()), 1)
    return {"black_fraction": float((image[inside] <= 0.0).sum() / n),
            "white_fraction": float((image[inside] >= 1.0).sum() / n)}


# --------------------------------------------------------------------------
# Intensity perturbations (mask unchanged)
# --------------------------------------------------------------------------

def gain(image, mask, gain_db, rng=None):
    """Overall gain: a constant offset in the log domain."""
    inside = sector_mask(image)
    return _finish(image + gain_db / DR0, image, inside), mask


def tgc(image, mask, slope_db, rng=None):
    """
    Wrong time-gain compensation: a ramp along radial depth.
    slope_db > 0 darkens the far field by that many dB at full depth
    (attenuation under-compensated); slope_db < 0 brightens it.
    """
    inside = sector_mask(image)
    depth, _ = depth_and_angle(image.shape)
    return _finish(image - (slope_db / DR0) * depth, image, inside), mask


DR_PIVOT = 0.35            # gray level kept fixed when the dynamic range changes


def dynamic_range(image, mask, new_dr_db, rng=None, pivot=DR_PIVOT):
    """
    Re-display with another dynamic range.

    The mapping from dB to gray level gets steeper (smaller range, more
    contrast) or flatter (larger range). On a scanner the top of the range
    stays fixed, which with these images would turn most tissue black at 30 dB
    (typical myocardium sits near gray level 0.39, about 37 dB below white);
    an operator would raise the gain at the same time. To change contrast
    without also changing overall brightness, the level `pivot` (close to
    typical tissue brightness in CAMUS) is kept fixed instead of white:

        I' = pivot + (DR0 / new_DR) * (I - pivot)
    """
    inside = sector_mask(image)
    return _finish(pivot + (DR0 / new_dr_db) * (image - pivot), image, inside), mask


def reduced_snr(image, mask, floor_db, rng=None, depth_rise_db=12.0):
    """
    Electronic noise. A circular complex Gaussian noise field is added to the
    signal amplitude (so the noise envelope is Rayleigh). The noise floor is
    floor_db below white at the probe and rises by depth_rise_db at full depth,
    as it does when TGC amplifies the far field.
    """
    rng = rng or np.random.default_rng(0)
    inside = sector_mask(image)
    depth, _ = depth_and_angle(image.shape)
    noise_power = 10.0 ** ((-floor_db + depth_rise_db * depth) / 10.0)

    real = ndimage.gaussian_filter(rng.standard_normal(image.shape), 1.0)
    imag = ndimage.gaussian_filter(rng.standard_normal(image.shape), 1.0)
    scale = np.sqrt(2.0 * real.var())            # unit mean power after smoothing
    noise = (real + 1j * imag) / scale * np.sqrt(noise_power)

    amplitude = np.abs(to_amplitude(image) + noise)
    return _finish(from_amplitude(amplitude), image, inside), mask


def _polar_blur(power, sigma_radial_px, sigma_angle_deg, n_r=384, n_theta=384,
                max_angle=60.0):
    """
    Gaussian blur of a power image along depth and/or beam angle.

    The image is resampled to (depth, angle), blurred there, and resampled back.
    A constant angular width becomes a lateral width that grows with depth,
    which is how a sector probe behaves. To avoid the small loss of sharpness
    from the two resamplings, the original is multiplied by the RATIO of the
    blurred to the unblurred round trip (a ratio keeps the power positive).
    """
    radii = np.linspace(0.0, 1.05 * MAX_DEPTH_PX, n_r)
    thetas = np.radians(np.linspace(-max_angle, max_angle, n_theta))
    rr, tt = np.meshgrid(radii, thetas, indexing="ij")
    src_rows = APEX_ROW + rr * np.cos(tt)
    src_cols = APEX_COL + rr * np.sin(tt)
    polar = ndimage.map_coordinates(power, [src_rows, src_cols], order=1, mode="constant")

    sigma_r = sigma_radial_px / (radii[1] - radii[0])
    sigma_t = sigma_angle_deg / (2.0 * max_angle / (n_theta - 1))
    blurred = ndimage.gaussian_filter(polar, [sigma_r, sigma_t], mode="nearest")

    rows, cols = np.mgrid[0:power.shape[0], 0:power.shape[1]].astype(np.float32)
    dy, dx = rows - APEX_ROW, cols - APEX_COL
    r_idx = np.sqrt(dx ** 2 + dy ** 2) / (radii[1] - radii[0])
    t_idx = (np.arctan2(dx, dy) - thetas[0]) / (thetas[1] - thetas[0])
    back_blurred = ndimage.map_coordinates(blurred, [r_idx, t_idx], order=1, mode="nearest")
    back_plain = ndimage.map_coordinates(polar, [r_idx, t_idx], order=1, mode="nearest")
    ratio = np.clip(back_blurred / np.maximum(back_plain, 1e-9), 0.0, 1e3)
    return np.maximum(power * ratio, 1e-12)


FWHM_TO_SIGMA = 1.0 / 2.3548


def lateral_blur(image, mask, fwhm_deg, rng=None):
    """
    Loss of lateral resolution (wider beam, aberration-like): Gaussian blur of
    the given angular FWHM, applied to power before log compression.
    """
    inside = sector_mask(image)
    power = _polar_blur(to_power(image), 0.0, fwhm_deg * FWHM_TO_SIGMA)
    return _finish(from_power(power), image, inside), mask


def axial_blur(image, mask, fwhm_px, rng=None):
    """
    Loss of axial resolution (lower bandwidth / frequency): Gaussian blur of the
    given FWHM in pixels along depth, applied to power before log compression.
    Together with lateral_blur this coarsens the speckle grain.
    """
    inside = sector_mask(image)
    power = _polar_blur(to_power(image), fwhm_px * FWHM_TO_SIGMA, 0.0)
    return _finish(from_power(power), image, inside), mask


def speckle_smoothing(image, mask, strength, rng=None, sigma_px=1.5):
    """
    Speckle-reduction post-processing (vendor filters, compounding): blend the
    image with a locally averaged version. strength = 0 leaves the image
    unchanged, 1 replaces it by the smoothed one. Only reduction is modelled:
    for fully developed speckle the contrast is fixed, so no scanner setting
    increases it.
    """
    inside = sector_mask(image)
    smooth = from_power(ndimage.gaussian_filter(to_power(image), sigma_px))
    return _finish((1.0 - strength) * image + strength * smooth, image, inside), mask


def haze(image, mask, level_db, rng=None, decay=0.3):
    """
    Near-field clutter / haze: clutter power added to signal power.
    level_db is the clutter level below white at the probe; it decays with
    depth as exp(-depth / decay). Fills the blood pool and lowers contrast.
    """
    inside = sector_mask(image)
    depth, _ = depth_and_angle(image.shape)
    clutter = 10.0 ** (-level_db / 10.0) * np.exp(-depth / decay)
    return _finish(from_power(to_power(image) + clutter), image, inside), mask


# --------------------------------------------------------------------------
# Artifact perturbations (mask unchanged)
# --------------------------------------------------------------------------

def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def shadow(image, mask, drop_db, rng=None, width_deg=5.0):
    """
    Acoustic shadow behind an attenuating structure (rib, lung): an angular
    wedge with soft edges that starts gradually at a random depth and deepens
    further with depth. drop_db is the reduction at full depth on the centre
    line of the shadow.
    """
    rng = rng or np.random.default_rng(0)
    inside = sector_mask(image)
    depth, angle = depth_and_angle(image.shape)
    half = sector_half_angle(inside)
    centre = rng.uniform(-0.7 * half, 0.7 * half)
    start = rng.uniform(0.10, 0.40)

    across = np.exp(-0.5 * ((angle - centre) / width_deg) ** 2)
    onset = _smoothstep((depth - start) / 0.10)
    along = 0.6 + 0.4 * np.clip((depth - start) / max(1.0 - start, 1e-6), 0.0, 1.0)
    return _finish(image - (drop_db / DR0) * across * onset * along, image, inside), mask


def dropout(image, mask, extent_deg, rng=None, smooth_px=2.5):
    """
    Wall dropout: part of the left-ventricular wall loses its echo and sinks
    to the brightness of the blood pool, as happens where the wall is parallel
    to the beam. extent_deg is the angular extent of the missing wall seen
    from the LV centre.

    Only the LOCAL MEAN brightness above the blood level is removed; the fine
    speckle texture stays, so the region looks like blood, not like a flat
    gray patch. The change is darken-only. The reference mask is used only to
    place the artifact; it is not changed and the model never sees it.
    """
    rng = rng or np.random.default_rng(0)
    inside = sector_mask(image)
    lv = mask == LV
    wall = mask == MYO
    if not lv.any() or not wall.any():
        return image.copy(), mask

    centre_r, centre_c = ndimage.center_of_mass(lv)
    rows, cols = np.mgrid[0:image.shape[0], 0:image.shape[1]].astype(np.float32)
    around = np.degrees(np.arctan2(cols - centre_c, rows - centre_r))

    # The walls lie to the left and right of the cavity. The artifact goes on
    # the side whose wall is brighter: a wall that is already as dark as the
    # blood has nothing left to lose, so nothing would change there.
    def side_brightness(side):
        d = (around - side + 180.0) % 360.0 - 180.0
        part = wall & (np.abs(d) < 60.0)
        return float(image[part].mean()) if part.any() else -1.0

    side = max((-90.0, 90.0), key=side_brightness)
    wall_centre = side + rng.uniform(-20.0, 20.0)
    diff = (around - wall_centre + 180.0) % 360.0 - 180.0
    window = _smoothstep((extent_deg / 2.0 - np.abs(diff)) / 16.0 + 0.5)

    # The wall and a margin outside it (the outer border fades as well).
    band = ndimage.binary_dilation(wall, iterations=8).astype(np.float32)
    weight = np.clip(ndimage.gaussian_filter(band * window, 5.0), 0.0, 1.0)

    blood_level = float(np.median(image[lv]))
    local_mean = ndimage.gaussian_filter(image, smooth_px)
    excess = np.maximum(local_mean - blood_level, 0.0)
    # Never darker than the dark end of the blood pool (and never brighter
    # than the original), so no black specks are left behind.
    floor = np.minimum(image, float(np.percentile(image[lv], 10)))
    return _finish(np.maximum(image - weight * excess, floor), image, inside), mask


def reverberation(image, mask, level_db, rng=None, spacing=0.11, repeats=4,
                  width_deg=18.0, thickness=0.010):
    """
    Reverberation-like artifact: the echo of a strong near-field reflector
    bouncing between it and the probe shows up as bright bands at equal depth
    steps, each repeat 6 dB weaker than the one before. The bands cover a
    limited range of beam angles with soft edges and carry a speckle-like
    texture. They are added in power.

    level_db is the mean level of the FIRST band relative to the median
    brightness of the part of the image the bands cross (+6 = 6 dB brighter
    than the typical pixel there). A relative level is used because the images differ a lot
    in overall brightness: a fixed absolute level is obvious in a dark image
    and invisible in a bright one. Appearance-level approximation only, not a
    simulation of multiple reflection.
    """
    rng = rng or np.random.default_rng(0)
    inside = sector_mask(image)
    depth, angle = depth_and_angle(image.shape)
    lv = mask == LV
    if lv.any():
        # Reverberation is seen where it falls into the dark cavity, so the
        # bands are centred near the beam through the cavity (mask used for
        # placement only, as in dropout).
        centre = float(np.median(angle[lv])) + rng.uniform(-8.0, 8.0)
    else:
        half = sector_half_angle(inside)
        centre = rng.uniform(-0.5 * half, 0.5 * half)
    across = np.exp(-0.5 * ((angle - centre) / width_deg) ** 2)

    # Exponentially distributed power with a short correlation length (speckle).
    real = ndimage.gaussian_filter(rng.standard_normal(image.shape), 1.2)
    imag = ndimage.gaussian_filter(rng.standard_normal(image.shape), 1.2)
    texture = (real ** 2 + imag ** 2) / (2.0 * real.var())

    # Reference: typical brightness of the part of the image the bands cross.
    region = inside & (across > 0.5) & (depth < (repeats + 0.5) * spacing)
    reference_db = float(np.median(to_db(image[region]))) if region.any() else -DR0
    extra = np.zeros(image.shape, dtype=np.float64)
    for k in range(1, repeats + 1):
        band = np.exp(-0.5 * ((depth - k * spacing) / thickness) ** 2)
        extra += 10.0 ** ((reference_db + level_db - 6.0 * (k - 1)) / 10.0) * band
    return _finish(from_power(to_power(image) + extra * across * texture), image, inside), mask


# --------------------------------------------------------------------------
# Geometric perturbations (image and mask transformed together)
# --------------------------------------------------------------------------

def _warp(image, mask, matrix):
    """
    Affine warp about the apex. `matrix` maps OUTPUT offsets from the apex to
    INPUT offsets. Image: linear interpolation; mask: nearest neighbour.
    """
    apex = np.array([APEX_ROW, APEX_COL])
    offset = apex - matrix @ apex
    new_image = ndimage.affine_transform(image, matrix, offset=offset, order=1,
                                         mode="constant", cval=0.0)
    new_mask = ndimage.affine_transform(mask, matrix, offset=offset, order=0,
                                        mode="constant", cval=0.0)
    return np.clip(new_image, 0.0, 1.0).astype(np.float32), new_mask.astype(mask.dtype)


def imaging_depth(image, mask, factor, rng=None):
    """
    Scale about the apex. factor < 1: the scanner depth was set deeper, so the
    heart is drawn smaller (the newly exposed far field is black, because no
    data exist for it). factor > 1: shallower setting, the heart is larger and
    its deepest part is cut off.
    """
    return _warp(image, mask, np.eye(2) / factor)


def inplane_rotation(image, mask, angle_deg, rng=None):
    """
    Rotation of the picture about the apex. This is an in-plane rotation of the
    displayed sector, NOT a simulation of tilting the probe in the body (which
    changes the imaged plane).
    """
    a = np.radians(angle_deg)
    matrix = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return _warp(image, mask, matrix)


def sector_width(image, mask, fraction, rng=None):
    """Narrower sector: everything beyond fraction * half-angle is removed."""
    if fraction >= 1.0:
        return image.copy(), mask.copy()
    inside = sector_mask(image)
    _, angle = depth_and_angle(image.shape)
    keep = np.abs(angle) <= fraction * sector_half_angle(inside)
    new_image = np.where(keep, image, 0.0).astype(np.float32)
    new_mask = np.where(keep, mask, 0).astype(mask.dtype)
    return new_image, new_mask


def pixel_resolution(image, mask, size, rng=None):
    """
    Store the image at size x size pixels and bring it back to the original
    grid. Matches a lower-resolution file format only; it does not turn a
    CAMUS image into an image from another dataset.
    """
    inside = sector_mask(image)
    scale = size / image.shape[0]
    low = ndimage.zoom(ndimage.gaussian_filter(image, 0.5 / scale), scale, order=1)
    back = ndimage.zoom(low, image.shape[0] / low.shape[0], order=1)
    back = back[:image.shape[0], :image.shape[1]]
    if back.shape != image.shape:
        padded = np.zeros_like(image)
        padded[:back.shape[0], :back.shape[1]] = back
        back = padded
    return _finish(back, image, inside), mask


# --------------------------------------------------------------------------
# Registry: every condition of the stage-5 robustness curves
# --------------------------------------------------------------------------

# name -> (function, levels, group, what the level means)
#
# dropout() and reverberation() above are NOT in this list. In the visual check
# on five validation images they were convincing in only 3 of 5 (dropout) and
# 1 of 5 (reverberation) cases, because their visibility depends on the image
# content. They are kept, with their tests, as documented attempts; they are
# not part of the stage-5 results.
PERTURBATIONS = {
    "gain":              (gain,              [-12, -6, 6, 12],     "intensity", "dB"),
    "tgc":               (tgc,               [-12, 6, 12, 18],     "intensity", "dB at full depth"),
    "dynamic_range":     (dynamic_range,     [75, 45, 30],         "intensity", "dB"),
    "reduced_snr":       (reduced_snr,       [60, 52, 44],         "intensity", "noise floor, dB below white"),
    "lateral_blur":      (lateral_blur,      [1, 2, 4],            "intensity", "FWHM, degrees"),
    "axial_blur":        (axial_blur,        [3, 6, 12],           "intensity", "FWHM, pixels"),
    "speckle_smoothing": (speckle_smoothing, [0.33, 0.67, 1.0],    "intensity", "blend strength"),
    "haze":              (haze,              [50, 44, 38],         "intensity", "clutter, dB below white"),
    "shadow":            (shadow,            [10, 20, 30],         "artifact",  "dB"),
    "imaging_depth":     (imaging_depth,     [0.55, 0.70, 0.85, 1.15, 1.30], "geometry", "scale factor"),
    "sector_width":      (sector_width,      [0.85, 0.70],         "geometry",  "fraction of half-angle"),
    "inplane_rotation":  (inplane_rotation,  [-15, -10, -5, 5, 10, 15], "geometry", "degrees"),
    "pixel_resolution":  (pixel_resolution,  [160, 112, 80],       "geometry",  "pixels per side"),
}


def conditions():
    """All (name, level) pairs, in a fixed order."""
    return [(name, level) for name, (_, levels, _, _) in PERTURBATIONS.items()
            for level in levels]


def apply(name, level, image, mask, seed=0):
    """
    Apply one perturbation. `seed` fixes the random part (noise field, where a
    shadow, dropout or reverberation falls), so every model is tested on the
    same pictures. Use a different seed per image (for example its index), so
    that the artifacts do not fall in the same place in every image.
    """
    function = PERTURBATIONS[name][0]
    rng = np.random.default_rng(seed)
    return function(np.asarray(image, dtype=np.float32), np.asarray(mask), level, rng=rng)
