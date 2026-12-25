"""
preprocess.py

Loads, resizes, and caches CAMUS patient data to disk as .npz files
(one per patient per view), so training scripts don't need to re-read
and re-resize the raw NIfTI files every time they run.
"""

import os
import numpy as np

from loader import load_patient_frame, resize_image, read_patient_list

#OUTPUT_ROOT = "processed"  # will create processed/training/, processed/validation/, etc.
# __file__ is the path to preprocess.py itself.
# os.path.dirname(__file__) gives the folder that file is in (data/),
# regardless of which folder you ran the script from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_ROOT = os.path.join(SCRIPT_DIR, "processed")

def cache_name(patient_id, view, phase="ED"):
    """File name of one cached sample."""
    # Why: the ED files keep their original name ("patient0001_4CH.npz") so every
    # earlier experiment still finds exactly the files it was trained on. Any
    # other phase carries the phase in its name ("patient0001_4CH_ES.npz"), so it
    # cannot overwrite the ED file of the same patient and view.
    suffix = "" if phase == "ED" else f"_{phase}"
    return f"{patient_id}_{view}{suffix}.npz"


def preprocess_one_patient(patient_id, view="4CH", phase="ED", target_size=(256, 256)):
    """
    Load, resize, and normalize one patient's frame and mask.

    Returns:
        img_resized (np.ndarray): normalized image, values in [0, 1]
        gt_resized (np.ndarray): mask, integer class labels (0-3)
    """
    img_arr, gt_arr = load_patient_frame(patient_id, view=view, phase=phase)

    img_resized = resize_image(img_arr, target_size=target_size, is_mask=False)
    gt_resized = resize_image(gt_arr, target_size=target_size, is_mask=True)

    # Normalize image pixel values from [0, 255] to [0, 1].
    # We do NOT normalize the mask -- its values are class labels, not intensities.
    img_normalized = img_resized.astype(np.float32) / 255.0

    return img_normalized, gt_resized

def preprocess_split(subgroup_name, view="4CH", phase="ED", target_size=(256, 256),
                     out_root=OUTPUT_ROOT):
    """
    Preprocess every patient in a split and save each as a .npz file.

    The view is part of the filename, so 2CH and 4CH can live side by side
    in the same folder and be trained on together.

    out_root: where the split folders are written. The default is the original
    ED-only cache; the ED + ES cache for stage 6 goes to a separate folder so the
    original one stays exactly as the earlier experiments used it.
    """
    patient_ids = read_patient_list(subgroup_name)
    out_dir = os.path.join(out_root, subgroup_name)
    os.makedirs(out_dir, exist_ok=True)

    for i, pid in enumerate(patient_ids):
        img, mask = preprocess_one_patient(pid, view=view, phase=phase, target_size=target_size)

        save_path = os.path.join(out_dir, cache_name(pid, view, phase))
        np.savez(save_path, image=img, mask=mask)

        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(patient_ids)} patients ({view}, {phase})...")

    print(f"Done. Saved {len(patient_ids)} patients ({view}, {phase}) to {out_dir}")