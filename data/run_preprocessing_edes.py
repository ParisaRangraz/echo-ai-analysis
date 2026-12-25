"""
run_preprocessing_edes.py

Build the ED + ES cache used for stage 6 (external validation), in a separate
folder: data/processed_edes/. The original ED-only cache in data/processed/ is
not touched, so every earlier experiment stays reproducible.

Training and validation only. The CAMUS test split is never preprocessed here.
"""

import os

from preprocess import SCRIPT_DIR, preprocess_split

OUT_ROOT = os.path.join(SCRIPT_DIR, "processed_edes")

for split in ("training", "validation"):
    for view in ("2CH", "4CH"):
        for phase in ("ED", "ES"):
            preprocess_split(split, view=view, phase=phase, out_root=OUT_ROOT)
