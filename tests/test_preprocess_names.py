"""
test_preprocess_names.py

Tests for the file names of the cached samples (data/preprocess.py).
They use made-up patient ids, so they need no dataset and no PyTorch.

The names matter because three things read them: earlier experiments expect the
original ED names, CamusDataset filters by view on the name, and the label
fraction subsets group files into patients by the name.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

from preprocess import cache_name
from subsets import indices_for_patients, patient_of, select_patients


def test_ed_keeps_the_original_name():
    # Why: earlier experiments must still find exactly the files they used.
    assert cache_name("patient0001", "4CH") == "patient0001_4CH.npz"
    assert cache_name("patient0001", "4CH", "ED") == "patient0001_4CH.npz"


def test_es_gets_its_own_name_and_stays_out_of_the_view_filter():
    name = cache_name("patient0001", "4CH", "ES")
    assert name == "patient0001_4CH_ES.npz"
    # Why: CamusDataset(view="4CH") selects files containing "_4CH.". ED matches,
    # ES does not, so the per-view validation Dice stays ED-only and comparable
    # with stages 3 to 5.
    assert "_4CH." in cache_name("patient0001", "4CH", "ED")
    assert "_4CH." not in name


def test_ed_and_es_of_a_patient_stay_together_in_a_subset():
    names = [cache_name(f"patient{i:04d}", view, phase)
             for i in range(1, 21) for view in ("2CH", "4CH") for phase in ("ED", "ES")]
    patients = select_patients(names, 0.1)
    chosen = indices_for_patients(names, patients)
    # Why: a "10 %" run must hold all four images of each chosen patient
    # (2 views x 2 phases) and nothing from any other patient.
    assert len(patients) == 2
    assert len(chosen) == 8
    assert {patient_of(names[i]) for i in chosen} == set(patients)
