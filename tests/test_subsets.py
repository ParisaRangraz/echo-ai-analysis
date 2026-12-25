"""
test_subsets.py

Tests for the patient-level training subsets used in label-efficiency runs.
They use made-up file names, so they need no dataset and no PyTorch.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

import pytest

from subsets import indices_for_patients, patient_of, select_patients


def make_names(n_patients):
    names = []
    for i in range(1, n_patients + 1):
        names.append(f"patient{i:04d}_2CH.npz")
        names.append(f"patient{i:04d}_4CH.npz")
    return names


def test_patient_of():
    assert patient_of("patient0042_4CH.npz") == "patient0042"


def test_full_fraction_keeps_every_patient():
    names = make_names(40)
    assert len(select_patients(names, 1.0)) == 40


def test_fraction_counts_patients_not_files():
    names = make_names(400)
    assert len(select_patients(names, 0.10)) == 40
    assert len(select_patients(names, 0.25)) == 100
    assert len(select_patients(names, 0.50)) == 200


def test_subsets_are_nested():
    names = make_names(400)
    s10 = set(select_patients(names, 0.10))
    s25 = set(select_patients(names, 0.25))
    s50 = set(select_patients(names, 0.50))
    s100 = set(select_patients(names, 1.0))
    assert s10 < s25 < s50 < s100


def test_both_views_of_a_patient_stay_together():
    names = make_names(100)
    chosen = select_patients(names, 0.25)
    idx = indices_for_patients(names, chosen)
    assert len(idx) == 2 * len(chosen)
    kept = [names[i] for i in idx]
    for patient in chosen:
        assert f"{patient}_2CH.npz" in kept
        assert f"{patient}_4CH.npz" in kept


def test_same_seed_is_deterministic_and_order_independent():
    names = make_names(100)
    assert select_patients(names, 0.25, subset_seed=3) == select_patients(
        list(reversed(names)), 0.25, subset_seed=3
    )


def test_different_seed_gives_a_different_draw():
    names = make_names(100)
    assert select_patients(names, 0.25, subset_seed=0) != select_patients(
        names, 0.25, subset_seed=1
    )


def test_at_least_one_patient():
    assert len(select_patients(make_names(5), 0.01)) == 1


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_invalid_fraction_is_rejected(bad):
    with pytest.raises(ValueError):
        select_patients(make_names(10), bad)
