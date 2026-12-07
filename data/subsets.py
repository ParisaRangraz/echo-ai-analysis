"""
subsets.py

Patient-level selection of a fraction of the training set, for label-efficiency
experiments.

Two properties matter and are tested in tests/test_subsets.py:

- Selection is by patient, never by file. Both views of a patient (2CH and 4CH)
  are either in the subset or out of it, so a "10 %" run really sees 10 % of the
  patients rather than a mix of half-patients.
- Subsets are nested. For one subset seed, the 10 % subset is contained in the
  25 % subset, which is contained in the 50 % subset, and so on. A learning
  curve built from them then measures the effect of adding patients, not the
  effect of drawing a different sample.

This module deliberately imports nothing beyond the standard library, so it can
be tested in the fast CI job without PyTorch.
"""

import random


def patient_of(file_name):
    """'patient0001_4CH.npz' -> 'patient0001'."""
    return file_name.split("_")[0]


def select_patients(file_names, fraction, subset_seed=0):
    """
    Choose a fraction of the patients present in file_names.

    Args:
        file_names: cached sample names, e.g. 'patient0001_4CH.npz'.
        fraction: share of patients to keep, in (0, 1].
        subset_seed: fixes the patient order. The same seed gives nested
            subsets across fractions; a different seed gives a different draw.

    Returns:
        Sorted list of the selected patient ids. At least one patient is
        always returned.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    patients = sorted({patient_of(name) for name in file_names})
    if not patients:
        raise ValueError("no patients found in file_names")

    order = list(patients)
    random.Random(subset_seed).shuffle(order)

    count = max(1, round(len(order) * fraction))
    return sorted(order[:count])


def indices_for_patients(file_names, patients):
    """Positions in file_names whose patient is in the given collection."""
    chosen = set(patients)
    return [i for i, name in enumerate(file_names) if patient_of(name) in chosen]
