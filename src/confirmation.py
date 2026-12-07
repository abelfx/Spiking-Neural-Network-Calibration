"""One-sided confirmation of a single frozen calibration candidate."""

from __future__ import annotations

from dataclasses import dataclass
from math import log, sqrt

import numpy as np


@dataclass(frozen=True)
class Confirmation:
    n_units: int
    mean_drop: float
    upper_drop: float
    checkpoint_spikes: int
    candidate_spikes: int
    accepted: bool


def assess_candidate(checkpoint, candidate, *, max_drop, alpha, groups=None):
    """Assess (spikes, correct mask) pairs on a fresh confirmation sample.

    The unit is a recording by default. With groups, independent groups are
    weighted equally and recordings within a group may be dependent.
    The candidate and analysis must be fixed before this sample is scored.
    """
    if not 0 <= max_drop <= 1 or not 0 < alpha < 1:
        raise ValueError("Require 0 <= max_drop <= 1 and 0 < alpha < 1")
    checkpoint_spikes, checkpoint_correct = checkpoint
    candidate_spikes, candidate_correct = candidate
    baseline = np.asarray(checkpoint_correct)
    calibrated = np.asarray(candidate_correct)
    if (
        baseline.ndim != 1
        or not baseline.size
        or baseline.shape != calibrated.shape
        or baseline.dtype != np.bool_
        or calibrated.dtype != np.bool_
    ):
        raise ValueError("Expected aligned, nonempty boolean correctness vectors")

    differences = baseline.astype(np.float64) - calibrated
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != differences.shape or groups.dtype.kind not in "iuUS":
            raise ValueError("Expected one integer or string group ID per recording")
        _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
        differences = np.bincount(ids, weights=differences) / counts

    n_units = differences.size
    mean_drop = float(differences.mean())
    upper_drop = 1.0
    if n_units >= 2:
        # Maurer & Pontil (2009), Theorem 4, rescaled from [0, 1] to [-1, 1].
        log_term = log(2) - log(alpha)
        variance = float(differences.var(ddof=1))
        allowance = sqrt(2 * variance * log_term / n_units) + 14 * log_term / (3 * (n_units - 1))
        upper_drop = min(1.0, mean_drop + allowance)

    return Confirmation(
        n_units=n_units,
        mean_drop=mean_drop,
        upper_drop=upper_drop,
        checkpoint_spikes=checkpoint_spikes,
        candidate_spikes=candidate_spikes,
        accepted=upper_drop <= max_drop and candidate_spikes < checkpoint_spikes,
    )
