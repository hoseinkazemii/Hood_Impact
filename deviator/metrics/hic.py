"""HIC15 from an acceleration history in g. NumPy only, no torch.

Kept dependency-free on purpose: the solver-side tooling (data_generation/hood) runs where
torch is not installed and must compute HIC exactly as the model-side tooling does.

``batched_hic`` searches every admissible window pair. (The ``compute_hic`` of
data_generation/hood/postprocess.py, which the generation logs record, evaluates only the
longest admissible window per start, so it can be far too low; use this one for analysis.)
"""

import numpy as np


def batched_hic(times, acceleration, window=.015):
    """Exact trapezoidal HIC over all admissible pairs on a shared time grid."""
    times = np.asarray(times, float)
    a = np.asarray(acceleration, float)
    if a.shape[-1] != len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Acceleration and strictly increasing times must align")
    integral = np.concatenate((np.zeros((*a.shape[:-1], 1)), np.cumsum(
        .5 * (a[..., 1:] + a[..., :-1]) * np.diff(times), axis=-1)), axis=-1)
    best = np.zeros(a.shape[:-1])
    for lag in range(1, len(times)):
        duration = times[lag:] - times[:-lag]
        valid = duration <= window
        if not valid.any():
            break
        mean = (integral[..., lag:] - integral[..., :-lag])[..., valid] / duration[valid]
        best = np.maximum(best, (np.maximum(mean, 0)**2.5 * duration[valid]).max(axis=-1))
    return best
