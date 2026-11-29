from collections import deque
from operator import index

import numpy as np

from aeromatch.retrain.sequence import shortlist_indices, solve_sequence


class CausalSequenceSelector:
    def __init__(
        self,
        lookback=4,
        limit=10,
        position_radius_m=2.0,
        heading_radius_rad=np.deg2rad(15),
        motion_weight=0.15,
        translation_sigma_m=1.0,
        heading_sigma_rad=np.deg2rad(15),
        temperature=1.0,
    ):
        lookback = index(lookback)
        limit = index(limit)
        if lookback < 0 or limit < 1:
            raise ValueError("Lookback must be nonnegative and shortlist limit must be positive")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive and finite")
        self._shortlist_options = (limit, position_radius_m, heading_radius_rad)
        self._solver_options = {
            "motion_weight": motion_weight,
            "translation_sigma_m": translation_sigma_m,
            "heading_sigma_rad": heading_sigma_rad,
        }
        shortlist_indices(np.empty((0, 3)), np.empty(0), *self._shortlist_options)
        solve_sequence([], [], [], **self._solver_options)
        self._temperature = temperature
        self._history = deque(maxlen=lookback + 1)

    @property
    def history_size(self):
        return len(self._history)

    def select(self, poses_en_yaw, raw_scores, motion_forward_left_ccw, *, break_before=False):
        poses = np.asarray(poses_en_yaw, dtype=float)
        scores = np.asarray(raw_scores, dtype=float)
        kept = shortlist_indices(poses, scores, *self._shortlist_options)
        if break_before or not kept or motion_forward_left_ccw is None:
            self._history.clear()
        if not kept:
            return None

        motion = None
        if self._history and self._history.maxlen > 1:
            motion = np.array(motion_forward_left_ccw, dtype=float, copy=True)
            if motion.shape != (3,) or not np.isfinite(motion).all():
                raise ValueError("Expected finite forward, left and heading motion")
        shortlisted_scores = (scores[kept] - scores[kept[0]]) / self._temperature
        self._history.append((poses[kept], shortlisted_scores, motion))

        if len(self._history) == 1 or self._solver_options["motion_weight"] == 0:
            return kept[0]
        pose_windows, score_windows, motion_windows = zip(*self._history)
        path = solve_sequence(pose_windows, score_windows, [None, *motion_windows[1:]], **self._solver_options)
        return kept[path[-1]]
