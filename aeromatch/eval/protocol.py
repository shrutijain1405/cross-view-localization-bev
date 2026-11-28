from collections import deque
import math

import numpy as np
from pyquaternion import Quaternion
from torch.utils.data import IterableDataset, default_collate, get_worker_info


class PeriodicSchedule:
    def __init__(self, period_s, tolerance_s=0.002):
        if period_s <= 0 or not 0 <= tolerance_s < period_s:
            raise ValueError("Invalid schedule period or tolerance")
        self.period = float(period_s)
        self.tolerance = float(tolerance_s)
        self.start = None
        self.next_index = 0
        self.previous = None

    def due(self, timestamp):
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("Non-finite timestamp")
        if self.previous is not None and timestamp <= self.previous:
            raise ValueError("Timestamps must increase strictly")
        self.previous = timestamp
        if self.start is None:
            self.start = timestamp
        deadline = self.start + self.next_index * self.period
        if timestamp + self.tolerance < deadline:
            return False
        self.next_index = max(self.next_index + 1,
                              math.floor((timestamp-self.start+self.tolerance)/self.period) + 1)
        return True


def temporal_windows(samples, size, rate_hz, max_gap_s=0.15, tolerance_s=0.002, stats=None):
    if size < 1:
        raise ValueError("Window size must be positive")
    stats = stats if stats is not None else {}
    stats.update(input_samples=0, windows=0, discontinuities=0, samples_without_full_context=0,
                 eligible_but_not_scheduled=0)
    buffer = deque(maxlen=size)
    schedule = PeriodicSchedule(1.0/rate_hz, tolerance_s)
    previous = None
    for sample in samples:
        timestamp = float(sample["image_timestamp"])
        index = int(sample["source_index"])
        trajectory = int(sample["traj_num"])
        if previous is not None:
            pt, pi, ptraj = previous
            if trajectory == ptraj and timestamp <= pt:
                raise ValueError("Image timestamps must increase within a trajectory")
            if trajectory != ptraj or index != pi+1 or timestamp-pt > max_gap_s:
                buffer.clear()
                schedule = PeriodicSchedule(1.0/rate_hz, tolerance_s)
                stats["discontinuities"] += 1
        previous = timestamp, index, trajectory
        stats["input_samples"] += 1
        buffer.append(sample)
        if len(buffer) < size:
            stats["samples_without_full_context"] += 1
            continue
        if schedule.due(timestamp):
            stats["windows"] += 1
            batch = default_collate(list(buffer))
            batch["segment_id"] = stats["discontinuities"]
            yield batch
        else:
            stats["eligible_but_not_scheduled"] += 1


class EvaluationWindows(IterableDataset):
    def __init__(self, dataset, settings):
        super().__init__()
        if len(dataset.traj_paths) != 1:
            raise ValueError("Use one trajectory per fresh evaluation model")
        self.dataset = dataset
        self.settings = settings
        self.stats = {}

    def __iter__(self):
        if get_worker_info() is not None:
            raise RuntimeError("EvaluationWindows requires num_workers=0")
        self.dataset.create_generators()
        self.dataset.traj_num = 0
        cfg = self.settings["eval"]
        return temporal_windows(self.dataset.generators[0], self.settings["training"]["batch_size"],
                                cfg["matching_rate_hz"], cfg.get("max_frame_gap_s", 0.15),
                                cfg.get("schedule_tolerance_s", 0.002), self.stats)


def relative_motion(previous, current):
    previous = np.asarray(previous, dtype=float)
    current = np.asarray(current, dtype=float)
    if previous.ndim != 1 or current.ndim != 1 or min(previous.size, current.size) < 7:
        raise ValueError("Odometry poses must contain a position and quaternion")
    if not np.isfinite(np.r_[previous[:7], current[:7]]).all():
        raise ValueError("Non-finite odometry pose")
    if min(np.linalg.norm(previous[3:7]), np.linalg.norm(current[3:7])) == 0:
        raise ValueError("Zero odometry quaternion")
    p = Quaternion(previous[[6, 3, 4, 5]]).normalised
    c = Quaternion(current[[6, 3, 4, 5]]).normalised
    translation = p.rotation_matrix.T @ (current[:3] - previous[:3])
    rotation = Quaternion(matrix=p.rotation_matrix.T @ c.rotation_matrix).normalised
    return translation, rotation


def propagate_prior(east_north, yaw, translation, rotation):
    r = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    north_east = r @ np.asarray(translation[:2])
    next_yaw = float((yaw + rotation.yaw_pitch_roll[0] + np.pi) % (2*np.pi) - np.pi)
    return np.asarray(east_north, dtype=float).reshape(2) + north_east[::-1], next_yaw
