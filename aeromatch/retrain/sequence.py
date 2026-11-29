import operator

import numpy as np

from aeromatch.eval.metrics import wrap_angle


def _pose_scores(poses, scores):
    poses = np.asarray(poses, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError("Poses must have shape (N, 3)")
    if scores.shape != (len(poses),):
        raise ValueError("Scores must have shape (N,)")
    if not np.isfinite(poses).all() or not np.isfinite(scores).all():
        raise ValueError("Poses and scores must be finite")
    return poses, scores


def shortlist_indices(poses, scores, limit, position_radius_m, heading_radius_rad):
    poses, scores = _pose_scores(poses, scores)
    limit = operator.index(limit)
    radii = np.asarray([position_radius_m, heading_radius_rad], dtype=float)
    if limit < 0 or not np.isfinite(radii).all() or (radii < 0).any():
        raise ValueError("Shortlist limit and radii must be nonnegative and finite")

    kept = []
    for candidate in np.argsort(-scores, kind="stable"):
        if len(kept) == limit:
            break
        if kept:
            delta = poses[kept] - poses[candidate]
            nearby_positions = np.linalg.norm(delta[:, :2], axis=1) <= radii[0]
            nearby_headings = np.abs(wrap_angle(delta[:, 2])) <= radii[1]
            if np.any(nearby_positions & nearby_headings):
                continue
        kept.append(int(candidate))
    return kept


def _huber(residual):
    clipped = np.minimum(residual, 1.0)
    return 0.5 * clipped**2 + (residual - clipped)


def _motion_cost(previous, current, motion, translation_sigma_m, heading_sigma_rad):
    yaw = previous[:, 2]
    forward, left, counterclockwise_turn = motion
    expected_east = forward * np.sin(yaw) - left * np.cos(yaw)
    expected_north = forward * np.cos(yaw) + left * np.sin(yaw)
    expected_position = previous[:, :2] + np.column_stack((expected_east, expected_north))
    translation_error = current[None, :, :2] - expected_position[:, None, :]
    translation_residual = np.linalg.norm(translation_error, axis=2) / translation_sigma_m
    heading_error = wrap_angle(current[None, :, 2] - yaw[:, None] + counterclockwise_turn)
    heading_residual = np.abs(heading_error) / heading_sigma_rad
    return _huber(translation_residual) + _huber(heading_residual)


def solve_sequence(
    pose_windows, score_windows, motion_windows, *, motion_weight, translation_sigma_m, heading_sigma_rad
):
    if not len(pose_windows) == len(score_windows) == len(motion_windows):
        raise ValueError("Pose, score and motion sequences must have the same length")
    parameters = np.asarray([motion_weight, translation_sigma_m, heading_sigma_rad], dtype=float)
    if not np.isfinite(parameters).all() or motion_weight < 0 or (parameters[1:] <= 0).any():
        raise ValueError("Motion weight must be nonnegative and motion scales must be positive and finite")
    if not len(pose_windows):
        return []
    if motion_windows[0] is not None:
        raise ValueError("The first window must have no incoming motion")

    windows = [_pose_scores(poses, scores) for poses, scores in zip(pose_windows, score_windows)]
    if any(not len(poses) for poses, _ in windows):
        raise ValueError("Each window in a segment must have at least one pose")
    motions = np.asarray(motion_windows[1:], dtype=float)
    if len(windows) > 1 and (motions.shape != (len(windows) - 1, 3) or not np.isfinite(motions).all()):
        raise ValueError("Each subsequent window must have finite forward, left and heading motion")
    if motion_weight == 0:
        return [int(np.argmax(scores)) for _, scores in windows]

    previous_poses, path_scores = windows[0]
    backpointers = []
    for (poses, scores), motion in zip(windows[1:], motions):
        cost = _motion_cost(previous_poses, poses, motion, translation_sigma_m, heading_sigma_rad)
        transitions = path_scores[:, None] - motion_weight * cost
        parents = np.argmax(transitions, axis=0)
        path_scores = scores + transitions[parents, np.arange(len(poses))]
        backpointers.append(parents)
        previous_poses = poses

    chosen = [int(np.argmax(path_scores))]
    for parents in reversed(backpointers):
        chosen.append(int(parents[chosen[-1]]))
    return chosen[::-1]
