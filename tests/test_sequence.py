from itertools import product

import numpy as np

from aeromatch.retrain.sequence import shortlist_indices, solve_sequence


def wrapped(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def huber(residual):
    residual = abs(residual)
    if residual <= 1:
        return 0.5 * residual**2
    return residual - 0.5


def path_cost(path, poses, scores, motions, weight, translation_sigma, heading_sigma):
    cost = sum(1 - scores[frame][index] for frame, index in enumerate(path))
    for frame in range(1, len(path)):
        previous = poses[frame - 1][path[frame - 1]]
        current = poses[frame][path[frame]]
        east, north = current[:2] - previous[:2]
        heading = previous[2]
        forward = np.sin(heading) * east + np.cos(heading) * north
        left = -np.cos(heading) * east + np.sin(heading) * north
        observed = motions[frame]
        translation_error = np.hypot(forward - observed[0], left - observed[1])
        heading_error = wrapped(previous[2] - current[2] - observed[2])
        cost += weight * (
            huber(translation_error / translation_sigma)
            + huber(heading_error / heading_sigma)
        )
    return cost


def test_shortlist_suppresses_same_poses_and_preserves_distinct_headings():
    poses = np.array([
        [4.0, 0.0, 0.1],
        [0.0, 0.0, np.pi - 0.03],
        [0.2, 0.0, -np.pi + 0.03],
        [0.2, 0.1, 0.0],
        [3.8, 0.1, 0.07],
        [7.0, 0.0, 0.0],
    ])
    scores = np.array([0.9, 0.9, 0.8, 0.8, 0.7, 0.6])
    selected = shortlist_indices(poses, scores, 3, 0.5, 0.15)
    assert list(selected) == [0, 1, 3]
    selected = shortlist_indices(poses, scores, 10, 0.5, 0.15)
    assert list(selected) == [0, 1, 3, 5]


def test_sequence_solution_matches_exhaustive_search():
    poses = [
        np.array([[0, 0, 0], [5, 0, 0]]),
        np.array([[0, 1, 0], [6, 1, 0]]),
        np.array([[0, 2, 0], [8, 2, 0]]),
        np.array([[0, 3, 0], [8, 3, 0]]),
    ]
    scores = [np.array(pair) for pair in [[0.90, 0.96], [0.80, 0.95], [0.94, 0.75], [0.90, 0.96]]]
    motions = [None, *[np.array([1, 0, 0])] * 3]
    weight, translation_sigma, heading_sigma = 0.65, 0.8, 0.2
    possible_paths = product(*(range(len(window)) for window in poses))
    expected = min(possible_paths, key=lambda path: path_cost(
        path, poses, scores, motions, weight, translation_sigma, heading_sigma
    ))
    actual = solve_sequence(
        poses, scores, motions, motion_weight=weight,
        translation_sigma_m=translation_sigma, heading_sigma_rad=heading_sigma,
    )
    assert expected == (0, 0, 0, 0)
    assert tuple(actual) == expected
    assert tuple(actual) != tuple(np.argmax(score) for score in scores)


def test_zero_motion_weight_uses_framewise_rank_and_first_index_for_exact_ties():
    poses = [
        np.array([[0, 0, 0], [10, 0, 1]]),
        np.array([[0, 1, 0], [10, 1, 1], [20, 1, 2]]),
        np.array([[0, 2, 0], [10, 2, 1]]),
    ]
    scores = [np.array([0.6, 0.6]), np.array([0.5, 0.7, 0.7]), np.array([0.4, 0.8])]
    motions = [None, np.array([99, -17, 2]), np.array([-44, 23, -2])]
    result = solve_sequence(
        poses, scores, motions, motion_weight=0,
        translation_sigma_m=1, heading_sigma_rad=1,
    )
    assert list(result) == [0, 1, 1]


def test_sequence_can_revisit_an_intersection_with_another_heading():
    quarter_turn = np.pi / 2
    poses = [
        np.array([[-1, 0, quarter_turn]]),
        np.array([[0, 0, np.pi], [0, 0, quarter_turn]]),
        np.array([[1, 0, 0]]),
        np.array([[1, 1, -quarter_turn]]),
        np.array([[0, 1, np.pi]]),
        np.array([[0, 0, quarter_turn], [0, 0, np.pi]]),
        np.array([[0, -1, np.pi]]),
    ]
    scores = [np.array(values) for values in [[1], [0.99, 0.75], [1], [1], [1], [0.99, 0.75], [1]]]
    along_heading = np.array([1, 0, 0])
    turning_left = np.array([1, 0, quarter_turn])
    motions = [None, along_heading, turning_left, turning_left, turning_left, along_heading, along_heading]
    result = solve_sequence(
        poses, scores, motions, motion_weight=1,
        translation_sigma_m=0.2, heading_sigma_rad=0.10,
    )
    assert list(result) == [0, 1, 0, 0, 0, 1, 0]


def test_sequence_uses_signed_left_displacement_and_wrapped_ccw_heading():
    epsilon = 0.08
    east_forward = np.sin(epsilon)
    north_forward = -np.cos(epsilon)
    east_left = np.cos(epsilon)
    north_left = np.sin(epsilon)
    origin = np.array([4.0, -2.0])
    forward = 1.4 * np.array([east_forward, north_forward])
    left = 2.0 * np.array([east_left, north_left])
    correct = origin + forward + left
    mirrored = origin + forward - left
    poses = [
        np.array([[*origin, np.pi - epsilon]]),
        np.array([[*mirrored, -np.pi + epsilon], [*correct, np.pi - 3 * epsilon], [*correct, -np.pi + epsilon]]),
    ]
    scores = [np.array([1.0]), np.array([0.97, 0.99, 0.8])]
    result = solve_sequence(
        poses, scores, [None, np.array([1.4, 2.0, -2 * epsilon])],
        motion_weight=1, translation_sigma_m=0.2, heading_sigma_rad=0.04,
    )
    assert list(result) == [0, 2]
