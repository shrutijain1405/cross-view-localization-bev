import numpy as np


def registration_covariance(probability, best_xy, rotation, metres_per_pixel):
    probability = np.asarray(probability, dtype=float)
    best_xy = np.asarray(best_xy, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    resolution_xy = np.asarray(metres_per_pixel, dtype=float)
    if resolution_xy.ndim == 0:
        scale = abs(float(resolution_xy))
        resolution_xy = np.array([scale, -scale])
    if probability.ndim != 2 or best_xy.shape != (2,) or rotation.shape != (2, 2) or resolution_xy.shape != (2,):
        raise ValueError("Invalid registration covariance input shapes")
    if not np.isfinite(probability).all() or np.any(probability < 0):
        raise ValueError("Registration probabilities must be finite and nonnegative")
    if not np.isfinite(best_xy).all() or not np.isfinite(rotation).all():
        raise ValueError("Invalid registration coordinates or crop rotation")
    if not np.isfinite(resolution_xy).all() or np.any(resolution_xy == 0):
        raise ValueError("Invalid registration coordinates or map scale")
    mass = probability.sum()
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Registration probability has no positive finite mass")
    yy, xx = np.indices(probability.shape)
    offsets = np.stack((xx.ravel() - best_xy[0], yy.ravel() - best_xy[1]))
    covariance_pixels = (offsets * (probability.ravel() / mass)) @ offsets.T
    pixel_to_en = np.diag(resolution_xy) @ rotation
    covariance_en = pixel_to_en @ covariance_pixels @ pixel_to_en.T
    return (covariance_en + covariance_en.T) / 2


def registration_variance_limit(metres_per_pixel):
    scale = abs(float(metres_per_pixel))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Map scale must be positive and finite")
    return 1000.0 * scale


def pose2_registration_covariance(covariance_en, yaw):
    covariance_en = np.asarray(covariance_en, dtype=float)
    if covariance_en.shape != (2, 2) or not np.isfinite(covariance_en).all() or not np.isfinite(yaw):
        raise ValueError("Invalid registration covariance or yaw")
    if not np.allclose(covariance_en, covariance_en.T, atol=1e-10):
        raise ValueError("Registration covariance must be symmetric")
    if np.linalg.eigvalsh(covariance_en).min() < -1e-8:
        raise ValueError("Registration covariance must be positive semidefinite")
    en_to_ne = np.array([[0., 1.], [1., 0.]])
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    world_to_tangent = rotation.T @ en_to_ne
    position_covariance = world_to_tangent @ covariance_en @ world_to_tangent.T
    eigenvalues, eigenvectors = np.linalg.eigh(position_covariance)
    position_covariance = (eigenvectors * np.maximum(eigenvalues, 1e-6)) @ eigenvectors.T
    covariance = np.zeros((3, 3))
    covariance[:2, :2] = position_covariance
    covariance[2, 2] = 0.1 ** 2
    return covariance
