import numpy as np


def crop_status(center_xy, crop_size, image_shape):
    center = np.asarray(center_xy, dtype=float).reshape(2)
    size = np.asarray(crop_size, dtype=int).reshape(2)
    height, width = image_shape[:2]
    if not np.isfinite(center).all() or np.any(size <= 0):
        raise ValueError("Invalid map crop geometry")
    half = size // 2
    lower = np.rint(center - half).astype(int)
    upper = np.rint(center + half).astype(int)
    bounds = [int(lower[0]), int(lower[1]), int(upper[0]), int(upper[1])]
    available = bool(lower[0] >= 0 and lower[1] >= 0 and upper[0] <= width and upper[1] <= height)
    return {"available": available, "bounds_xyxy": bounds}
