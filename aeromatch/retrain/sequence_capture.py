import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def sequence_break_before(previous, current, camera_timestamps, stride, max_frame_gap_s):
    if previous is None:
        return True
    last_frame = previous["frame_indices"][-1]
    next_frame = current["frame_indices"][-1]
    if next_frame - last_frame != stride:
        return True
    gaps = np.diff(camera_timestamps[last_frame:next_frame + 1])
    return gaps.size != stride or not np.all((gaps > 0) & (gaps <= max_frame_gap_s))


def candidate_map_poses(poses, origin, resolution):
    map_poses = np.asarray(poses, dtype=np.float64).copy()
    map_poses[:, :2] = origin + resolution * map_poses[:, :2]
    return map_poses


def write_candidate_capture(path, metadata, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            header = {"type": "metadata", "schema_version": 1, **metadata, "window_count": len(rows)}
            stream.write(json.dumps(header, allow_nan=False) + "\n")
            for row in rows:
                record = {**row, "type": "window",
                          "candidate_poses_en_yaw": row["candidate_poses_en_yaw"].tolist(),
                          "candidate_scores": row["candidate_scores"].tolist()}
                stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
