from collections import Counter

from aeromatch.retrain.windows import _route_overlap


SPLIT_PROTOCOL = "v3_joint_train_val"
SUBSET_ID = "bevloc-td2-v3-joint-train-val"
RUN_COUNTS = {
    "train": {
        "turnpike_2023-09-12-12-53-32": 1031,
        "turnpike_2023-09-13-18-09-45": 285,
        "turnpike_skydio_2023-09-13-18-00-11": 193,
        "turnpike_flat_2023-09-12-14-21-03": 298,
        "2023-11-02-16-00-43_down_meadows": 221,
        "2023-11-14-15-02-21_figure_8": 615,
        "2023-11-14-15-22-01_figure_8": 264,
        "figure_8_2023-09-13-17-24-26": 911,
        "figure_8_morning_2023-09-12-10-37-17": 754,
        "slag_heap_skydio_2023-09-14-12-32-13": 120,
    },
    "val": {
        "2023-10-26-14-42-35_turnpike_afternoon_fall": 566,
        "turnpike_flat_2023-09-12-13-11-44": 333,
        "meadows_2023-09-14-12-08-57": 371,
        "figure_8_morning_slow_2023-09-12-11-06-32": 224,
        "2023-11-14-14-24-21_gupta": 46,
    },
    "test": {},
}
OMITTED_RUNS = {
    "turnpike_2023-09-12-12-39-19": 76,
    "meadows_2023-09-14-11-45-21": 22,
}
APPROVED_SPLITS = {split: list(runs) for split, runs in RUN_COUNTS.items()}
SPLIT_COUNTS = {split: sum(runs.values()) for split, runs in RUN_COUNTS.items()}


def v3_route_overlap(index):
    settings = index["settings"]
    map_scale = abs(index["map"]["resolution_xy"][0])
    crop_radius_m = (384 / 2 + 384 / 3) * map_scale + settings["max_translation_m"]
    splits = index["splits"]
    return {
        "val": _route_overlap(splits["train"], splits["val"], crop_radius_m, v2=True),
        "test": None,
    }


def validate_v3_index(index):
    if (index.get("protocol") != "v2" or index.get("split_protocol") != SPLIT_PROTOCOL
            or index.get("subset_id") != SUBSET_ID):
        raise ValueError(f"Expected the {SPLIT_PROTOCOL} window index using v2 geometry")
    if (index["settings"]["window_size"], index["settings"]["stride"]) != (8, 8):
        raise ValueError("The v3 split requires nonoverlapping eight-frame windows")
    if index["validation_holdout_run"] is not None or index["validation_spatial_buffer_m"] != 0:
        raise ValueError("The v3 split assigns whole drives and keeps all indexed windows")
    if index["source_membership"] != APPROVED_SPLITS or index["split_counts"] != SPLIT_COUNTS:
        raise ValueError("Unexpected v3 drive membership or split window counts")
    if set(index["splits"]) != set(APPROVED_SPLITS):
        raise ValueError("Expected train, val, and an empty test list in the v3 index")
    names = set().union(*APPROVED_SPLITS.values())
    if set(index["runs"]) != names or set(index["window_counts"]) != names:
        raise ValueError("Unexpected v3 inventory drive membership")

    window_ids = set()
    for split, expected in RUN_COUNTS.items():
        rows = index["splits"][split]
        counts = Counter(row["run"] for row in rows)
        if counts != expected or list(counts) != APPROVED_SPLITS[split]:
            raise ValueError(f"Unexpected v3 {split} drive order or window counts")
        for run, count in expected.items():
            inventory = index["runs"][run]
            if inventory["source_split"] != split or index["window_counts"][run]["kept_windows"] != count:
                raise ValueError(f"Unexpected v3 inventory or window count for {run}")
        for row in rows:
            if row["source_split"] != split or row["id"] in window_ids:
                raise ValueError(f"Unexpected v3 split or repeated window ID {row['id']}")
            window_ids.add(row["id"])

    if index["route_overlap"] != v3_route_overlap(index):
        raise ValueError("Recorded v3 route overlap differs from indexed window positions")
