import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from aeromatch.retrain.joint_tools.split_v3 import (
    APPROVED_SPLITS,
    OMITTED_RUNS,
    RUN_COUNTS,
    SPLIT_COUNTS,
    SPLIT_PROTOCOL,
    SUBSET_ID,
    v3_route_overlap,
    validate_v3_index,
)
from aeromatch.retrain.windows import validate_v2_index, window_index_id


INDEX_SHA256 = "3072e50ff407bd57baf53916a1bf6b3f1d2e2cae427c32cedb6a63c2c9475244"
INDEX_ID = "2af48296585eb4b7613030cd6a0c443af942a7fc34c64899a8101924b6fa5f8c"
SUBSET_MANIFEST_SHA256 = "22e6c6f605f74e8b4341463db0a5864f6d5a7e8f4f66866cc5326915f074ca94"
GROUND_METADATA_SHA256 = "40e30614a624268cc484fcb9a94661f0d29776097e9d3f88a6ae204078ec2551"
GROUND_MANIFEST_SHA256 = "932011a9d5e41b8c64e00363ffc415306c605d68886e0c5bcf512010bb5418a9"
AERIAL_MANIFEST_SHA256 = "4c65c4b4435ccdb1547098c13259e9d2cb2d2d8a03b651aa2931a4478d0bfbe4"
AERIAL_METADATA_SHA256 = "7c6c5da214d7a769b2beb11e742a6d0b27257c87aab60139169f81d7bab605e6"
AERIAL_FEATURES_SHA256 = "97331c2e3f3975f48ba64520d12ac7bb6438e0c5d4113ec8a9434edd9f89c3ce"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")
    return actual


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def archive_name(row):
    return f"windows/{row['id']}.npz"


def verify_source(args):
    verify(args.index, INDEX_SHA256)
    index = read_json(args.index)
    validate_v2_index(index)
    if window_index_id(index) != INDEX_ID:
        raise ValueError("Unexpected source window index ID")

    subset_path = REPO / "aeromatch/config/bevloc_td2_v2_manifest.json"
    verify(subset_path, SUBSET_MANIFEST_SHA256)
    subset = read_json(subset_path)
    if subset["subset_id"] != index["subset_id"] or subset["splits"] != index["source_membership"]:
        raise ValueError("Source subset manifest differs from the original index")

    verify(args.ground_dir / "metadata.json", GROUND_METADATA_SHA256)
    metadata = read_json(args.ground_dir / "metadata.json")
    if metadata["index_id"] != INDEX_ID or metadata["channels"] != 1024:
        raise ValueError("Unexpected source ground cache metadata")
    verify(args.cache_manifest, GROUND_MANIFEST_SHA256)
    archive_shas = {}
    for line in args.cache_manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in archive_shas:
            raise ValueError(f"Repeated source checksum entry {name}")
        archive_shas[name] = digest
    expected_names = {
        archive_name(row) for rows in index["splits"].values() for row in rows
    }
    if archive_shas.pop("metadata.json", None) != GROUND_METADATA_SHA256 or set(archive_shas) != expected_names:
        raise ValueError("Source ground checksum manifest differs from the complete index")

    report = read_json(args.cache_report)
    if (report["status"] != "verified" or report["index_id"] != INDEX_ID
            or report["split_counts"] != index["split_counts"]
            or report["ground_metadata_sha256"] != GROUND_METADATA_SHA256
            or report["cache_manifest_sha256"] != GROUND_MANIFEST_SHA256
            or report["aerial_manifest_sha256"] != AERIAL_MANIFEST_SHA256):
        raise ValueError("Source verification receipt differs from the trusted cache inputs")
    verify(args.aerial_dir / "metadata.json", AERIAL_METADATA_SHA256)
    verify(args.aerial_dir / "features.npy", AERIAL_FEATURES_SHA256)
    return index, metadata, archive_shas


def move_whole_drives(source):
    by_run = defaultdict(list)
    for rows in source["splits"].values():
        for row in rows:
            by_run[row["run"]].append(row)
    expected = {run: count for counts in RUN_COUNTS.values() for run, count in counts.items()}
    if {run: len(rows) for run, rows in by_run.items()} != {**expected, **OMITTED_RUNS}:
        raise ValueError("Source drive counts differ from the approved split and omissions")

    index = {
        **source,
        "split_protocol": SPLIT_PROTOCOL,
        "subset_id": SUBSET_ID,
        "source_membership": APPROVED_SPLITS,
        "runs": {
            run: {**source["runs"][run], "source_split": split}
            for split, runs in APPROVED_SPLITS.items() for run in runs
        },
        "window_counts": {run: source["window_counts"][run] for run in expected},
        "split_counts": SPLIT_COUNTS,
        "splits": {
            split: [{**row, "source_split": split} for run in runs for row in by_run[run]]
            for split, runs in APPROVED_SPLITS.items()
        },
    }
    index["route_overlap"] = v3_route_overlap(index)
    validate_v3_index(index)
    return index


def link_ground_cache(source, destination, index, metadata, archive_shas):
    destination.mkdir()
    write_json(destination / "metadata.json", metadata)
    archive_names = [archive_name(row) for rows in index["splits"].values() for row in rows]
    for count, name in enumerate(archive_names, 1):
        original = source / name
        if original.is_symlink() or not original.is_file():
            raise ValueError(f"Expected a regular source ground archive at {original}")
        cached = destination / name
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.hardlink_to(original)
        verify(cached, archive_shas[name])
        if count % 1000 == 0:
            print(f"Verified {count}/{len(archive_names)} linked ground archives", flush=True)
    return len(archive_names)


def prepare(args):
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError(output)
    if args.ground_dir.resolve() in output.parents:
        raise ValueError("The output must be outside the source ground cache")
    source, metadata, archive_shas = verify_source(args)
    index = move_whole_drives(source)
    index_id = window_index_id(index)
    metadata = {**metadata, "index_id": index_id}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        root = Path(temporary) / "split"
        root.mkdir()
        index_path = root / "windows.json"
        ground = root / "ground"
        write_json(index_path, index)
        linked = link_ground_cache(args.ground_dir, ground, index, metadata, archive_shas)
        manifest = {
            "schema_version": 1,
            "split_protocol": SPLIT_PROTOCOL,
            "subset_id": SUBSET_ID,
            "splits": APPROVED_SPLITS,
            "split_counts": SPLIT_COUNTS,
            "omitted_runs": OMITTED_RUNS,
            "route_overlap": index["route_overlap"],
            "source": {
                "index_id": INDEX_ID,
                "index_sha256": INDEX_SHA256,
                "ground_metadata_sha256": GROUND_METADATA_SHA256,
                "ground_manifest_sha256": GROUND_MANIFEST_SHA256,
                "aerial_metadata_sha256": AERIAL_METADATA_SHA256,
                "aerial_features_sha256": AERIAL_FEATURES_SHA256,
                "subset_manifest_sha256": SUBSET_MANIFEST_SHA256,
                "cache_verification_sha256": sha256(args.cache_report),
            },
            "derived": {
                "index_id": index_id,
                "index_sha256": sha256(index_path),
                "ground_metadata_sha256": sha256(ground / "metadata.json"),
                "ground_archive_count": linked,
            },
        }
        write_json(root / "split-manifest.json", manifest)
        root.rename(output)
    print(f"Prepared {output} with {linked} verified ground archives", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Prepare the approved whole-drive BEVLoc joint train and validation split")
    for name in ("index", "ground-dir", "aerial-dir", "cache-manifest", "cache-report", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
