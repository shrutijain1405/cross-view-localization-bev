import json
from pathlib import Path

import numpy as np
import torch

from aeromatch.retrain import training


def validation_recall(report):
    return report["recall"]["real"]["same_cell"]["10"]


class V3Diagnostics:
    def __init__(self, index, aerial, ground_dir, orientation, device, workers, released_checkpoint,
                 map_path, seed=0, batch_size=16):
        if index.get("protocol") != "v2":
            raise ValueError("Diagnostics require the v2 retrieval protocol")
        if batch_size < 1 or workers < 0:
            raise ValueError("Diagnostics require a positive batch size and nonnegative worker count")
        self.index = index
        self.aerial = aerial
        self.ground_dir = ground_dir
        self.orientation = orientation
        self.device = torch.device(device)
        self.workers = workers
        self.seed = seed
        self.batch_size = batch_size
        self.released_checkpoint = Path(released_checkpoint)
        self.map_path = Path(map_path)
        for path in (self.released_checkpoint, self.map_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing released aerial-only comparator input: {path}")
        self.released = None
        self.released_scores = {}

    def _evaluate_split(self, coarse, split):
        windows = self.index["splits"][split]
        if len(windows) < 2:
            raise ValueError(f"Diagnostics require at least two windows in {split}")
        seed = training.evaluation_seed(self.seed, split)
        if split not in self.released_scores:
            print(json.dumps({"event": "released_scoring_started", "split": split, "windows": len(windows)}), flush=True)
            if self.released is None:
                from aeromatch.retrain.released import ReleasedAerialPrior

                self.released = ReleasedAerialPrior(self.map_path, self.released_checkpoint, device=self.device)
            scores = training.cache_released_scores(
                self.released, self.index, self.aerial, windows, seed, self.batch_size, self.orientation
            )
            if np.isnan(scores).any() or np.isposinf(scores).any():
                raise FloatingPointError(f"Nonfinite released aerial-only scores in {split}")
            self.released_scores[split] = scores
        print(json.dumps({"event": "scoring_started", "split": split, "windows": len(windows)}), flush=True)
        report = training.evaluate(
            coarse, self.index, windows, self.ground_dir, self.aerial, self.orientation, self.device,
            self.batch_size, self.workers, seed, released_scores=self.released_scores[split],
            heading_error_degrees=15, report_criteria=split == "val", temperature=0.07,
        )
        return {**report, "split": split, "released_comparator": self.released.identity}

    def evaluate(self, coarse):
        return {split: self._evaluate_split(coarse, split) for split in ("train", "val")}
