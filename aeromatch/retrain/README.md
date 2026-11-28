# BEVLoc baseline retraining on TartanDrive 2.0

The v2 protocol trains the coarse matcher on eight-frame chronological windows. It uses ResNet-101 layer 3 ground features with SGBM depth and DINOv2 with registers for aerial patch features. Ground and aerial caches retain 1,024 and 768 channels, respectively. The aerial encoder runs at 4× map scale with stride 14, 48-token tiles and an eight-token halo. The optional PCA preview is a diagnostic image.

The source includes runtime fixes from the audited baseline at `252cf0e745f08c6e14c83560dcd034a9a1826c1f` and the cached retraining pipeline at `cf01eb36ba2ca6a81588b7796c6f55772de37c84`.

## Data and caches

Run from the repository root in an existing BEVLoc environment. The settings file expects the raster and VRT under `assets/map/` and the TartanDrive subset under `../data/bevloc-td2-v2/`. Populate the subset's `train`, `val`, and `test` directories and `manifest.json`, or adjust the paths in the settings file. Set `HF_HOME` and `TORCH_HOME` to the existing weight caches when available. The train, validation and test indexes all use stride 8. Check the route report for at least 100 m train–test center separation and zero possible aerial crop overlaps before building the caches. The validation overlap is recorded separately.

```bash
PY=${PYTHON:-python}
SETTINGS=aeromatch/config/retrained_v2.json
OUT=output/retrained_v2
INDEX="$OUT/windows.json"
PREPARED="$OUT/prepared"
GROUND="$OUT/ground"
AERIAL="$OUT/aerial_reg"
RELEASED='models/bevloc-b=8-g=resnet101-a=dino-b-5.ckpt'

"$PY" -m aeromatch.retrain --settings "$SETTINGS" prepare-depth --prepared-dir "$PREPARED" --splits train val test --workers 6
"$PY" -m aeromatch.retrain --settings "$SETTINGS" index --index "$INDEX" --prepared-dir "$PREPARED" --stride 8
"$PY" -m aeromatch.retrain --settings "$SETTINGS" cache-ground --index "$INDEX" --ground-dir "$GROUND" --splits train val --device cuda
"$PY" -m aeromatch.retrain --settings "$SETTINGS" cache-aerial --index "$INDEX" --aerial-dir "$AERIAL" --pca "$OUT/aerial_pca.png" --device cuda
```

The [verified subset manifest](../config/bevloc_td2_v2_manifest.json) records the selected run IDs, frame and window counts, and route overlap.

## Training and evaluation protocol

Use the 50-step pilot to measure runtime before the full run. The trainer scores validation every epoch and selects the checkpoint using validation same-cell Recall@10. It stops after eight validation evaluations without improvement or if effective rank drops below 3. The pass criteria are validation same-cell Recall@10 above the black-image control at `p < 0.01`, above the released aerial-only prior, and effective rank above 10. Record both same-cell and legacy code-rule recall with random baselines.

```bash
"$PY" -m aeromatch.retrain --settings "$SETTINGS" train-coarse --index "$INDEX" --ground-dir "$GROUND" --aerial-dir "$AERIAL" --out "$OUT/pilot" --epochs 1 --max-train-steps 50 --device cuda
"$PY" -m aeromatch.retrain --settings "$SETTINGS" train-coarse --index "$INDEX" --ground-dir "$GROUND" --aerial-dir "$AERIAL" --out "$OUT/coarse" --released-checkpoint "$RELEASED" --epochs 50 --eval-every 1 --patience 8 --batch-size 32 --workers 8 --seed 0 --device cuda
"$PY" -m aeromatch.retrain --settings "$SETTINGS" cache-ground --index "$INDEX" --ground-dir "$GROUND" --splits test --device cuda
"$PY" -m aeromatch.retrain --settings "$SETTINGS" eval-coarse --index "$INDEX" --ground-dir "$GROUND" --aerial-dir "$AERIAL" --checkpoint "$OUT/coarse/best.pt" --released-checkpoint "$RELEASED" --split test --out "$OUT/coarse/test.json" --device cuda
```

## Joint coarse and fine fine-tuning

The joint experiment starts from coarse epoch 1. It optimizes the v2 coarse retrieval loss and the fine pose loss with equal weights. Both losses update the shared BEV encoder. The coarse and fine heads use learning rates of `1e-4` and `3e-4`, respectively. The image feature extractors remain fixed, so the original non-PCA caches serve both stages.

The joint tools verify the source files from `56b3419`, the original v2 window index, the cached features, and the checkpoint identities. Use the verified caches for all 6,330 windows and set `COARSE_EPOCHS` to the directory containing the original `epoch-01.pt`, `epoch-02.pt`, and `epoch-06.pt`. Run the following from the repository root with `PY`, `OUT`, `INDEX`, `GROUND`, and `AERIAL` defined as above.

```bash
JOINT_TOOLS=aeromatch/retrain/joint_tools
JOINT_INPUTS=(--repo . --index "$INDEX" --ground-dir "$GROUND" --aerial-dir "$AERIAL" --device cuda --workers 2)
INITIAL_COARSE="$COARSE_EPOCHS/epoch-01.pt"

"$PY" "$JOINT_TOOLS/shortlist.py" "${JOINT_INPUTS[@]}" --checkpoint-dir "$COARSE_EPOCHS" --out "$OUT/shortlist.json"
"$PY" "$JOINT_TOOLS/train-joint-pooled.py" "${JOINT_INPUTS[@]}" --coarse-checkpoint "$INITIAL_COARSE" --train-batch-size 32 --epochs 1 --smoke --out "$OUT/joint-smoke"
"$PY" "$JOINT_TOOLS/train-joint-pooled.py" "${JOINT_INPUTS[@]}" --coarse-checkpoint "$INITIAL_COARSE" --train-batch-size 32 --epochs 10 --out "$OUT/joint"
"$PY" "$JOINT_TOOLS/summarize-joint.py" --index "$INDEX" --shortlist "$OUT/shortlist.json" --initial-coarse "$INITIAL_COARSE" --run-dir "$OUT/joint" --out "$OUT/joint/RESULTS.md"
```

The run saves paired weights for every epoch under `epochs/`, optimizer state in `last.pt`, and the selected pair as `best-coarse.pt` and `best-fine.pt`. Use `--resume` with the same full run settings and output directory to resume from `last.pt`. The 3,259 original validation and test windows form the pooled validation set used for checkpoint selection, calibration, and the final comparison. The reported localization metrics describe this validation pool.

For a run created with a different copy of the training script, pass that exact file to `summarize-joint.py --runner` to verify its recorded checksum.

## V3 joint retraining on the revised split

The v3 experiment uses ten whole training drives and five whole validation drives from the revised proposal. The training split has 4,692 indexed windows. The validation split has 1,540 windows across Turnpike, Turnpike Flat, Meadows, Figure 8, and Gupta. The split manifest records every drive and its geographic overlap. It omits the two short drives and has no test set.

Start both matchers from fresh weights because some v3 validation drives contributed to v2 training. Keep the image backbones fixed and reuse the original stride-eight window geometry and verified non-PCA caches. The ground cache retains all 1,024 ResNet-101 channels, and the aerial cache retains all 768 DINOv2 register patch channels. The preparation tool links the selected archives and writes ground metadata for the new split.

Use the existing BEVLoc Python environment and set `V2_INDEX`, `V2_AERIAL`, and `V2_VERIFIED` to the verified v2 window index, aerial cache, and fully checksummed ground-cache workspace. Set `MAP` and `RELEASED` to the original raster and released model checkpoint. Run from the v3 branch's repository root.

```bash
PY=${PYTHON:-python}
TOOLS=aeromatch/retrain/joint_tools
OUT=output/retrained_v3_joint_new_data
mkdir -p "$OUT"

"$PY" "$TOOLS/prepare-new-split.py" --index "$V2_INDEX" --ground-dir "$V2_VERIFIED/ground" --aerial-dir "$V2_AERIAL" --cache-manifest "$V2_VERIFIED/cache.sha256" --cache-report "$V2_VERIFIED/cache-verified.json" --out "$OUT/input"

V3_INPUTS=(--repo . --index "$OUT/input/windows.json" --ground-dir "$OUT/input/ground" --aerial-dir "$V2_AERIAL" --split-receipt "$OUT/input/split-manifest.json" --map "$MAP" --released-checkpoint "$RELEASED" --device cuda --workers 8)
"$PY" "$TOOLS/train-joint-v3.py" "${V3_INPUTS[@]}" --pilot --out "$OUT/pilot"
"$PY" "$TOOLS/train-joint-v3.py" "${V3_INPUTS[@]}" --out "$OUT/run"
```

The pilot times 50 optimizer steps and scores validation loss. The full run performs ten joint epochs with equal coarse retrieval and fine pose loss weights. It reports both recall rules, NLL, effective rank, and the black-image, permuted, released, and random controls on train and validation every epoch. The checkpoint pair for pose scoring comes from the minimum validation joint loss. The report also records the best validation same-cell Recall@10 epoch and the v2 qualification and stopping criteria.

The run updates `loss-curves.png` and `RUN-SUMMARY.md` after each epoch. It saves paired model weights under `epochs/` and optimizer state in `last.pt`. Use `--resume` with the same training invocation to continue from `last.pt`. The final document reports the selected pair's validation pose metrics and the weights and reports are checksummed in `results.sha256`.
