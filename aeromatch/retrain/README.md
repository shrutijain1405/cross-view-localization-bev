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
