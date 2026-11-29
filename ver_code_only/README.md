# TriScope code

Shared MobileNetV3-Small (576), two view-specific 576→512→512 MLPs,
six 128-D projectors, GRUCell(768,256), four heads (2/2/4/1), five-dimensional
previous motion/heading information, covariance Kalman/Joseph update, renewed
matching of 25 candidates around the Kalman posterior, and second Mean Shift.
The refined output centers the next forward 18-candidate search. All coordinates
are meters in an East/North frame. Current/future GT is removed before inference;
the known start and supplied static waypoint reference remain available.

Only source code/configuration is included. Supply data and weights externally.
Verified with Python 3.8.10, PyTorch 1.13.1+cu117 and torchvision 0.14.1+cu117.

```bash
cd ver_code_only
python -m pip install -r requirements.txt
python verify.py

# Raw route CSV -> guarded paper split. See the script's --help for CSV fields.
python reconstruct_routes.py --csv routes.csv --maps maps.json --output manifest.json

# Or export the existing ordered route metadata, without feature/weight export.
python export_manifest.py --data-dir /external/prepared --maps maps.json --output manifest.json

# Same shared backbone encodes both query and satellite images, once.
python prepare.py --manifest manifest.json --backbone-weights /external/backbone.pth --output /external/cache
python train.py --data-dir /external/cache --output /external/run --config configs/paper.json
python validate.py --data-dir /external/cache --checkpoint /external/run/best.pt --output /external/val
python test.py --data-dir /external/cache --checkpoint /external/run/best.pt --output /external/test

# Optional shared-backbone adaptation, preserving architecture and preprocessing.
python finetune_backbone.py --manifest manifest.json --checkpoint /external/run/best.pt --output /external/adapted.pt
python prepare.py --manifest manifest.json --backbone-weights /external/adapted.pt --output /external/adapted_cache
python train.py --data-dir /external/adapted_cache --resume /external/adapted.pt --output /external/continued --config configs/numeric_633.json

# Optional calibration: validation only, preserving the complete inference graph.
python calibrate.py --data-dir /external/cache --checkpoint /external/run/best.pt --output /external/calibrated.pt
```

`configs/paper.json` follows the submitted equations' unscaled cosine softmax,
visual CE (label smoothing 0.05) plus coordinate loss, capture-gated position/NLL
and displacement supervision; two A–D rounds, 5 visual/12 temporal epochs per
visit, LR 3e-4/8e-5, visual batch 64 and temporal TBPTT 32.

`configs/numeric_633.json` preserves numerical settings of the inspected 6.33m
implementation (temperature, variance scaling and auxiliary losses). These are
separate training/numerical profiles of the same model architecture; selecting a
profile is not a claim that training from scratch reproduces a particular MLE.
No historical result values, datasets, task weights or Test-adaptation experiment
are bundled. Evaluation reports measurements from the supplied checkpoint.

`data.py` documents the manifest schema. Satellite maps need a positive GSD
(`mpp`) and the East/North coordinate of their upper-left pixel. For exact cache
rebuilding, preserve `centers_pixels`; `export_manifest.py --legacy-gallery`
converts old gallery pixel/coordinate tables without importing their features.
`bearing_metadata.py` converts official normalized labels with the 128px offset
scale, not a 256px offset scale. Static annotation-derived waypoint references
must be described as supplied references, rather than current GT-free autonomy.
