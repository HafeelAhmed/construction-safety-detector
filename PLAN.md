# Plan

The only status file for this project.

## Milestones
- [x] **1. Choose and check the data.** Done when label quality and licence are documented. See `docs/DATA.md`; open: the rights to
  the photos with agency watermarks must be decided before anything is published.
- [x] **2. Baseline training.** Done when mAP and recall are saved. Nano: `results/nano-validation.json`, `results/final.json`.
- [x] **3. Improve the model.** Done when changes are compared with the baseline. Tiny against Nano: `results/final.json`;
  the difference is not proven on the main test.
- [x] **4. Export to ONNX.** Done when its results match the original within a stated tolerance. `results/export.json`.
- [x] **5. Browser demo.** Done when an uploaded image is processed on the user's device. Tested in Edge on Windows only.

CI (lint, types, tests) is written but has not run yet: the project is not on GitHub. C++: Box post-processing (overlap filtering, matching helmets and vests to people), compiled to WebAssembly for the browser and tested natively.

## Baseline
The pretrained Nano detector without training, warning for every person it finds above its limits. Then Nano with short training, compared with Tiny.

## Training
Done on 2026-12-30 and 31: Nano 73.1 minutes, peak memory 2.12 GB; Tiny 137.5 minutes, 2.47 GB. 25 epochs each.
The plan before it, measured on the processor, 4 threads, 416 pixels, 16 images per step, 50 steps each (`results/timing-*.json`). Changing the schedule in
`config/` does not change the time per step.

| Model | Seconds per step (mosaic / plain) | Minutes per epoch of 101 steps | 25 epochs | Peak memory |
|---|---|---|---|---|
| Nano (baseline) | 1.75 / 1.57 | 2.9 / 2.6 | 72 min | 2.1 GB |
| Tiny | 3.23 / 3.02 | 5.4 / 5.1 | 134 min | 2.5 GB |

LibreYOLO's default is 300 epochs, about 15 hours for Nano and 27 for Tiny. A longer run would probably score higher; how much is not measured.

## Choice made on validation, before the test sets were scored
Rule fixed in `evaluate.py`: highest mAP50 on validation. **Tiny** (0.786) over Nano (0.779), a difference far smaller than the uncertainty.
Warning thresholds with the highest F2 on validation: Tiny no_helmet 0.07, no_vest 0.09; Nano no_helmet 0.13, no_vest 0.28.
Validation has only 21 bare heads, so these thresholds are uncertain (`results/*-validation.json` gives their intervals).

## Metrics
- mAP
- Recall on missing helmets (most important)
- False alarms per image
- Speed in the browser, with the test device named

Test difficult cases: distance, dust, low light and partly hidden people.

Results come only from the evaluation script and are saved in `results/`.

## After an independent review (2026-12-31)
- A bare head now wins over a helmet at the same place; whole people are scored (`results/people.json`).
- Two test photos with a copy in training were found; scores without them: `results/test-without-copies.json`.
- No retraining, no new thresholds, `results/final.json` unchanged.

## Static folder (2026-12-31)
`uv run python -m safety_detector.site` writes the page to `dist/` for any plain file server. Not hosted anywhere.

## Open
- More copies between the splits may exist. A next version should split again and train again.
- The rights to the gsnvb photos, and whether trained weights may be shared (see README).
- No person has checked the labels or the review of false alarms.
- Distance, dust, low light and partly hidden people have no score of their own: the photos are not marked for this.
