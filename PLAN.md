# Plan

The only status file for this project.

## Milestones
- [x] **1. Choose and check the data.** Done when label quality and licence are documented. See `docs/DATA.md`; open: the rights to
  the photos with agency watermarks must be decided before anything is published.
- [ ] **2. Baseline training.** Done when mAP and recall are saved.
- [ ] **3. Improve the model.** Done when changes are compared with the baseline.
- [ ] **4. Export to ONNX.** Done when its results match the original within a stated tolerance.
- [ ] **5. Browser demo.** Done when an uploaded image is processed on the user's device.

CI (lint, types, tests) is added in milestone 1. C++: Box post-processing (overlap filtering, matching helmets and vests to people), compiled to WebAssembly for the browser and tested natively. Added in milestone 5.

## Baseline
The smallest pretrained detector with default training settings.

## Training plan (proposed, waits for approval)
Measured on the processor, 4 threads, 416 pixels, 16 images per step, 50 steps each (`results/timing-*.json`). Changing the schedule in
`config/` does not change the time per step.

| Model | Seconds per step (mosaic / plain) | Minutes per epoch of 101 steps | 25 epochs | Peak memory |
|---|---|---|---|---|
| Nano (baseline) | 1.75 / 1.57 | 2.9 / 2.6 | 72 min | 2.1 GB |
| Tiny | 3.23 / 3.02 | 5.4 / 5.1 | 134 min | 2.5 GB |

Together 3.4 hours, about 3.8 with 10% allowed for validation and saving (not measured). Both get 25 epochs, so they can be compared.
Every epoch is saved, so at most about 6 minutes are lost. Run in blocks of up to 60 minutes.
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
