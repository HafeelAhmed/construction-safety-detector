# Plan

The only status file for this project.

## Milestones
- [ ] **1. Choose and check the data.** Done when label quality and licence are documented.
- [ ] **2. Baseline training.** Done when mAP and recall are saved.
- [ ] **3. Improve the model.** Done when changes are compared with the baseline.
- [ ] **4. Export to ONNX.** Done when its results match the original within a stated tolerance.
- [ ] **5. Browser demo.** Done when an uploaded image is processed on the user's device.

CI (lint, types, tests) is added in milestone 1. C++: Box post-processing (overlap filtering, matching helmets and vests to people), compiled to WebAssembly for the browser and tested natively. Added in milestone 5.

## Baseline
The smallest pretrained detector with default training settings.

## Metrics
- mAP
- Recall on missing helmets (most important)
- False alarms per image
- Speed in the browser, with the test device named

Test difficult cases: distance, dust, low light and partly hidden people.

Results come only from the evaluation script and are saved in `results/`.
