# Data

Counts come from `data/summary.json`, written by `uv run python -m safety_detector.prepare`.
Which image is in which split: `data/splits.json`. No photo is stored in this repository, except two smaller copies of
one ppe test picture (`ultralytics-ppe-nov2026-050.jpg`, CC BY 4.0): the sample `web/sample.jpg` and the screenshot `docs/demo.jpg`.

## Sources

| | construction-safety-gsnvb ("gsnvb") | Construction-PPE ("ppe") |
|---|---|---|
| Images | 1,206 | 1,000 |
| From | [Mirror](https://huggingface.co/datasets/LibreYOLO/construction-safety-gsnvb) of a [Roboflow 100](https://github.com/roboflow/roboflow-100-benchmark) set | [Ultralytics](https://docs.ultralytics.com/datasets/detect/construction-ppe/) |
| Stated licence | CC BY 4.0 | CC BY 4.0 |
| Kind | Real photos, stretched to 640 x 640 by the publisher | All images in the sample below appear AI-generated |

Attribution: "construction safety", Roboflow 100, original author anonymous, CC BY 4.0.
"Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026", CC BY 4.0. Both were resized and reduced to five classes.

## Licence check (2026-12-30)

- **ppe: confirmed.** The archive contains the full CC BY 4.0 text and a README that names it; the documentation page says the same.
  The "AGPL-3.0" line in the publisher's YAML file is about their code.
- **gsnvb: the label is confirmed, the rights behind it are not.** Roboflow's own export files inside the dataset say "License: CC BY 4.0,
  provided by a Roboflow user". The Roboflow pages refuse automatic visits (403), so the live page was not read.
  **Many photos carry watermarks of stock agencies** (Getty Images, iStock, Alamy, Dreamstime, Depositphotos, Quanjing, VCG and others).
  An anonymous uploader can hardly license those. So: do not republish these photos, do not show them in a demo or README, and decide about
  publishing a model trained on them before doing so.

## Classes

`person, helmet, no_helmet, vest, no_vest`. From ppe, seven other classes (gloves, boots, goggles, their "no" versions and forklift) are left out.

## Splits

| Split | Images | from | person | helmet | no_helmet | vest | no_vest |
|---|---|---|---|---|---|---|---|
| train | 1,620 | 822 gsnvb, 798 ppe | 3,826 | 3,024 | 667 | 2,370 | 1,057 |
| validation | 126 | gsnvb | 293 | 256 | 21 | 110 | 97 |
| **test** | 258 | gsnvb | 658 | 543 | **75** (33 images) | 338 | 174 |
| ppe_test, reported apart | 200 | ppe | 481 | 294 | 179 | 340 | 130 |

- gsnvb has only 129 no_helmet boxes. Test holds 75, validation 21, training 33; the other 634 in training are ppe images.
- With 75 boxes, one missed head changes the recall by 1.3 points, and the 95% interval will be wide. With 21 boxes in validation, the threshold
  chosen there is uncertain too.

## Near-duplicates

A 256-bit difference hash (plain and mirrored) links images that differ in at most 40 bits. In a sample of pairs around that limit, the pairs
at or below 40 were the same picture or the same fixed camera, and those just above were mostly different people on a white background.
- 56 pairs inside gsnvb, 3 inside ppe, none between the sets (the closest differ in 57 bits and are different pictures).
- The hash missed photos of one rooftop (17 images, two days) that were first spread over three splits. These and two pairs were found in the
  automated visual review described below and are listed in `data/same_scene.json`.
- **It also missed two pairs across splits, found after the final scoring:** test `ppe_0505` is training `ppe_1084` mirrored (and validation
  `ppe_0896`), and test `ppe_0002` is training `ppe_0636` with a slightly other crop. The splits and the models were not changed. Without these two
  test photos the scores hardly move (`results/test-without-copies.json`). More such pairs may exist.
- Groups that were found stay in one split. A place with more than 5 photos goes to training. Two ppe training images that match ppe validation are left out.
- Limit: photos from one shoot with other poses or backgrounds, and cropped copies, can still be spread over splits.

## Label quality

Automatic checks: every file is readable, no box is outside its image, none is repeated or without area. 610 ppe boxes and 4 gsnvb boxes are
narrower than 1% of the image (about 4 pixels at 416), and 8 ppe images have no box of our classes.

**No person has checked these labels.** The findings below come from an automated visual review of contact sheets (random, 48 gsnvb and
36 ppe images) and can be wrong. A person should confirm them before anyone relies on the scores.
- **gsnvb: 17 of 48 images have at least one clear error.** Mostly missing labels: torsos without vest or no_vest, people in the background,
  people without a box. One no_vest was labelled vest. In one image several people in caps have no no_helmet label.
- ppe: no clear error in 36, but people far away are too small to judge on the sheet.
- Rough check over all boxes: 76 of 658 people in test have no head label inside their box, and 155 no torso label (some are hidden or
  cut off). So **some correct warnings will be counted as false alarms**.
- The same automated review covered all 33 test images with no_helmet: the boxes are on heads; about 2 of 75 may be on a person with a helmet. Two images are a classroom and
  a meeting, not a site. Some boxes cover only the hair, others the whole head, which costs overlap at the 0.5 limit.
- A helmet in a hand is labelled helmet. A cap or woolly hat is no_helmet where it is labelled.

## AI-generated images

The publisher says ppe "combines human-collected and generated images" but does not mark which. All 36 in the automated review look generated: garbled camera
text, studio-like light. 707 files have the publisher's own name pattern and come in five picture shapes with 141 to 143 images each,
which fits a generator's settings. This is an estimate that no person has confirmed, not proof. The main test therefore uses only gsnvb photos.
