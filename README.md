# Construction safety detector

Finds people, helmets and vests in a photo of a work site and marks the people who may lack one of them.
It runs in your browser: the photo never leaves your computer.

> **A demo, not a safety system.** On 258 real test photos the page marked 42 of 71 bare-headed people
> (59%, 95% interval 46 to 74) and showed 14 of them as "helmet seen". A warning means "a person should check this". No warning
> does not mean that everything is fine.

## Try it
On Windows, double-click `start.cmd`. It opens the page in the browser, or says what is still missing and which line to paste. Then choose a
photo or press "Try the sample picture". Close the window to stop. The first time, do the [setup](#set-it-up-on-windows).

![The page with four people, two of them marked for a check](docs/demo.jpg)

*Picture: Ultralytics Construction-PPE Dataset, Ultralytics team, CC BY 4.0, probably AI-generated; made smaller, boxes added. It was picked because it shows
both marked and unmarked people, so it says nothing about quality: see the results.*

## Set it up on Windows

You need about 5 GB of free disk space (the folder takes 3.2 GB here, plus the uv cache), 3 GB of free memory and an internet connection for the first two steps. No graphics card is needed.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (it brings the right Python) and [Git](https://git-scm.com/downloads).
2. Open PowerShell in the project folder.
3. Install the parts, get the browser files and build the C++ code. No separate compiler is needed.

   ```
   uv sync
   uv run python -m safety_detector.download
   uv run python -m safety_detector.build_cpp
   ```
   The download is about 0.8 GB (photos and start weights) in thousands of small files, and took over half an hour in the last test. If it
   seems stuck, press Ctrl+C and run the same line again: it continues. The first build of the C++ code takes about two minutes.
4. Get a trained model. The trained weights are not in this repository (see [Rights](#rights-to-the-photos-and-the-trained-model)).
   - If `models/detector.onnx` is already on your computer, skip this step.
   - Otherwise train it, about 3.5 hours: see [Train it yourself](#train-it-yourself).
5. Double-click `start.cmd`. Or start the page by hand, open http://127.0.0.1:8004 and choose a photo. Ctrl+C stops it.

   ```
   uv run python -m safety_detector.serve
   ```

| Problem | What to do |
|---|---|
| `missing: models\detector.onnx` | Do step 4 |
| `missing: build\boxes.wasm` or `build\licences.txt` | Run the `build_cpp` line in step 3 |
| The address is already in use | Add `--port 8010` and open that number |
| `needs 3.0 GB of free memory` | Close other programs and run the same command again |

## The page as a folder

```
uv run python -m safety_detector.site
```

This writes `dist/` (about 36 MB, ignored by git), which any plain file server can host from any path, such as `/04-safety-detector/`.
Plain hosts do not send the two headers that allow several processor threads, so the page then uses one thread and takes longer per photo.

**Hosting this folder shares the trained model** (`detector.onnx`): every visitor downloads it. Whether that is allowed is not settled, see
[Rights](#rights-to-the-photos-and-the-trained-model). It is a decision for the owner of this project and is still open. Nothing here uploads
the folder.

## Train it yourself

```
uv run python -m safety_detector.prepare            # check, split and shrink the photos
uv run python -m safety_detector.train nano         # 73 minutes here
uv run python -m safety_detector.train tiny         # 138 minutes here
uv run python -m safety_detector.evaluate validation
uv run python -m safety_detector.export             # choose, convert and check the model
uv run python -m safety_detector.people             # score what the page says about people
```

Training uses 4 processor threads. It saves after every epoch and stops when less than 2.5 GB of memory is free; the same command continues.
`--minutes 60` stops it after an hour. Your numbers will differ a little from those below.
`evaluate final` scores the test sets, once: it refuses to run while `results/final.json` exists. To score your own models, move that file away first.

## How it works

```mermaid
flowchart LR
  subgraph once["Once, in Python"]
    A[Photos and labels] --> B[Check and split] --> C[Train YOLOX] --> D[Choose on validation] --> E[ONNX file]
  end
  subgraph page["Each photo, in the browser"]
    F[Your photo] --> G[Shrink to 416 pixels] --> H[Detector] --> I["C++: remove doubles, match helmets and vests to people"] --> J[Marks and list]
  end
  E --> H
```

- **Python** checks the data, trains, measures and exports. Detector: YOLOX, trained with LibreYOLO on PyTorch.
- **C++** (`cpp/boxes.cpp`) turns the detector's raw output into people and warnings. One file is built twice: as WebAssembly for the page and as
  a normal library for the tests. The compiler (Zig) is installed by `uv sync`.
- **The page** uses ONNX Runtime Web. The small server answers only on this computer, hands out a fixed list of files and accepts no uploads.
  A rule in the page itself (Content-Security-Policy) forbids it to send anything to another address.
  The page takes JPEG, PNG and WebP up to 15 MB and 50 million pixels.

## Results

Every value is followed by its 95% interval (1,000 resamples of the photos).

### What the page achieves

The page speaks about people, so this is the number that matters. Source: `results/people.json`, made with the same C++ code as the page.

| | People without it who are marked | Shown as wearing it | False marks per photo |
|---|---|---|---|
| Main test, helmet, old rule | 38 of 71, 54% [40, 67] | 18 | 0.10 [0.05, 0.16] |
| **Main test, helmet, now** | 42 of 71, 59% [46, 74] | 14 | 0.10 [0.05, 0.17] |
| Main test, vest | 140 of 171, 82% [76, 87] | 22 | 0.39 [0.27, 0.53] |
| Second test, helmet, old rule | 110 of 177, 62% [54, 72] | 14 | 0.19 [0.12, 0.27] |
| **Second test, helmet, now** | 116 of 177, 66% [57, 76] | 8 | 0.20 [0.14, 0.28] |
| Second test, vest | 89 of 128, 70% [61, 80] | 7 | 0.12 [0.06, 0.17] |
| Validation, helmet, old rule | 9 of 15, 60% [36, 82] | 4 | 0.07 [0.02, 0.14] |
| **Validation, helmet, now** | 12 of 15, 80% [60, 100] | 1 | 0.08 [0.02, 0.15] |
| Validation, vest | 82 of 94, 87% [79, 94] | 3 | 0.49 [0.29, 0.75] |

- **How the truth is made:** the labels do not say whose head is whose. The true boxes go through the same matching code, which gives each person
  the head and torso labels that belong to them. A few labels belong to no labelled person, so there are 71 people for 75 bare-head labels. People without such a label are "not known"; a mark on them counts as false. A mistake in the
  matching itself can therefore stay unseen.
- **The rule changed after the first scoring.** When a helmet and a bare head were found at the same place, the page used to show "helmet seen".
  Now the bare head wins if the boxes overlap by more than 0.3. The value was chosen on validation (the same result from 0.05 to 0.3).
  For vests the same rule gave one more person and eight more false marks there, so vests keep the old rule.
- **The "now" numbers on the test sets are not a fresh test:** a review of the test photos revealed this fault.

### What the detector achieves, box by box

Source: `results/final.json`. These scores do not depend on the rule above.

**Main test: 258 real photos** (75 bare-head labels in 33 photos, 174 labels for a missing vest)

| | Baseline | Nano | **Tiny (chosen)** |
|---|---|---|---|
| mAP at overlap 0.5 | 0.18 [0.17, 0.20] | 0.77 [0.73, 0.82] | 0.80 [0.76, 0.84] |
| mAP at 0.5 to 0.95 | 0.09 [0.08, 0.09] | 0.40 [0.38, 0.43] | 0.42 [0.40, 0.46] |
| **Bare heads found (recall)** | 0.05 [0.01, 0.11] | 0.53 [0.39, 0.69] | 0.63 [0.49, 0.77] |
| False helmet alarms per photo | 1.16 [1.03, 1.30] | 0.14 [0.08, 0.21] | 0.10 [0.05, 0.16] |
| Missing vests found (recall) | 0.42 [0.34, 0.50] | 0.77 [0.70, 0.83] | 0.87 [0.82, 0.92] |
| False vest alarms per photo | 1.64 [1.45, 1.81] | 0.30 [0.20, 0.41] | 0.47 [0.34, 0.61] |

**Second test: 200 Construction-PPE pictures**, probably AI-generated (179 bare-head labels, 130 labels for a missing vest)

| | Baseline | Nano | **Tiny (chosen)** |
|---|---|---|---|
| mAP at overlap 0.5 | 0.21 [0.19, 0.24] | 0.70 [0.65, 0.76] | 0.75 [0.70, 0.80] |
| mAP at 0.5 to 0.95 | 0.12 [0.11, 0.14] | 0.47 [0.42, 0.52] | 0.52 [0.48, 0.57] |
| **Bare heads found (recall)** | 0.21 [0.14, 0.30] | 0.42 [0.33, 0.53] | 0.51 [0.42, 0.63] |
| False helmet alarms per photo | 1.02 [0.91, 1.13] | 0.14 [0.10, 0.20] | 0.47 [0.33, 0.63] |
| Missing vests found (recall) | 0.52 [0.41, 0.64] | 0.58 [0.48, 0.70] | 0.69 [0.61, 0.78] |
| False vest alarms per photo | 1.19 [1.05, 1.34] | 0.04 [0.01, 0.07] | 0.21 [0.12, 0.32] |

- **Baseline:** the pretrained Nano model, which knows only "person". It warns for every person it finds with a score above its limits (0.80 for
  helmets, 0.67 for vests), at the usual place of a head and body. Its boxes often miss the exact place, which explains part of its low recall.
  It cannot output helmets or vests, so its mAP contains two zeros.
- **Nano and Tiny:** two sizes of the same detector, 25 epochs each.
- Tiny was chosen on 126 validation photos by a rule fixed before (highest mAP at 0.5: 0.786 against 0.779). **On the main test the intervals of
  Nano and Tiny overlap for every measure in the table, so this does not prove that Tiny is better.** On the second test Tiny finds more, with about
  three times as many false helmet alarms and nearly five times as many false vest alarms.
- The warning limits come from the same validation photos, which hold only 21 bare heads. The best limit for helmets lies anywhere from 0.07 to
  0.16, so it is uncertain. The limits favour finding people over avoiding false alarms.
- The exported model gives the same results as the original on the validation photos: at most 0.0006 pixels and 0.00002 in score apart
  (`results/export.json`).
- **Two test photos have a copy in training**, found after the scoring. Without them Tiny's mAP at 0.5 on the main test is 0.797 instead of 0.798
  (`results/test-without-copies.json`). There may be more, see [docs/DATA.md](docs/DATA.md).
- **Speed:** 0.09 to 0.14 seconds per photo, median 0.10, in headless Edge 159 on an AMD Ryzen 7 5800H, 4 threads. 90 photos, observed once
  (`results/observed-once.json`).
- **The page and Python do not always agree**, probably because browsers shrink photos a little differently. On 90 photos chosen for their bare heads,
  Python found 397 people; 44 were found by only one of the two, and 38 had another status. The totals are close: 105 people without a helmet marked
  by the page and 106 by Python, of 194. The scores in the tables come from Python.

### Are the false alarms really false?

Many people in the main test have no label, so a correct warning can count as a false alarm. An automated visual review looked at the photos
again (`results/observed-once.json`). **No person has confirmed it**, and the scores above were not changed. It counts boxes, not people.

| False alarms by Tiny on the main test | Looked at | Label missing: the warning looks right | Real mistake | Right person, box too far off | Unclear |
|---|---|---|---|---|---|
| Helmet | all 25 | 12 | 5 | 2 | 6 |
| Vest | 30 of 122, random | 18 | 6 | 1 | 5 |

## Failure examples

From the same review of the chosen model. The photos are not shown because of their rights.

- **Caps and cloth.** About 10 of the 28 missed bare heads wear a cap, scarf or bandana.
- **Clear bare heads.** Five men in vests stand close to the camera in one group photo, and none of their bare heads is reported.
- **Poor light.** Three workers bend over at night, and the one in the middle, whose head is bare, is missed.
- **Distance.** A worker far away in a dark waste hall is missed: the head is only a few pixels wide.
- **Helmets taken for bare heads.** A helmet covered in stickers, small red and orange helmets.
- **Things taken for heads.** A round logo on a car door. In the second test, 5 of 30 sampled false helmet alarms are empty forklift seats.
- **High-visibility jackets and overalls** are sometimes reported as "no vest". Whether they count as a vest is not settled in the labels.

Distance, dust, low light and partly hidden people have no score of their own: the photos are not marked for this.

## Limitations

- Not certified, not tested on a real site, and not meant for decisions about people.
- The labels have errors: an automated review found clear ones in 17 of 48 sampled photos, and no person has checked them.
- Most bare heads used for training (634 of 667) come from pictures that are probably AI-generated.
- It judges single photos of up to 416 pixels after shrinking, so small and distant people are lost.
- The page was tested only in Edge on Windows.

## Rights to the photos and the trained model

The gsnvb photos are published as CC BY 4.0, but many carry watermarks of stock agencies, so **the rights to them are doubtful**. That is why this
repository holds no gsnvb photos and no trained weights. Whether weights trained on them may be shared is a decision for the owner of this project
and is still open. Details: [docs/DATA.md](docs/DATA.md).

| Part | Licence |
|---|---|
| construction-safety-gsnvb (Roboflow 100, anonymous author) | CC BY 4.0 as stated, doubtful |
| Construction-PPE (Ultralytics) | CC BY 4.0 |
| YOLOX start weights | Apache-2.0 |
| LibreYOLO, ONNX Runtime Web | MIT |
| **This project's own code and documentation** | [MIT](LICENSE) |

The MIT licence does not cover the photos, `web/sample.jpg`, the picture in `docs/`, the trained weights or third-party libraries: each has its
own licence. The page links to `licences.txt`, which holds the credits and licence texts. Publish it together with the page.

Every download is listed in [DOWNLOADS.md](DOWNLOADS.md).

## For developers

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
```

Status and open points: [PLAN.md](PLAN.md).
