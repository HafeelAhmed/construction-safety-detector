# Construction safety detector

Finds people, helmets and vests in a photo of a work site and marks the people who may lack one of them.
It runs in your browser: the photo never leaves your computer.

> **A demo, not a safety system.** It misses more than a third of the bare heads in the test photos. A warning means "a person should check
> this". No warning does not mean that everything is fine.

![The page with four people, two of them marked for a check](docs/demo.jpg)

*Picture: Ultralytics Construction-PPE Dataset, Ultralytics team, CC BY 4.0, probably AI-generated; boxes added. It was picked because it shows
both marked and unmarked people, so it says nothing about quality: see the results.*

## Run it on Windows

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
5. Start the page, open http://127.0.0.1:8004 and choose a photo. Ctrl+C stops it.

   ```
   uv run python -m safety_detector.serve
   ```

| Problem | What to do |
|---|---|
| `missing: models\detector.onnx` | Do step 4 |
| `missing: build\boxes.wasm` | Run the `build_cpp` line in step 3 |
| The address is already in use | Add `--port 8010` and open that number |
| `needs 3.0 GB of free memory` | Close other programs and run the same command again |

## Train it yourself

```
uv run python -m safety_detector.prepare            # check, split and shrink the photos
uv run python -m safety_detector.train nano         # 73 minutes here
uv run python -m safety_detector.train tiny         # 138 minutes here
uv run python -m safety_detector.evaluate validation
uv run python -m safety_detector.export             # choose, convert and check the model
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
  The page takes JPEG, PNG and WebP up to 15 MB and 50 million pixels.

## Results

Every value is followed by its 95% interval (1,000 resamples of the photos). Source: `results/final.json`.

**Main test: 258 real photos** (75 bare heads in 33 photos, 174 people without a vest)

| | Baseline | Nano | **Tiny (chosen)** |
|---|---|---|---|
| mAP at overlap 0.5 | 0.18 [0.17, 0.20] | 0.77 [0.73, 0.82] | 0.80 [0.76, 0.84] |
| mAP at 0.5 to 0.95 | 0.09 [0.08, 0.09] | 0.40 [0.38, 0.43] | 0.42 [0.40, 0.46] |
| **Bare heads found (recall)** | 0.05 [0.01, 0.11] | 0.53 [0.39, 0.69] | 0.63 [0.49, 0.77] |
| False helmet alarms per photo | 1.16 [1.03, 1.30] | 0.14 [0.08, 0.21] | 0.10 [0.05, 0.16] |
| Missing vests found (recall) | 0.42 [0.34, 0.50] | 0.77 [0.70, 0.83] | 0.87 [0.82, 0.92] |
| False vest alarms per photo | 1.64 [1.45, 1.81] | 0.30 [0.20, 0.41] | 0.47 [0.34, 0.61] |

**Second test: 200 Construction-PPE pictures**, probably AI-generated (179 bare heads, 130 people without a vest)

| | Baseline | Nano | **Tiny (chosen)** |
|---|---|---|---|
| mAP at overlap 0.5 | 0.21 [0.19, 0.24] | 0.70 [0.65, 0.76] | 0.75 [0.70, 0.80] |
| mAP at 0.5 to 0.95 | 0.12 [0.11, 0.14] | 0.47 [0.42, 0.52] | 0.52 [0.48, 0.57] |
| **Bare heads found (recall)** | 0.21 [0.14, 0.30] | 0.42 [0.33, 0.53] | 0.51 [0.42, 0.63] |
| False helmet alarms per photo | 1.02 [0.91, 1.13] | 0.14 [0.10, 0.20] | 0.47 [0.33, 0.63] |
| Missing vests found (recall) | 0.52 [0.41, 0.64] | 0.58 [0.48, 0.70] | 0.69 [0.61, 0.78] |
| False vest alarms per photo | 1.19 [1.05, 1.34] | 0.04 [0.01, 0.07] | 0.21 [0.12, 0.32] |

- **Baseline:** the pretrained Nano model, which knows only "person", with a warning for everybody at the usual place of a head and body.
  Its boxes often miss the exact place, which explains part of its low recall.
- **Nano and Tiny:** two sizes of the same detector, 25 epochs each.
- Tiny was chosen on 126 validation photos by a rule fixed before (highest mAP at 0.5: 0.786 against 0.779). **On the main test the intervals of
  Nano and Tiny overlap for every measure in the table, so this does not prove that Tiny is better.** On the second test Tiny finds more, with about
  three times as many false helmet alarms and nearly five times as many false vest alarms.
- The warning limits come from the same validation photos, which hold only 21 bare heads. The best limit for helmets lies anywhere from 0.07 to
  0.16, so it is uncertain. The limits favour finding people over avoiding false alarms.
- The exported model gives the same results as the original on the validation photos: at most 0.0006 pixels and 0.00002 in score apart
  (`results/export.json`).
- **Speed:** 0.09 to 0.16 seconds per photo in headless Edge 159 on an AMD Ryzen 7 5800H, 4 threads. Ten photos with large people, one run.
  On those ten the page and Python found the same boxes (scores up to 0.04 apart, because browsers shrink photos a little differently).

### Are the false alarms really false?

Many people in the main test have no label, so a correct warning can count as a false alarm. An automated visual review looked at the photos
again. **No person has confirmed it**, and the scores above were not changed.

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
| This project's own code | Not chosen yet |

Every download is listed in [DOWNLOADS.md](DOWNLOADS.md).

## For developers

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
```

Status and open points: [PLAN.md](PLAN.md).
