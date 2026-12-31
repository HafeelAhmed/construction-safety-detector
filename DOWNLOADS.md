# Downloads

Every dataset, document, model and tool downloaded for this project. Python packages are listed in `uv.lock`.

| Date | What | Why | Source | Licence / terms | Stored in | Size / SHA-256 |
|---|---|---|---|---|---|---|
| 2026-12-30 | construction-safety-gsnvb, 1,206 images with labels | Training, validation and the main test | https://huggingface.co/datasets/LibreYOLO/construction-safety-gsnvb, revision `5a26ef51fa71` | CC BY 4.0 as stated; doubtful for photos with agency watermarks, see `docs/DATA.md` | `data/raw/gsnvb/` | 73 MB / digest over all files in `data/sources.json` |
| 2026-12-30 | Ultralytics Construction-PPE, 1,000 images with labels | Training and a separate test | https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip | CC BY 4.0 | `data/raw/construction-ppe.zip`, `data/raw/ppe/` | 648 MB / `e5817aa9c73f33e5` |
| 2026-12-30 | YOLOX-Nano weights in LibreYOLO format | Start of training | https://huggingface.co/LibreYOLO/LibreYOLOXn, revision `cb2fa4e7bc48` | Apache-2.0 | `models/LibreYOLOXn.pt` | 7.7 MB / `44ff16f307260616` |
| 2026-12-30 | YOLOX-Tiny weights in LibreYOLO format | Start of training | https://huggingface.co/LibreYOLO/LibreYOLOXt, revision `8c91d58b18f7` | Apache-2.0 | `models/LibreYOLOXt.pt` | 40.8 MB / `c8ec4707f96b6ec9` |
| 2026-12-30 | onnxruntime-web 1.31.1 (npm package) | Runs the exported model in the browser; three files are used | https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz | MIT | `models/onnxruntime-web.tgz`, `models/onnxruntime-web/` | 34.6 MB / `bdccdb9fbb9ab537` |

2026-12-31: nothing new was downloaded for the static folder and `start.cmd`. `web/sample.jpg` was made from
`ultralytics-ppe-nov2026-050.jpg` in the Construction-PPE set above (1152 x 2048 pixels, shrunk to 675 x 1200).
