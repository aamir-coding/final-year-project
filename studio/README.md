# Lesion Lab

A presentation interface for Missingness-Aware Multimodal Gating, Team 26PB67. The model performs six-class research classification on smartphone lesion photos. Never use it to determine a diagnosis, treatment or urgency. Use only de-identified photographs you have permission to process. The model always selects a class, even for unrelated or poor images.

## Explore the results

Download or clone the repository and open `studio/web/index.html` locally. Keep the files in `studio/web` together. The six examples work without Python or a network connection. Live inference requires the trained export, which is excluded from this repository.

| Mode | Open or launch | What works |
| --- | --- | --- |
| Offline | Open `studio/web/index.html` with its sibling files intact, or open the generated `output/Lesion-Lab-Offline.html` alone | All six curated cases, heatmap comparison, gate-off reference, four levels of masking, metrics and method. No upload inference. |
| Laptop | From the project root in PowerShell run `.\studio\start.ps1`, then visit [the local app](http://127.0.0.1:7861). In an activated working Python environment use `python studio/server.py` instead. | Everything, including real inference and editing 21 optional answers. Stop with Ctrl+C. |
| Streamlit | `python -m streamlit run studio/streamlit_app.py` | Same viewer and network via a custom Streamlit component. See the private deployment steps below. |

## Example workflow

1. Open Case 01. Drag the centre handle. The photo on the left and Grad-CAM++ on the right use the same 224-pixel centre crop. The overlay explains the model's top class, which can change between conditions. Try the magnifier or the full-screen control.
2. Use the right arrow to visit Case 02. Reveal the recorded BCC label. Change masking from 0% to 50%. With mask seed 0 the top class changes from BCC to ACK. Click the blue field count to see which answers disappeared.
3. Toggle Gate off. The same model now computes its image path only. The reference stays fixed as masking changes. Grad-CAM++ is disabled for this reference because the saved maps explain the gated output. Restore MAMG and show the changing gate value.
4. In Study results, select Test, Initially near-complete and Macro-F1. Compare absolute level with loss under masking. MAMG drops about 0.012, late fusion 0.018 and imputation 0.039. All six paired 95% intervals for drop reduction on this subset include zero at this endpoint. Change to All images to see imputation still leading at 50%.
5. Choose New analysis for a live demonstration. Select an authorised, de-identified validation photo from the full checkout. Run once with no answers, use Edit inputs to add known fields, then compare results. An empty questionnaire still generates a learned gate. A run with made-up answers is a hypothetical demonstration. Clear upload when finished.

Arrow keys navigate curated cases outside a dialog. Tab to the image slider and use the arrow keys for fine adjustments. Escape closes dialogs. The app respects reduced motion. The address retains non-sensitive view selections. Never put user data in a URL.

## Install the live app

The private ZIP contains the web files, Python inference modules, display config and an exported model. It omits the training checkpoints, source dataset and experiment ledger. The offline HTML contains only the six demonstration cases and summaries, with no neural weights. The ZIP is intended for your team. The model can be copied by anyone with repository access. Do not make it public inadvertently.

Use **64-bit Python 3.12** for a new Windows or Linux CPU installation. Run from the folder containing `studio`, `src`, `configs` and `checkpoints`. From PowerShell on Windows use

```powershell
py -3.12 -m venv .studio-env
$p = ".\.studio-env\Scripts\python.exe"
& $p -m pip install -r studio/requirements.txt
& $p studio/server.py
```

On Linux use `python3.12 -m venv .studio-env`, then `.studio-env/bin/python -m pip install -r studio/requirements.txt` and `.studio-env/bin/python studio/server.py`. The bundled dependencies target Windows and Linux CPU. For other platforms choose compatible [PyTorch wheels](https://pytorch.org/get-started/locally/) before installing the other dependencies.

## Weights and model connection

The validation-selected run is `gated_s3_1bd64f00`. Place its inference export at `checkpoints/gated_s3_1bd64f00/inference.pt`. To generate it in the installed research environment, verify the original file against [the recorded hashes](../results/checkpoints_sha256.txt) and run the command below. The export step uses Python deserialisation and must only be run on trusted checkpoints.

```sh
python -m mamg.demo --export checkpoints/gated_s3_1bd64f00/best.pt --out checkpoints/gated_s3_1bd64f00/inference.pt
```

The app reads that export by default. Optionally set MAMG_CHECKPOINT or pass `--ckpt` to the local server. The runtime checks the model and run name. Gated seed 3 had the highest validation macro-F1 among the three main gated runs at 0% additional masking. Its test macro-F1 was 0.641 on all images. The mean across all three seeds was 0.623. Predictor loads the export with weights_only=True and restores the trained vocabulary, numeric statistics, architecture and weights. No ImageNet download is necessary.

- The local loopback server allows only the static viewer files. GET /api/status returns the run name. POST /api/analyze accepts JSON containing a base64 image without a data URL prefix and a dictionary of answers in model vocabulary. It returns four levels with class scores, hidden keys, gate and map, plus the gate-zero reference. Uploads are limited to 6 MiB, one JPEG or PNG, and 16 megapixels.
- Streamlit sends the same packet to Lab.upload through a same-origin component. One cached CPU network is protected by a lock because Grad-CAM++ temporarily registers hooks. Only the last result is held in session state. Clear upload removes the displayed submission and resets the app's stored result. The hosting provider, browser and network may retain information beyond the app's control. Keep real patient information out.
- Cases use the original image ID for deterministic masking, uploads use a common fixed key, both with seed 0. Only answers observed by the fitted encoder are sampled. The bars count observed fields. Rates are not necessarily nested. Very short forms can have identical results at multiple rates because counts are rounded.
- The three malignant class scores sum BCC, MEL and SCC. These numbers are not calibrated clinical risks. The gate scales the attention update. It can be nonzero even when every answer is missing. The comparison with gate zero is within a single network. Study results use separately trained baselines and all three seeds.

## Private deployment

Run `python studio/package_demo.py --include-model` after installing the export. The resulting ZIP contains the inference weights. Extract it into a separate **private** repository. Keep the archive and its contents out of the public research repository.

In [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), select the private repository and `studio/streamlit_app.py` with Python 3.12. The dependency file is beside the entry point. Restrict access to [specific viewers](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app) and test with a permitted example.

## Reproduction in the full research checkout

Run `python studio/build_cases.py` with the fitted export, original local metadata, processed cache, validation predictions, split and summary CSVs present. It asserts validation membership, compares all 24 generated top classes and bounds CPU versus historical score differences before writing cases.js. It never runs test inference. The selected examples illustrate behaviour across six labels. They are not an unbiased evaluation sample.

Run `python studio/package_demo.py` to make a portable HTML file. Add `--include-model` to also create the private ZIP. Run `python -m unittest discover -s studio -p "test_*.py"` for the local checks. No npm build is required.

## Credits

Team 26PB67, Ramaiah University of Applied Sciences. [PAD-UFES-20, version 1](https://data.mendeley.com/datasets/zr7vgbcyr2/1), Pacheco et al. (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Examples are resized centre crops and derived heatmap overlays. [Dataset paper](https://doi.org/10.1016/j.dib.2020.106221).
