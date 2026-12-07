# classify-client-side 💠

Classify any region of an image right in the browser, with an ONNX model running on your GPU (WebGPU) or CPU (WebAssembly). No server-side inference.

## Why send pixels to a server?

Image classification usually means uploading images to a backend that runs the model. That adds latency, server cost, and a privacy question, which matters for sensitive images such as medical slides. It also usually classifies the whole image, when the interesting part is often one object or one area.

## Draw a box, get a label

The page loads an ImageNet ResNet18 model with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) and runs it locally:

- **WebGPU first, WebAssembly fallback.** The page shows which backend ran and how many milliseconds each run took.
- **Pick an image and drag a box.** The region is cropped, resized to 224×224, normalized, and classified. You get the top label and its score.
- **Large regions are tiled.** A box bigger than 224 px is split into 224×224 tiles at full resolution. Each tile is classified and colored on the canvas by its label, with a legend of tile counts and mean scores.
- **Checked against Python.** `export_and_reference.py` exports the model and prints a Python top-5 using the same preprocessing, so browser results can be compared with PyTorch/ONNX Runtime output.

## Example

On `tabletop-object-grid.png` (banana, orange, mug, keyboard, shoe, cat on a table):

| Action | Result |
|---|---|
| Box around the banana | `banana — 99.7%` |
| Box around the orange | `orange — 98.8%` (about 20 ms on WebGPU) |
| Box over most of the image | 18 tiles: banana, orange, coffee mug, computer keyboard, running shoe, tabby, plus low-score guesses on empty table |

Whole-image top class matches Python: `684 ocarina` in both. WebGPU averaged 11.2 ms per run against 144.9 ms on WebAssembly (single thread) on the test machine.

## Run it

Requires Node.js, [uv](https://docs.astral.sh/uv/), and a browser. WebGPU needs a recent Chrome or Edge; other browsers fall back to WebAssembly.

```bash
npm ci                                  # installs onnxruntime-web (pinned)
uv run export_and_reference.py          # writes model.onnx + labels.json, prints Python top-5
python3 -m http.server 8765 --bind 127.0.0.1
```

Open http://127.0.0.1:8765/, choose an image, and drag a box.

To get a Python reference for another image: `uv run export_and_reference.py path/to/image.png`.

---

[no-server-no-cry](./no-server-no-cry) — a much simpler in-browser image classifier. ✨ 

<br>
