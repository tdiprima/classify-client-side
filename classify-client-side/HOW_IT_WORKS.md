# How This System Works

## 1. What It Does

You open a web page, pick a picture, and drag a box over part of it. The page tells you what it thinks is inside the box ("banana — 99.7%"). If the box is big, the page chops it into squares and labels every square, painting each one a color.

All the "thinking" happens **inside your browser**. No picture is ever uploaded. A neural network (ResNet18, trained on ImageNet) runs on your graphics card through WebGPU, or on your CPU through WebAssembly if WebGPU is not available.

**Input → What the system does → Final output**

```
An image + a box you drag
   → cut out the box, shrink/stretch it to 224×224, convert pixels to numbers,
     run the neural network, turn its 1000 raw scores into one best guess
   → a label + confidence (or a colored grid of labels for big boxes),
     plus which engine ran and how many milliseconds it took
```

There are really **two programs** here:

| Program | Language | When it runs | Job |
|---|---|---|---|
| `export_and_reference.py` | Python | Once, on your machine, before you use the page | Builds the two files the page needs (`model.onnx`, `labels.json`), and acts as a "known good answer" checker |
| `index.html` | JavaScript, in the browser | Every time you use the page | The actual app: load model, take your box, classify, draw results |

The Python script is the factory. The web page is the product.

---

## 2. The Whole Process in 60 Seconds

**One-time setup (Python):**

1. Download a pre-trained ResNet18 from PyTorch.
2. Save it as `model.onnx` (a portable model file browsers can run).
3. Save its list of 1000 class names as `labels.json`.
4. Classify a test image in Python and print the top 5 guesses, so you have something to compare the browser against.

**Every page visit (browser):**

5. Download `model.onnx` and `labels.json` at the same time.
6. Try to start the model on WebGPU. If that fails, start it on WebAssembly.
7. Run the model once on a blank image to "warm it up."
8. You pick an image. It is drawn on a canvas, shrunk to fit the screen if needed.
9. You drag a box. The page converts your screen box into real image pixel coordinates.
10. The box is split into 224×224 tiles (just one tile if the box is small).
11. For each tile: crop → resize to 224×224 → turn into normalized numbers → run model → pick the highest score → convert it to a percentage.
12. Draw each tile's color on the image, show the label/score in the status line, and build a legend.

```
   ┌──────────────── ONE-TIME (Python) ────────────────┐
   │ PyTorch ResNet18 ──► model.onnx                    │
   │        weights.meta ──► labels.json                │
   │ test image ──► same preprocessing ──► top-5 print  │
   └────────────────────────┬──────────────────────────┘
                            │ files sit next to index.html
                            ▼
   ┌──────────────── EVERY VISIT (browser) ────────────┐
   │ fetch model + labels ─► pick WebGPU or WASM ─►     │
   │ warm-up run ─► "Model ready"                       │
   │                                                    │
   │ user picks image ─► canvas                         │
   │ user drags box  ─► box in image pixels             │
   │        │                                           │
   │        ▼                                           │
   │   split into 224×224 tiles                         │
   │        │  (for each tile, one at a time)           │
   │        ▼                                           │
   │   crop+resize ─► normalize ─► model ─► top-1       │
   │        │                                           │
   │        ▼                                           │
   │   color tile, update status, build legend          │
   └────────────────────────────────────────────────────┘
```

---

## 3. The Major Jobs

### Job 1: Build the model file and the label list (Python, one time)

**What happens.** `export_and_reference.py` loads ResNet18 with ImageNet weights from `torchvision`, then calls `torch.onnx.export(...)` to write `model.onnx`. It also writes `labels.json`.

**Why it is needed.** Browsers cannot run PyTorch. They *can* run ONNX files using ONNX Runtime Web. ONNX is a neutral "model file format": a frozen recipe of math operations plus the learned numbers (weights). Exporting converts the model into something the browser understands.

**How the export is set up.**

- A fake input of zeros, shape `(1, 3, 224, 224)`, is fed through the model once so the exporter can trace every operation. That fixes the input shape: **1 image, 3 color channels, 224 tall, 224 wide.** This is why 224 shows up everywhere in the browser code.
- The input is named `"input"` and the output `"logits"`. The browser must use the exact name `input` when it calls the model (`session.run({ input: ... })`).
- `opset_version=17` picks which version of the ONNX operator set to use, which affects what runtimes can load it.
- `.eval()` puts the model in "use" mode instead of "training" mode, so things like batch-norm behave consistently.

**Why is there a `labels.json`?** This is the key thing to understand about classifiers.

The model does **not** output words. It outputs a list of **1000 numbers**, one per ImageNet category. Example: "position 954 got the highest score." The model has no idea that position 954 means "banana." That mapping lives outside the model, in the training metadata (`weights.meta["categories"]`).

`labels.json` is just that mapping, saved as a plain JSON array of 1000 strings, in the same order as the model's outputs:

```
index 0   → "tench"
index 1   → "goldfish"
...
index 281 → "tabby"
index 504 → "coffee mug"
index 950 → "orange"
index 954 → "banana"
...
index 999 → (last class)
```

So `labels[954]` is `"banana"`. Without this file the page could only ever say "class 954, 99.7%." It is a separate file because:

- The ONNX file holds math, not human-readable names.
- The browser can load a 13 KB JSON file trivially, while pulling names out of PyTorch metadata in the browser would be impossible.
- The order is the contract. If the list were shuffled, every answer would be wrong while looking confident.

Side note: `labels.json` is committed to git (it is small and stable). `model.onnx` is about 46 MB and is git-ignored, so you must run the Python script to produce it.

The script only exports if either file is missing. Once both exist, later runs skip straight to the reference check.

**Output.** Two files sitting next to `index.html`: `model.onnx` and `labels.json`.

---

### Job 2: Produce a "known good" Python answer (Python, optional each run)

**What happens.** After export, the script classifies one image (default `../images/tabletop-object-grid.png`, or whatever path you pass) and prints the top 5 classes with probabilities.

**Why it is needed.** The browser reimplements preprocessing by hand in JavaScript. It is very easy to get subtly wrong (channel order, scaling, mean/std). If the browser and Python give the same top answer for the same whole image, you know the browser pipeline is correct. The README records this: both said `684 ocarina` for the whole tabletop image.

**How.** Same steps the browser uses, written in NumPy:

1. Open image, force RGB, resize to 224×224 with bilinear smoothing.
2. Divide by 255 → pixels become 0.0–1.0.
3. Subtract ImageNet mean `[0.485, 0.456, 0.406]` and divide by std `[0.229, 0.224, 0.225]`, per channel.
4. Reorder from "height × width × channel" to "channel × height × width" and add a batch dimension (NCHW).
5. Run with ONNX Runtime on CPU, using the **same `model.onnx`** the browser loads.
6. Softmax: turn raw scores into probabilities that add to 1.
7. Sort, print the top 5 with their labels from `labels.json`.

**Output.** Printed text in the terminal. Nothing feeds into the browser; it is a human cross-check.

---

### Job 3: Load the model in the browser and pick an engine

**What happens.** When `index.html` opens, it downloads `model.onnx` and `labels.json` in parallel (`Promise.all`), then creates an ONNX Runtime "inference session" (a loaded, ready-to-run model).

**Why it is needed.** Nothing can be classified until the model is in memory on some compute device.

**How the engine is chosen.** ONNX Runtime calls these "execution providers" (EPs). The page has a priority list:

```js
const PROVIDERS = ['webgpu', 'wasm'];
```

`createSession` tries them one by one: try WebGPU, and if it throws (old browser, no GPU support), try WebAssembly. It remembers which one worked in `ep`, so the status line can say `webgpu` or `wasm`.

Why loop manually instead of handing ONNX Runtime both? The code comment says ORT has no API to report which provider it actually picked from a list. Trying each one separately is how the page knows the answer to display.

Two small but deliberate details:

- The model bytes are fetched **once** and reused for each attempt, so a WebGPU failure does not cause a second 46 MB download.
- `ort.env.wasm.numThreads = 1`. Multi-threaded WebAssembly requires special server headers (COOP/COEP). A plain `python3 -m http.server` does not send those, so the page sticks to one thread. This is part of why WASM is much slower in the README numbers (~145 ms vs ~11 ms).

**Where the library comes from.** The `<script type="importmap">` maps the name `onnxruntime-web/webgpu` to the local file `./node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs`. That is why you run `npm ci` first: npm is only used to download the runtime; there is no build step or bundler.

**Warm-up.** Before declaring the model ready, the page runs it once on an all-zeros 224×224 input. The first GPU run compiles shaders and is slow. Doing it now means your first real box is fast.

**Readiness gate.** `session` is assigned only *after* warm-up. The drag handler ignores input while `session` is empty. So you physically cannot start a box until the model is fully ready.

**Output.** A ready `session`, the engine name `ep`, and the `labels` array in memory. Status shows `Model ready (webgpu). Pick an image.`

If loading fails entirely, status shows `Model failed to load: ...`.

---

### Job 4: Load the user's image and show it

**What happens.** You choose a file. The page decodes it with `createImageBitmap(file)` and draws it on a canvas.

**Why it is needed.** The model needs raw pixels; the user needs to see the image to draw a box.

**Key idea: two coordinate systems.**

- The **original image** might be 4000×3000 pixels.
- The **on-screen canvas** is capped at 900 px on its longest side (`MAX_VIEW = 900`), so it fits the screen.

`scale` is how much the display is shrunk (e.g. 900/4000 = 0.225). Small images are never enlarged (`Math.min(1, ...)`).

All boxes and tiles are stored in **original-image pixels**, and only multiplied by `scale` when drawn. This matters because classification uses the full-resolution original, not the shrunken preview. You get full detail even though you are looking at a smaller picture.

**Resetting.** Loading a new image clears the old box, tiles, and legend, and bumps the job counter (see Job 7) so any classification still running on the old image stops. The old bitmap is released with `bmp.close()` to free memory. If the file cannot be decoded, the status says `Could not read image: ...` and the previous image stays.

**Output.** `bmp` (the full-resolution image) and `scale`.

---

### Job 5: Turn your mouse drag into a box

**What happens.** Pointer events (`pointerdown`, `pointermove`, `pointerup`) track your drag and draw a yellow rectangle live.

**How it works.**

- `imagePoint` converts the mouse position on screen into original-image pixels. It uses the canvas's *displayed* size (`getBoundingClientRect`), so it still works if CSS shrinks the canvas further (`max-width: 100%`). It also clamps to the image edges, so dragging outside the image cannot create a box that runs off it.
- `boxFrom` builds a box from two corners regardless of drag direction (up-left or down-right both work) and rounds to whole pixels.
- `setPointerCapture` keeps tracking the drag even if the pointer leaves the canvas. Pointer events (not mouse events) plus `touch-action: none` mean it also works with touch and pen.

**Decision: was it a real box?** If the box is under 4 px wide or tall (`MIN_BOX = 4`), it is treated as an accidental click and ignored. Otherwise it is saved and sent to classification.

**Output.** A box like `{ x: 120, y: 80, w: 300, h: 260 }` in original-image pixels.

---

### Job 6: Split the box into model-sized tiles

This is the most unusual logic in the project.

**The problem.** The model only accepts 224×224 images. If you box a 1000×800 region and simply squash it to 224×224, you throw away most of the detail and blend many objects into one guess. The README example shows this: the whole tabletop image comes out as "ocarina," which is a meaningless blend.

**The solution.** `tilesFor` covers the box with a grid of 224×224 tiles **at native resolution**, so each tile is classified at full detail and gets its own label.

**How it works, one axis at a time.** For each axis (width, then height), step through the box in 224-pixel jumps. Each step makes two things:

- **cell** — the piece of the grid this tile *owns* for drawing. Cells never overlap. The last cell may be thinner than 224.
- **src** — the pixels actually *fed to the model*. Always a full 224 when the box is at least 224 long.

The trick is the last tile. If the remaining sliver is only 52 px, feeding just 52 px would mean stretching a thin strip by 4×. Instead, the source window is **slid backward** so it ends exactly at the box edge and is a full 224 wide. It overlaps its neighbor, but the model sees a normal, undistorted square. The *drawing* still uses the thin cell, so the colored grid looks clean.

Rows × columns gives the full tile list.

**Worked example.** Box: 500 wide × 300 tall at (100, 50).

Horizontal (500 px):

| Step | cell x, width | src x, width | Note |
|---|---|---|---|
| 1 | 100, 224 | 100, 224 | normal |
| 2 | 324, 224 | 324, 224 | normal |
| 3 | 548, 52 | 376, 224 | shifted back to end at 600 |

Vertical (300 px):

| Step | cell y, height | src y, height |
|---|---|---|
| 1 | 50, 224 | 50, 224 |
| 2 | 274, 76 | 126, 224 |

Result: 3 × 2 = **6 tiles**.

**Small boxes.** If a side is shorter than 224, that axis gets one tile using the whole box side, and it is stretched up to 224. A 120×90 box is one tile: the 120×90 crop is stretched to 224×224. (Stretching changes the shape slightly. The code accepts that for small boxes.) A 400×100 box would be 2 tiles wide, 1 tall.

**Output.** A list of `{ cell, src }` tiles.

---

### Job 7: Classify each tile

For each tile, three steps happen.

**7a. Pixels → numbers (`toTensor`).** Must match Python's `preprocess()` exactly (the code comment says so).

1. **Crop + resize:** draw the `src` region of the full image onto a hidden 224×224 `OffscreenCanvas`. The browser resizes in one step, with `imageSmoothingQuality = 'high'`.
2. **Read pixels:** `getImageData` gives RGBA bytes: R,G,B,A,R,G,B,A,... (0–255).
3. **Normalize:** for each pixel and each of R, G, B: `(value / 255 − mean) / std`. Alpha is dropped. This is the same math the model saw during training. Skip it and accuracy collapses.
4. **Reorder:** the browser gives pixels interleaved (RGBRGB...). The model wants all reds, then all greens, then all blues ("planar", NCHW). The index `c * 224 * 224 + i` puts each value in its channel block.
5. Wrap into an `ort.Tensor` of shape `[1, 3, 224, 224]`.

**7b. Run the model.** `session.run({ input: tensor })` returns `logits`: 1000 raw scores. Higher = more likely. They are not percentages yet.

**7c. Pick the winner (`top1`).**

- Find the index with the largest score. That is the predicted class.
- Turn it into a probability with softmax, but only for the winner: `prob = 1 / Σ exp(score − best)`. Subtracting the best score first avoids overflow with huge numbers. This is the same "subtract max" trick the Python script uses.

The browser keeps only the top 1. Python prints top 5.

**Output per tile.** `{ cell, src, index, prob }`, e.g. `index: 954, prob: 0.997`. `labels[954]` turns that into "banana" when displayed.

**Doing tiles safely: the queue and the job counter.**

- Tiles run **one at a time**, in order. Each finished tile is drawn immediately, so the grid fills in progressively and the status says `Classifying tile 3/6…`.
- All runs pass through one promise chain (`queue`), so only one `session.run` is ever in flight. That keeps the GPU from being asked to do two things at once.
- Every new box or new image increments `job`. A running job checks `if (id !== job) return` after every tile. So if you drag a new box mid-way through 18 tiles, the old job quietly stops at its next tile instead of finishing work you no longer want and painting stale results.

If a run throws, the status shows `Inference failed: ...`.

---

### Job 8: Show the results

**On the canvas (`redraw`).** The image is redrawn, then each finished tile's `cell` is filled with a semi-transparent color (40% opacity) and outlined in white. The yellow box outline is drawn on top.

**Colors per class.** `color(index)` gives each ImageNet class a fixed hue: `index × 137.508° mod 360`. 137.508° is the "golden angle." Stepping by it spreads hues far apart, so neighboring class numbers get clearly different colors. The same class always gets the same color, in every box and every image.

**Status line.**

- One tile: `banana — 99.7%  (box 180×140 at 60,210; webgpu, 18.3 ms)`.
- Many tiles: `6 tiles of 224 px over box 500×300 at 100,50; webgpu, 70 ms (11.7 ms/tile)`.

**Legend (`renderLegend`).** Groups tiles by class. For each class: count of tiles and their average confidence. Sorted with the most common class first. Example line: `coffee mug — 3 tiles, mean 87.2%`. Each line has a color swatch matching the canvas.

---

## 4. How the Pieces Work Together

```
Python export ──► model.onnx ─────────────┐
            └──► labels.json ─────┐       │
                                  │       ▼
                                  │   Job 3: session (+ which engine)
Job 4: image file ─► bmp, scale   │       │
        │                         │       │
        ▼                         │       │
Job 5: drag ─► box (image px)     │       │
        │                         │       │
        ▼                         │       │
Job 6: box ─► tiles {cell, src}   │       │
        │                         │       │
        ▼                         │       ▼
Job 7: src ─► tensor ─► session.run ─► logits ─► {index, prob}
        │                         │
        ▼                         ▼
Job 8: cell + index ─► colored grid;  labels[index] ─► text + legend
```

The important hand-offs:

- **Export → browser.** The browser trusts three things the export fixed: the input name `input`, the shape `1×3×224×224`, and the class order. `labels.json` must come from the same model as `model.onnx`. The script writes both together for exactly this reason.
- **Preprocessing contract.** Python's `preprocess()` and the browser's `toTensor()` are two copies of the same recipe. The Python one is the reference. If you change one (different size, different mean/std), you must change the other, or the browser silently gets worse.
- **`scale` is a display-only thing.** Box and tiles live in original pixels. `scale` is applied only when drawing. So tiles are always cut from full-resolution data.
- **`src` vs `cell`.** `src` goes to the model (Job 7). `cell` goes to drawing (Job 8). They are equal except for the last row/column of big boxes.
- **`index` is the shared key.** The model output `index` is used three ways: looked up in `labels` for text, fed to `color()` for the overlay, and used to group the legend.

---

## 5. Important External Pieces

| Piece | Role |
|---|---|
| **ResNet18 (ImageNet-1k weights, `IMAGENET1K_V1`)** | The brain. A well-known 18-layer convolutional network trained to sort photos into 1000 everyday categories (animals, foods, objects). It can only answer with one of those 1000 names. It has no "nothing here" class, which is why empty table tiles still get a low-confidence guess. |
| **PyTorch + torchvision** | Python only. Supplies the trained model and its class names, and performs the ONNX export. |
| **ONNX** | The file format bridging Python and the browser. |
| **ONNX Runtime (Python, `onnxruntime`)** | Runs `model.onnx` on CPU for the reference top-5. Using the same exported file (not PyTorch directly) means the check tests the browser against the identical model. |
| **ONNX Runtime Web (`onnxruntime-web` 1.31.1)** | Runs `model.onnx` in the browser. Pinned to an exact version in `package.json`. Loaded from `node_modules` through an import map, no bundler. |
| **WebGPU** | Browser API to run computations on the graphics card. Fast path. Needs recent Chrome/Edge. |
| **WebAssembly (WASM)** | Near-native CPU code in the browser. Fallback path. Works almost everywhere, slower. |
| **Browser canvas APIs** (`createImageBitmap`, `OffscreenCanvas`, `getImageData`) | Decode the image, crop + resize regions, and read pixel values. These do the resizing that Python does with Pillow. |
| **uv** | Runs the Python script with its dependencies declared inline at the top of the file (`# /// script`), so no separate requirements file or virtualenv setup is needed. |
| **`python3 -m http.server`** | Only serves the files. Browsers will not `fetch()` `model.onnx` from a `file://` page, so a tiny local web server is required. It does no computation. |

---

## 6. End-to-End Example

Image: `tabletop-object-grid.png`, showing a banana, orange, mug, keyboard, shoe, and cat on a table.

**Setup.**

1. `npm ci` installs `onnxruntime-web` 1.31.1.
2. `uv run export_and_reference.py` writes `model.onnx` and `labels.json`, then classifies the whole tabletop image and prints a top-5 with `684 ocarina` first.
3. Start the server, open `http://127.0.0.1:8765/`.

**Page load.** The page fetches both files, WebGPU loads, the warm-up runs. Status: `Model ready (webgpu). Pick an image.`

**Pick the image.** Suppose it is 1600×1200. `scale = 900 / 1600 = 0.5625`, so the canvas is 900×675.

**Box around the banana.** You drag a rectangle around it on screen. Converted to image pixels it is, say, 180×140 at (60, 210).

- Job 6: both sides under 224, so **1 tile**. `src = cell = the whole box`.
- Job 7: the 180×140 crop is stretched into 224×224, normalized, reordered, and run. The highest of the 1000 scores is at index 954. Softmax gives 0.997.
- Job 8: `labels[954]` = "banana". The tile is filled with class 954's color. Status: `banana — 99.7%  (box 180×140 at 60,210; webgpu, … ms)`. Legend: `banana — 1 tile, mean 99.7%`.

(The README reports `banana — 99.7%` and `orange — 98.8%` at about 20 ms on WebGPU for single boxes on this image.)

**Box over most of the image.** You drag a large box. Job 6 cuts it into a grid: the README reports **18 tiles** for this case. Tiles run one by one; each colors in as it finishes. Tiles over objects get `banana`, `orange`, `coffee mug`, `computer keyboard`, `running shoe`, `tabby`. Tiles over plain table still get *some* class, with low confidence, because ResNet18 has no "background" option. The legend lists each class with its tile count and mean confidence, most common first.

**Change your mind mid-run.** If you drag a new box while tile 7 of 18 is running, `job` increments. The old job stops after tile 7, the canvas clears, and the new box starts.

---

## 7. The Simplest Mental Model

It's a pre-trained photo classifier moved into the browser.

A Python script takes ResNet18, freezes it into `model.onnx`, and writes `labels.json`: the list that turns the model's output number into a word. The web page loads both, runs the model on your GPU (or CPU if needed), and waits.

You draw a box. The page cuts that box into 224×224 squares, turns each square's pixels into the exact numbers the model was trained on, and asks the model "which of your 1000 classes is this?" The model answers with a class number and a score. `labels.json` turns the number into a name, the number also picks a color, and the page paints the answer back onto your image.

Python and the browser use the same recipe and the same model file, so the Python printout proves the browser is doing it right.
