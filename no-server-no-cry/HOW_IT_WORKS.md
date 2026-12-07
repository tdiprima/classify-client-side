# How This System Works

## 1. What It Does

"No Server, No Cry" is a web page that tells you what is in a picture. It runs the AI model **inside your browser tab**. There is no backend server. Your image never leaves your machine.

You can ask about the whole picture, or drag a box and ask about just one part of it.

**Input → What the system does → Final output**

```
An image file on your computer
  (plus, optionally, a box you drag on it)
        │
        ▼
Cut out the region you care about, feed it to a small
vision model running on your GPU (or CPU), read its guesses
        │
        ▼
A ranked list of labels with confidence percentages
  e.g.  tiger, Panthera tigris: 72.2%
        + a status line: time taken, engine used, region size
```

The entire app is one file: `index.html`. About 150 lines of plain JavaScript, no build step, one external library (Transformers.js 4.3.2).

---

## 2. The Whole Process in 60 Seconds

1. **Page opens.** The script checks whether the browser has WebGPU. If yes, it plans to use the graphics card. If no, it falls back to WebAssembly on the CPU.
2. **Model loads.** It downloads a ~15 MB image model (MobileNetV4) from Hugging Face and prepares it to run. The file picker stays disabled until this finishes.
3. **You pick an image.** The file is read locally (no upload), decoded, and painted onto a canvas at full resolution.
4. **Whole image gets classified right away.** The app treats "the whole image" as one big box and sends it through the classify step.
5. **You drag a box (optional).** As you drag, a red rectangle is drawn live. Your mouse position on screen is converted into real image pixel coordinates.
6. **You let go.** If the box is big enough, just that region gets classified. If it was basically a click (smaller than 5 px either way), the whole image gets classified again.
7. **Classify.** The chosen region is copied onto a hidden canvas, turned into an in-memory image file, and handed to the model.
8. **Show results.** The model returns its top guesses with scores. They are listed as percentages, and the status line reports time, engine, and region size.

```
 ┌────────────────┐     ┌────────────────┐     ┌──────────────────┐
 │ Pick engine    │ ──▶ │ Load model     │ ──▶ │ Enable picker    │
 │ WebGPU / WASM  │     │ (download/cache)│    │                  │
 └────────────────┘     └────────────────┘     └────────┬─────────┘
                                                         │ user picks file
                                                         ▼
                                              ┌──────────────────────┐
                                              │ Decode image locally │
                                              │ paint on canvas      │
                                              └──────────┬───────────┘
                                                         │
                     ┌───────────────────────────────────┤
                     │ auto: whole image                 │ user drags / clicks
                     ▼                                   ▼
             ┌───────────────┐                ┌───────────────────────┐
             │ box = whole   │                │ screen px → image px  │
             │ image         │                │ build box, draw red   │
             └───────┬───────┘                │ tiny box? → whole img │
                     │                        └──────────┬────────────┘
                     └──────────────┬────────────────────┘
                                    ▼
                         ┌─────────────────────┐
                         │ Crop box → blob URL │
                         │ → model → guesses   │
                         └──────────┬──────────┘
                                    ▼
                         ┌─────────────────────┐
                         │ List labels + %     │
                         │ status: ms, engine, │
                         │ region size         │
                         └─────────────────────┘
```

---

## 3. The Major Jobs

### Job 1: Pick the Compute Engine

**What happens.** One line decides where the math will run:

```js
const device = navigator.gpu ? "webgpu" : "wasm";
```

**Why.** Neural networks are mostly big batches of multiply-and-add. A GPU does those in parallel and is much faster. Not every browser exposes the GPU to web pages, so there must be a fallback that always works.

**How.** `navigator.gpu` exists only when the browser supports **WebGPU** (a browser API that lets JavaScript use the graphics card for computation). If it's there, the engine is `"webgpu"`. Otherwise it is `"wasm"`, meaning **WebAssembly**: compiled code that runs on the CPU at near-native speed.

**Important detail.** This is a presence check only. It does not test whether WebGPU actually works on this machine. If the GPU path fails later, the model load throws, and Job 2's error branch shows the message. The code does not retry on WASM automatically.

**Output.** A string, `"webgpu"` or `"wasm"`. It goes to Job 2 (model loading) and is also shown to the user in every status message.

---

### Job 2: Download and Prepare the Model

**What happens.** The script builds a ready-to-call classifier function:

```js
classifier = await pipeline("image-classification", MODEL, { device });
```

`MODEL` is `"onnx-community/mobilenetv4_conv_small.e2400_r224_in1k"`.

**Why.** The model is the brain. Nothing can be classified until its weights are in memory and wired to the chosen engine.

**How it works, mechanically.**

- `pipeline` comes from **Transformers.js**, imported straight from a CDN at a pinned version (`@huggingface/transformers@4.3.2`). Pinning means a library update can't silently change behavior.
- Given a task name (`"image-classification"`) and a model ID, the library fetches the model's files from Hugging Face. These are the ONNX weights plus small config files. The config describes how to resize and normalize images, and it holds the list of class names.
- **ONNX** is a portable file format for trained models. The library hands it to ONNX Runtime Web, which executes it on WebGPU or WASM.
- The model is **MobileNetV4 (small)**, trained on **ImageNet-1k**: 1,000 everyday categories (animals, vehicles, household objects...). The `r224` in the name means it was trained on 224 × 224 pixel inputs.
- The download is about 15 MB the first time. The browser caches it, so later visits usually skip the download.
- `await` at the top level works because the script is `type="module"`. The whole rest of the script waits here until the model is ready.

**Decisions.**

- **Success:** status says `Model ready (running on webgpu). Pick an image.` and the file picker is enabled.
- **Failure** (no network, CDN blocked, GPU issue): status says `Could not load model: <reason>`. The picker **stays disabled**, so the user can't reach a broken classify step.

**Output.** `classifier`, a function you call with an image and it returns guesses. Job 5 uses it.

---

### Job 3: Load the User's Image Locally

**What happens.** When the user picks a file, it is decoded and painted onto the page's canvas. No network is involved.

**Why.** The model needs pixels, and the app needs a full-resolution copy so later crops are sharp. The privacy promise depends on this step never uploading anything.

**How it works, mechanically.**

1. `picker.files[0]` gives a `File` object. If the user cancelled, there is no file, and the handler stops.
2. `URL.createObjectURL(file)` makes a `blob:` URL. This is a local, temporary address that points at the file in browser memory. It is not a web address and nothing gets sent anywhere.
3. A new `Image` loads that URL. `await picked.decode()` waits until the browser has fully turned the file bytes into pixels. If the file isn't a valid image, `decode()` throws. The status then says `Could not read that image.` and the handler stops, leaving the previous image (if any) untouched.
4. In `finally`, the blob URL is revoked. This frees the memory link. The decoded `Image` keeps its pixels, so nothing is lost.
5. The canvas's internal size is set to the image's **natural** size (its true pixel dimensions). CSS (`max-width: 100%`) then shrinks how it *looks* on screen. So there are two coordinate systems: real image pixels, and on-screen pixels. Job 4 has to translate between them.
6. `draw()` paints the image. Then `classify(wholeImage())` runs immediately, so the user gets an answer without doing anything else.

**Output.** A decoded `image` held in a script variable, a visible canvas showing it, and an automatic first classification request (Job 5) for the box `{x: 0, y: 0, width, height}`.

---

### Job 4: Turn a Mouse Drag into an Image Region

**What happens.** The user drags on the canvas. The app draws a live red rectangle and, on release, works out which rectangle of **real image pixels** was selected.

**Why.** This is the app's main trick: asking about one part of the picture. A small object in a big photo gets lost when the model shrinks the whole thing to 224 × 224. Cropping to it first gives the model a closer look. In the README's tiger test, the face crop raised "tiger" from 61.5% to 72.2%.

**How it works, mechanically.**

**a) Screen point → image point** (`imagePoint`):

```js
const shown = canvas.getBoundingClientRect();
const scale = canvas.width / shown.width;   // image pixels per screen pixel
x = clamp((event.clientX - shown.left) * scale, 0, canvas.width)
y = clamp((event.clientY - shown.top)  * scale, 0, canvas.height)
```

- `clientX - shown.left` = how far into the canvas the pointer is, in screen pixels.
- Multiply by `scale` to get image pixels. Example: a 4000 px wide photo shown 640 px wide gives a scale of 6.25. A pointer 100 px in maps to image x = 625.
- The same horizontal scale is used for both axes. That is correct because CSS shrinks the canvas proportionally.
- Values are clamped to the image edges and rounded to whole pixels. Dragging past the edge still yields a valid box.

**b) Pointer events.**

- `pointerdown`: remember the start point. Call `setPointerCapture` so the canvas keeps receiving move/up events even if the pointer leaves it mid-drag.
- `pointermove`: only while a drag is in progress. Redraw the image, then draw the red box from start to the current point. The red line width is `max(2, canvas.width / 300)` image pixels, so it stays visible after CSS shrinks a huge image.
- `pointerup`: build the final box and clear the drag state.
- Pointer events cover mouse, pen and touch with one set of handlers. The CSS `touch-action: none` stops a finger drag from scrolling the page instead of drawing.

**c) Two corners → box** (`boxBetween`). It takes the smaller x and y as the top-left corner, and the absolute differences as width and height. So dragging up-left works the same as dragging down-right.

**Decision: drag or click?**

```js
const tooSmall = box.width < 5 || box.height < 5;
classify(tooSmall ? wholeImage() : box);
```

If either side is under 5 **image** pixels, it counts as a click. The red box is erased and the whole image is classified. This is how the user "resets" to whole-image mode. Note: it's 5 image pixels, not screen pixels. On a heavily shrunk large photo, even a small accidental wiggle on screen can exceed 5 image pixels and count as a drag.

**Output.** A box `{x, y, width, height}` in image pixels, sent to Job 5. The red rectangle stays on screen to show what was asked about.

---

### Job 5: Crop the Region and Run the Model

**What happens.** The selected box is cut out of the full-resolution image and fed to the model.

**Why.** The model only sees what it's given. Cropping is what makes "ask about this region" real.

**How it works, mechanically.**

1. **One at a time.** A `busy` flag guards the function. If a classification is already running, new requests are **dropped**, not queued. A fast double drag only answers the first.
2. **Clear old results.** The results list is emptied and the status shows `Thinking...`.
3. **Crop.** An `OffscreenCanvas` (an invisible canvas that never appears on the page) is created exactly the box's size. The 9-argument `drawImage` copies source rectangle `(box.x, box.y, box.width, box.height)` from the full-res image to `(0, 0)` on the new canvas, at 1:1 scale. Result: a new picture containing only the region.
4. **Package it.** `crop.convertToBlob()` encodes that canvas as an image file in memory (PNG by default). `URL.createObjectURL` gives it a local `blob:` URL, again with no network involved.
5. **Inference.** `await classifier(cropUrl)` runs the model. Inside Transformers.js, roughly:
   - read the image from the blob URL;
   - resize and normalize it the way the model's config says (MobileNetV4 here expects 224 × 224 input);
   - run the network on WebGPU or WASM, giving one raw score per ImageNet class (1,000 numbers);
   - convert raw scores to probabilities that sum to 1 (softmax), sort them, and keep the top few.
   - It returns an array like `[{ label, score }, ...]`. The code passes no `top_k` option, so the count is the library default. The library's own MobileNetV4 example returns 5.
6. **Timing.** `performance.now()` is read before and after the model call only. The reported milliseconds therefore measure inference, not cropping or drawing. The first run includes GPU warm-up (shader compilation), which is why it is much slower (1,122 ms vs 34 ms in the README).
7. **Cleanup.** The crop's blob URL is revoked.

**Errors.** Anything that throws (cropping, encoding, model) lands in `catch`. The status then shows `Model failed: <reason>`. `finally` always resets `busy`, so one failure doesn't lock the app.

**Output.** The `guesses` array plus the elapsed time, passed straight to Job 6.

---

### Job 6: Show the Answer

**What happens.** The guesses become a numbered list, and the status line summarizes the run.

**How.** For each guess it creates an `<li>` with `label: score%`. The score is multiplied by 100 and shown to one decimal place. The text is set with `textContent` (not HTML), so label text can't inject markup. The list keeps the model's order, highest first.

The status line reads, e.g.:

```
Done in 34 ms on webgpu. Region: 190 x 130 pixels.
```

The status `<p>` has `role="status"`, so screen readers announce updates like "Thinking..." and "Done...".

**Output.** What the user sees. The app then sits idle until the next drag, click, or new file.

---

## 4. How the Pieces Work Together

```
Job 1 ──device──▶ Job 2 ──classifier──────────────────────┐
                    │                                      │
                    └─ success enables picker              │
                                 │                         ▼
                              Job 3 ──image + first box──▶ Job 5 ──guesses, ms──▶ Job 6
                                 │                         ▲
                                 └─ canvas size ──▶ Job 4 ─┘ (box)
```

- **Job 1 → Job 2:** the engine choice decides where the model runs. It is also reused in every status message.
- **Job 2 → Job 3:** the picker is disabled until the model is ready. This gating is the only thing stopping a user from classifying with no model.
- **Job 3 → Job 4:** setting `canvas.width/height` to the image's natural size creates the "image pixel" coordinate system that Job 4 converts into.
- **Job 3 → Job 5:** the decoded `image` is the source every crop is cut from. It's the full-resolution original, not the shrunk on-screen version, so crops stay sharp.
- **Job 4 → Job 5:** the box is the only thing that changes between questions. The image and model stay the same.
- **Job 5 → Job 6:** guesses and timing flow straight through to the page.

Shared state is just a few script-level variables: `classifier`, `image`, `dragStart`, `busy`, and `device`.

---

## 5. Important External Pieces

| Piece | Role in the process |
| --- | --- |
| **Transformers.js 4.3.2** (from jsDelivr CDN) | Does all the AI work. It downloads model files, preprocesses the image (resize, normalize), runs the network, and turns raw outputs into sorted `{label, score}` results. The app only calls `pipeline(...)` and then `classifier(url)`. |
| **ONNX Runtime Web** (used inside Transformers.js) | The engine that executes the model math on WebGPU or WASM. The app never touches it directly. |
| **Hugging Face Hub** | Hosts the model files. Only **model files are downloaded from it**. Nothing about the user's image is sent. |
| **MobileNetV4 small, ImageNet-1k** | The actual classifier. It's small (~15 MB) and fast, and it knows 1,000 everyday categories. It is not a medical or scientific model. Swap it by changing the `MODEL` constant to another image-classification model that has ONNX files. |
| **WebGPU / WebAssembly** | Browser features that provide the compute: GPU if available, CPU otherwise. |
| **Browser canvas APIs** | `<canvas>` shows the image and the red box. `OffscreenCanvas` does the crop. `convertToBlob` + `createObjectURL` make the crop look like an image file the library can read. |
| **Any static file server** | Serves `index.html`, e.g. `python3 -m http.server 8000`. It does nothing else. |

---

## 6. End-to-End Example

Based on the README's tiger test: a 612 × 408 tiger photo in Chrome with WebGPU.

**Page load**

- `navigator.gpu` exists, so `device = "webgpu"`.
- `pipeline(...)` downloads MobileNetV4 (first visit; later visits use the cache).
- Status: `Model ready (running on webgpu). Pick an image.` Picker enabled.

**Pick `tiger.jpg`**

- The file is turned into a `blob:` URL, decoded into an `Image`, and the URL is revoked.
- Canvas set to 612 × 408 internally. On a narrow page CSS may display it smaller, say 600 px wide. Scale = 612 / 600 = 1.02.
- Image painted, then `classify({x:0, y:0, width:612, height:408})`.
- Crop = the whole image, encoded to a PNG blob, then given to the model.
- The model resizes it to its 224 input, runs it, and returns guesses. Top: tiger, 61.5%.
- The list shows `tiger, Panthera tigris: 61.5%` and four more. Status: `Done in 1122 ms on webgpu. Region: 612 x 408 pixels.` (slow because the first run warms up the GPU).

**Drag a box around the face**

- `pointerdown` at screen offset (300, 80), which maps to image point (306, 82).
- `pointermove` redraws the red box continuously.
- `pointerup` at screen offset (486, 207), which maps to image point (496, 211).
- `boxBetween` gives `{x:306, y:82, width:190, height:129}`. Both sides are ≥ 5, so it's a real drag. (The README reports 190 × 130; exact numbers depend on where you drag.)
- `classify(box)` copies only that 190 × 129 patch onto an `OffscreenCanvas`, then blob, then the model.
- The model now sees mostly tiger face, stretched to fill its 224 input. Top guess: tiger, 72.2%.
- Status: `Done in 34 ms on webgpu. Region: 190 x 129 pixels.` (fast: the model is warm).

**Click without dragging**

- Down and up at the same spot gives width 0 and height 0. `tooSmall` is true.
- The red box is erased, and the whole image is classified again, giving about 61.5% tiger.

---

## 7. The Simplest Mental Model

It loads a small image-recognition model into the browser tab, on the GPU if it can and the CPU if it can't. It reads your picture straight from disk into a canvas. It turns your mouse drag into a rectangle of real image pixels, or uses the whole image if you just click. It cuts that rectangle out into a hidden canvas and hands the cut-out to the model. Then it prints the model's top guesses as percentages, with how long it took.

**Picture in → crop the part you care about → tiny model on your own GPU → ranked guesses out.** No server ever sees the image.

---

**MobileNetV4** = A 15 MB model trained on 1,000 ImageNet categories to recognise patterns in pictures.

**WebGPU** = A browser feature that uses your graphics processor to do the model's maths.

**Transformers.js** = resizes the image copy to fit the model.

<br>
