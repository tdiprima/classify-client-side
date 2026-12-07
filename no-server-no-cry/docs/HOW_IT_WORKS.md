# How this image guessing app works

Pick a photo and the page gives you its best guesses about what's in it. Want to know what it sees in one corner? Draw a box around that part. The whole thing runs in your browser, so your photo stays on your device.

## What you do

1. **Open the page.** It downloads a small AI model (about 15 MB). The part that learned to recognize patterns in pictures. Once it's ready, the image picker unlocks.
2. **Pick a photo.** The page shows it and automatically guesses what's in the whole image.
3. **Drag a box around something.** A red outline follows your pointer. When you let go, the page makes a copy of just that area and asks the model to guess again.
4. **Click without dragging to reset.** The red box goes away, and the page checks the whole photo again. A box under 5 pixels wide **or** tall also counts as a click.

## What happens behind the scenes

**Your browser does the work.** On startup, the page checks for WebGPU, a browser feature that lets it use your graphics processor for the model's math. If WebGPU is missing, the page uses WebAssembly (WASM) to run the math on your regular processor. The page picks once at startup. If it picks WebGPU and that later fails, it stays on that choice.

**Your photo stays local.** The browser opens the file from your device and draws it on a *canvas*, a drawing area on the page. The page can display the photo smaller so it fits on your screen while keeping all the original pixels. When you drag, the app translates where you pointed on screen into the matching spot in the full-size photo. So if the preview is one-quarter the original width, moving 100 pixels across the preview means moving 400 pixels across the original. You can drag in any direction, and the box stops at the image edges.

**The model gets its own copy.** The app copies the chosen area from the original photo onto a second, hidden canvas. That keeps the red outline out of the crop. The whole image goes through the same process when you first pick a photo or click to reset. A browser library called Transformers.js resizes the copy to fit the model and turns its response into a ranked list of guesses.

## How to read the guesses

The app shows the top five guesses with a confidence score for each. A result like **tiger · 72.2%** means "tiger" scored 72.2% on this run. Treat it as the model's best guess. MobileNetV4, the model used here, picks from 1,000 preset categories, so it can only suggest labels it already knows.

You'll see **Thinking...** while the model runs. Afterward, the status line shows how long the classifier call took, which engine ran it, and how wide and tall the selected area was in pixels.

Here's what happened in the project's tiger demo in Chrome using WebGPU.

| What the model saw | Top guess | Time |
| --- | --- | ---: |
| The whole 612 × 408 photo | Tiger, 61.5% | 1,122 ms |
| Just the face in a 190 × 130 crop | Tiger, 72.2% | 34 ms |

The face crop scored higher in this demo. The first run also included warm-up, so the two times reflect more than the difference in crop size.

## If something gets stuck

- **The image picker is still locked.** The model is loading. If the page shows a loading error, reload to try again.
- **The file won't open.** The browser couldn't read it as an image. The status line tells you, and the previous image stays in place.
- **The new box shows up but the answer doesn't change.** The app handles one request at a time. If you finish drawing while it's still working, it skips that request. Draw the box again once it's done.
- **The status says `Model failed:`.** The app displays the reason and lets you try another classification.

## What the app uses

The whole app lives in one file, `index.html`. A basic file server can send that page to your browser. The browser then fetches Transformers.js 4.3.2 from jsDelivr and the MobileNetV4 model from Hugging Face. It can cache the model files for later visits. The server delivers the page, and your browser handles the photo and the guesses.

```
 page opens
     |
     v
 pick engine ---------> WebGPU if available, else CPU (WASM)
     |
     v
 download + prepare model -----> fails? show error, picker stays locked
     |
     v
 user picks image --> decode --> paint on canvas
     |                               |
     |                               v
     |                     classify WHOLE image
     v
 user drags on canvas
     |
     +-- tiny movement (a click) --> region = whole image
     +-- real drag ----------------> region = the box
     |
     v
 crop region --> run model --> show guesses + timing
```

<br>
