# Classify Client-Side 🧠 

Image classification. Right in your browser. Your GPU does the heavy lifting, your data stays yours, and there's no backend to babysit.

## Does everything really need a server?

Normally, running an AI model on an image means setting up a GPU server, building an upload API, maintaining infrastructure, and paying for the privilege.

That's a lot of moving parts just to ask, "Hey, what's in this picture?"

Then there's the privacy issue. Sending images to a remote server gets complicated pretty quickly when you're dealing with sensitive data, especially medical images.

And what if you only care about one tiny part of an image? Why upload the entire thing?

There's a better way.

## Bring the model to the image

Instead of sending your image to an AI model somewhere else, this project brings the AI model directly to your browser.

The browser downloads a lightweight vision model, loads it up, and handles the computation locally.

Here's what makes it work:

- **Your GPU is the server.** WebGPU lets the model use your device's graphics hardware directly. No WebGPU? No problem. WebAssembly provides a CPU fallback.
- **Your image stays put.** The image is loaded directly from your device into the browser. No image uploads. No remote inference. No unnecessary data exposure.
- **Ask about what actually matters.** Drag a box around something in the image, and the model classifies just that region. Want the whole picture? Give it a click.
- **One file. Seriously.** The entire application lives in a single `index.html`. No framework, no build pipeline, no dependency jungle. Just one pinned dependency: [Transformers.js](https://huggingface.co/docs/transformers.js) 4.3.2.

Under the hood is [MobileNetV4](https://huggingface.co/onnx-community/mobilenetv4_conv_small.e2400_r224_in1k), a roughly 15 MB vision model trained on 1,000 ImageNet categories.

The browser caches the model after the first visit, so subsequent visits don't normally require downloading it again.

## A tale of two tigers

Let's put it to the test with a 612 × 408 photo of a tiger, running in Chrome with WebGPU enabled.

| What we asked about | Top prediction | Inference time |
| --- | --- | --- |
| The entire image | Tiger, 61.5% | 1,122 ms (includes initial warm-up) |
| A 190 × 130 selection around its face | Tiger, 72.2% | 34 ms |

Same tiger. Same model. Different question.

Focusing on the tiger's face produced a higher confidence score, and the warmed-up model returned a result in just 34 milliseconds.

That's fast enough to make interacting with an image feel almost instantaneous.

The status line beneath the image picker reports the processing time, inference engine, and selected region size for every run. No guessing about what's happening behind the scenes.

## Why this is actually useful

This isn't just about making AI recognize a tiger. It's about exploring a different way to deliver AI-powered tools.

### Instant feedback

Draw a box. Get an answer. Repeat.

No uploading files, waiting in a job queue, or competing for time on a shared GPU. Once the model is loaded, the interaction happens right where you're working.

### Privacy by architecture

The best way to avoid exposing image data during transmission is to not transmit it in the first place.

Keeping images on the workstation eliminates the need to send them to a remote inference service. That's particularly interesting in healthcare and research environments, where sensitive data introduces additional security and compliance considerations.

### The lowest possible barrier to entry

Open a URL. Pick an image. That's it.

No application installation, user account, VPN, or dedicated GPU allocation is required by the application itself.

This makes it especially useful for quick demonstrations, research prototypes, and sharing models with collaborators outside the university.

### Save the cluster for the big stuff

Not every AI inference request deserves a spot on a GPU cluster.

Small, interactive tasks can happen on the user's device, leaving centralized computing resources available for training, large-scale inference, and computationally expensive research.

### Scaling without the infrastructure headache

One user? One device doing the work.

A hundred users? A hundred devices doing the work.

Because inference is distributed across users' devices, adding more users doesn't translate into additional centralized GPU demand. Static hosting and model distribution still have costs, but there's no inference server to scale.

**Bring your own compute, essentially.**

## Give it a spin

You'll need Python 3 to serve the HTML file and a reasonably current browser. An internet connection is required on the first load to download the library and model.

From the project directory:

```
cd no-server-no-cry
python3 -m http.server 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

1. Wait for **Model ready**.
2. Pick an image. The model automatically classifies the whole thing.
3. Drag a box around something interesting to classify just that region.
4. Click the image without dragging to return to whole-image classification.

That's the entire workflow. No API keys, containers, or GPU server provisioning.

## Want to swap out the brain?

MobileNetV4 is just the model this demo happens to use.

To experiment with another model, change the `MODEL` constant near the top of the script in `index.html` to a compatible image-classification model on Hugging Face with ONNX files.

Same interface. Different brain.

This opens the door to experimenting with more specialized models without rebuilding the entire application.

## Known limits (because nothing is magic)

- **Accessibility:** Region selection currently requires a mouse or touch screen. Keyboard-only users can classify the whole image, but cannot draw a selection.
- **Testing:** Touch dragging, CPU fallback, and very large images still need testing.
- **Model knowledge:** MobileNetV4 recognizes everyday ImageNet categories. It isn't a specialized medical or scientific model.
- **Hardware matters:** Performance depends on the user's device, browser, and available computing resources. Your mileage may vary.
- **Privacy isn't automatic compliance:** Local inference reduces data exposure, but production use with sensitive information still requires appropriate security and compliance review.

## The bigger picture

AI doesn't always need to live in a data center.

For lightweight, interactive inference, modern browsers are becoming surprisingly capable computing environments. WebGPU and WebAssembly make it possible to deliver AI-powered applications without the traditional backend infrastructure.

This project is a small demonstration of that idea, with potentially much bigger applications in research, healthcare, education, and privacy-conscious computing.

Sometimes the best infrastructure is the infrastructure you don't have to build.

**No backend. No inference API. No GPU queue.**

**No Server, No Cry.**

<br>
