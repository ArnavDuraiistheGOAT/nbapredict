import { FilesetResolver, ObjectDetector } from "@mediapipe/tasks-vision";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite";

export async function createDetector(onStatus = () => {}) {
  onStatus("Loading computer vision runtime…");
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
  const options = {
    baseOptions: { modelAssetPath: MODEL_URL },
    runningMode: "IMAGE",
    scoreThreshold: 0.28,
    maxResults: 35,
    categoryAllowlist: ["person", "sports ball"]
  };
  try {
    onStatus("Loading vision model (GPU)…");
    return await ObjectDetector.createFromOptions(vision, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: "GPU" }
    });
  } catch (gpuError) {
    console.warn("GPU delegate unavailable; retrying on CPU.", gpuError);
    onStatus("GPU unavailable — retrying on CPU…");
    try {
      return await ObjectDetector.createFromOptions(vision, {
        ...options,
        baseOptions: { ...options.baseOptions, delegate: "CPU" }
      });
    } catch (cpuError) {
      console.error("MediaPipe failed on both GPU and CPU.", { gpuError, cpuError });
      throw new Error("The vision model could not load. Refresh and try again; check the browser console for details.");
    }
  }
}

// Estimate the dominant saturated color in the upper-body region of a person box.
// This is an approximation, not semantic jersey segmentation.
function sampleJerseyColor(canvas, box) {
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const left = Math.max(0, Math.floor(box.originX + box.width * 0.25));
  const top = Math.max(0, Math.floor(box.originY + box.height * 0.24));
  const width = Math.max(1, Math.min(canvas.width - left, Math.floor(box.width * 0.5)));
  const height = Math.max(1, Math.min(canvas.height - top, Math.floor(box.height * 0.34)));
  const pixels = context.getImageData(left, top, width, height).data;
  const bins = new Map();
  let fallbackR = 0, fallbackG = 0, fallbackB = 0, fallbackCount = 0;
  for (let i = 0; i < pixels.length; i += 16) {
    const r = pixels[i], g = pixels[i + 1], b = pixels[i + 2];
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    const saturation = max === 0 ? 0 : (max - min) / max;
    fallbackR += r; fallbackG += g; fallbackB += b; fallbackCount += 1;
    if (saturation < 0.22 || max < 35 || max > 248) continue;
    let hue = 0;
    if (max === r) hue = ((g - b) / (max - min) + 6) % 6;
    else if (max === g) hue = (b - r) / (max - min) + 2;
    else hue = (r - g) / (max - min) + 4;
    const bin = Math.round(hue * 30) % 180;
    const value = bins.get(bin) || { r: 0, g: 0, b: 0, count: 0 };
    value.r += r; value.g += g; value.b += b; value.count += 1;
    bins.set(bin, value);
  }
  let dominant = null;
  for (const value of bins.values()) if (!dominant || value.count > dominant.count) dominant = value;
  const value = dominant || {
    r: fallbackR, g: fallbackG, b: fallbackB, count: fallbackCount
  };
  const count = Math.max(1, value.count);
  return [
    Math.round(value.r / count),
    Math.round(value.g / count),
    Math.round(value.b / count)
  ];
}

export function detectObjects(detector, canvas) {
  const result = detector.detect(canvas);
  return (result.detections || []).map((detection) => {
    const category = detection.categories?.[0];
    const box = detection.boundingBox;
    if (!category || !box) return null;
    const kind = category.categoryName === "sports ball" ? "ball" : "player";
    return {
      kind,
      // Players are placed at their feet rather than their bounding-box center.
      x: (box.originX + box.width / 2) / canvas.width,
      y: (box.originY + box.height * (kind === "player" ? 0.94 : 0.5)) / canvas.height,
      score: category.score || 0,
      jerseyColor: kind === "player" ? sampleJerseyColor(canvas, box) : null
    };
  }).filter(Boolean);
}
