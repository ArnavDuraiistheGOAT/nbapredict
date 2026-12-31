import { FilesetResolver, ObjectDetector } from "@mediapipe/tasks-vision";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite";

export async function createDetector(onStatus = () => {}) {
  onStatus("Loading computer vision runtime…");
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);

  const options = {
    baseOptions: { modelAssetPath: MODEL_URL },
    runningMode: "IMAGE",
    scoreThreshold: 0.35,
    maxResults: 35,
    categoryAllowlist: ["person", "sports ball"]
  };

  // Some browsers/devices cannot initialize MediaPipe's GPU delegate.
  // Retry with CPU so processing can still work.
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
      throw new Error(
        "The vision model could not load. Check your internet connection, then refresh and try again. If it still fails, open the browser console for the detailed error."
      );
    }
  }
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
      x: (box.originX + box.width / 2) / canvas.width,
      y: (box.originY + box.height) / canvas.height,
      score: category.score || 0
    };
  }).filter(Boolean);
}
