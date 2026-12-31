import { FilesetResolver, ObjectDetector } from "@mediapipe/tasks-vision";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite";

export async function createDetector(onStatus = () => {}) {
  onStatus("Loading computer vision model…");
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
  const detector = await ObjectDetector.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: MODEL_URL,
      delegate: "GPU"
    },
    runningMode: "IMAGE",
    scoreThreshold: 0.35,
    maxResults: 35,
    categoryAllowlist: ["person", "sports ball"]
  });
  return detector;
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
