import "./style.css";
import { createDetector, detectObjects } from "./vision.js";
import { CentroidTracker, assignTeamColors } from "./tracker.js";
import { calculateHomography, projectPoint } from "./homography.js";
import { detectActiveHalf, renderCourt, toCourtPoint } from "./court.js";

const $ = (id) => document.getElementById(id);
const videoInput = $("videoInput");
const video = $("sourceVideo");
const calibrationCanvas = $("calibrationCanvas");
const calibrationContext = calibrationCanvas.getContext("2d");
const processButton = $("processButton");
const playButton = $("playButton");
const timeline = $("timeline");
const courtSvg = $("courtSvg");
const courtEmpty = $("courtEmpty");
const points = [];
let videoUrl = null;
let detector = null;
let frames = [];
let homography = null;
let activeHalf = "left";
let duration = 0;
let frameTimer = null;
let animationRequest = null;
let playbackStartedAt = 0;
let playbackStartTime = 0;
let currentFrameIndex = 0;
let processing = false;

function setStatus(message) {
  $("processStatus").textContent = message;
}

function formatTime(seconds) {
  const safe = Math.max(0, seconds || 0);
  const minutes = Math.floor(safe / 60);
  const remainder = (safe % 60).toFixed(1).padStart(4, "0");
  return `${String(minutes).padStart(2, "0")}:${remainder}`;
}

function waitForSeek() {
  return new Promise((resolve) => {
    if (video.readyState >= 2 && Math.abs(video.currentTime - video.dataset.requestedTime) < 0.025) {
      resolve();
      return;
    }
    const done = () => {
      video.removeEventListener("seeked", done);
      resolve();
    };
    video.addEventListener("seeked", done, { once: true });
    window.setTimeout(done, 2500);
  });
}

async function seekTo(time) {
  const target = Math.min(Math.max(0, time), Math.max(0, duration - 0.01));
  video.dataset.requestedTime = String(target);
  if (Math.abs(video.currentTime - target) < 0.02) return;
  video.currentTime = target;
  await waitForSeek();
}

async function drawCalibrationFrame() {
  if (!video.src || !Number.isFinite(video.duration)) return;
  await seekTo(Math.min(0.5, video.duration / 2));
  calibrationContext.drawImage(video, 0, 0, calibrationCanvas.width, calibrationCanvas.height);
  $("canvasEmpty").classList.add("hidden");
  updateCalibrationUI();
}

function updateCalibrationUI() {
  $("calibrationStatus").textContent = `${points.length} / 4 points selected`;
  $("undoPoint").disabled = points.length === 0;
  $("clearPoints").disabled = points.length === 0;
  for (let i = 0; i < 4; i += 1) {
    $(`point${i + 1}`).textContent = points[i] ? "SET" : "WAITING";
    $(`point${i + 1}`).classList.toggle("point-set", Boolean(points[i]));
  }
  calibrationContext.drawImage(video, 0, 0, calibrationCanvas.width, calibrationCanvas.height);
  points.forEach((point, index) => {
    calibrationContext.beginPath();
    calibrationContext.arc(point.x, point.y, 7, 0, Math.PI * 2);
    calibrationContext.fillStyle = "#f4a34d";
    calibrationContext.fill();
    calibrationContext.lineWidth = 2;
    calibrationContext.strokeStyle = "#fff";
    calibrationContext.stroke();
    calibrationContext.fillStyle = "#101b29";
    calibrationContext.font = "bold 11px sans-serif";
    calibrationContext.textAlign = "center";
    calibrationContext.textBaseline = "middle";
    calibrationContext.fillText(String(index + 1), point.x, point.y);
  });
  if (points.length === 4) {
    calibrationContext.beginPath();
    calibrationContext.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < 4; i += 1) calibrationContext.lineTo(points[i].x, points[i].y);
    calibrationContext.closePath();
    calibrationContext.strokeStyle = "#f4a34d";
    calibrationContext.lineWidth = 2;
    calibrationContext.stroke();
  }
}

function clearCalibration() {
  points.length = 0;
  homography = null;
  updateCalibrationUI();
  $("calibrationResult").innerHTML = '<span class="result-icon">◎</span><span>Calibration is optional. Without it, the replay uses normalized video coordinates.</span>';
}

calibrationCanvas.addEventListener("click", (event) => {
  if (!video.src || points.length >= 4 || processing) return;
  const rect = calibrationCanvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * calibrationCanvas.width / rect.width;
  const y = (event.clientY - rect.top) * calibrationCanvas.height / rect.height;
  points.push({ x, y });
  updateCalibrationUI();
  if (points.length === 4) {
    try {
      homography = calculateHomography(points.map((point) => [point.x / calibrationCanvas.width, point.y / calibrationCanvas.height]));
      $("calibrationResult").innerHTML = '<span class="result-icon success">✓</span><span>Court transform calculated. The four points map to the 2D court corners.</span>';
    } catch (error) {
      homography = null;
      $("calibrationResult").innerHTML = `<span class="result-icon warning">!</span><span>${error.message} Clear the points and select them again.</span>`;
    }
  }
});

$("undoPoint").addEventListener("click", () => {
  points.pop();
  homography = null;
  updateCalibrationUI();
});
$("clearPoints").addEventListener("click", clearCalibration);

videoInput.addEventListener("change", async () => {
  const file = videoInput.files?.[0];
  if (!file) return;
  if (videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = URL.createObjectURL(file);
  video.src = videoUrl;
  video.load();
  $("uploadTitle").textContent = file.name;
  $("uploadHint").textContent = "Video loaded · ready to calibrate";
  $("fileName").textContent = file.name.toUpperCase().slice(0, 34);
  $("processButton").disabled = false;
  $("durationValue").textContent = "Loading…";
  $("resolutionValue").textContent = "Loading…";
  $("processStatus").textContent = "Video loaded";
  $("progressBar").style.width = "0%";
  $("progressPercent").textContent = "0%";
  frames = [];
  currentFrameIndex = 0;
  homography = null;
  points.length = 0;
  stopReplay();
  $("framesMetric").textContent = "—";
  $("playersMetric").textContent = "—";
  $("ballMetric").textContent = "—";
  $("samplingMetric").textContent = "—";
  $("courtEmpty").classList.remove("hidden");
  courtSvg.querySelector("#dynamicTracks")?.remove();
  video.onloadedmetadata = async () => {
    duration = video.duration;
    $("durationValue").textContent = formatTime(duration);
    $("resolutionValue").textContent = `${video.videoWidth} × ${video.videoHeight}`;
    await drawCalibrationFrame();
    setStatus("Ready to process");
  };
});

const dropzone = $("dropzone");
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragging"));
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragging");
  const file = event.dataTransfer.files?.[0];
  if (file && file.type.startsWith("video/")) {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    videoInput.files = transfer.files;
    videoInput.dispatchEvent(new Event("change"));
  }
});

processButton.addEventListener("click", async () => {
  if (!video.src || processing) return;
  processing = true;
  processButton.disabled = true;
  processButton.textContent = "PROCESSING…";
  stopReplay();
  frames = [];
  const tracker = new CentroidTracker();
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 360;
  const context = canvas.getContext("2d", { willReadFrequently: false });
  try {
    if (!detector) detector = await createDetector(setStatus);
    const sampleCount = Math.max(2, Math.min(360, Math.ceil(duration * 8)));
    const interval = duration / sampleCount;
    for (let index = 0; index < sampleCount; index += 1) {
      const timestamp = Math.min(duration - 0.03, index * interval);
      await seekTo(timestamp);
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const detections = detectObjects(detector, canvas);
      const tracks = tracker.update(detections);
      frames.push({ time: timestamp, tracks });
      const percent = Math.round(((index + 1) / sampleCount) * 100);
      $("progressBar").style.width = `${percent}%`;
      $("progressPercent").textContent = `${percent}%`;
      setStatus(`Analyzing frame ${index + 1} of ${sampleCount}`);
      if (index % 3 === 0) await new Promise((resolve) => window.setTimeout(resolve, 0));
    }
    const teamColors = assignTeamColors(frames);
    activeHalf = detectActiveHalf(frames, homography, projectPoint);
    const playerIds = new Set();
    let ballCount = 0;
    for (const frame of frames) {
      for (const track of frame.tracks) {
        if (track.kind === "player") playerIds.add(track.id);
        else ballCount += 1;
      }
    }
    $("framesMetric").textContent = String(frames.length);
    $("playersMetric").textContent = String(playerIds.size);
    $("ballMetric").textContent = String(ballCount);
    $("samplingMetric").textContent = `${(frames.length / duration).toFixed(1)} FPS`;
    $("replaySubtitle").textContent = `${frames.length} sampled frames · ${playerIds.size} player tracks · ${activeHalf} half mirrored · jersey teams ${teamColors.map((color) => color.toUpperCase()).join(" / ")}`;
    timeline.max = String(frames.length - 1);
    timeline.value = "0";
    timeline.disabled = false;
    playButton.disabled = false;
    $("exportButton").disabled = false;
    courtEmpty.classList.add("hidden");
    renderFrame(0);
    setStatus("Reconstruction complete");
  } catch (error) {
    console.error(error);
    setStatus(error.message || "Processing failed. Check model access and try again.");
    $("calibrationResult").innerHTML = '<span class="result-icon warning">!</span><span>Processing did not finish. Check your connection and browser console for details.</span>';
  } finally {
    processing = false;
    processButton.disabled = false;
    processButton.innerHTML = "<span>↻</span> RUN AGAIN";
  }
});

function renderFrame(index) {
  if (!frames.length) return;
  currentFrameIndex = Math.max(0, Math.min(frames.length - 1, index));
  timeline.value = String(currentFrameIndex);
  renderCourt(courtSvg, frames, frames[currentFrameIndex].time, homography, projectPoint, activeHalf);
  $("currentTime").textContent = formatTime(frames[currentFrameIndex].time);
  $("totalTime").textContent = formatTime(frames[frames.length - 1].time);
}

timeline.addEventListener("input", () => {
  stopReplay();
  renderFrame(Number(timeline.value));
});

function stopReplay() {
  if (frameTimer) window.clearInterval(frameTimer);
  if (animationRequest) window.cancelAnimationFrame(animationRequest);
  frameTimer = null;
  animationRequest = null;
  playButton.textContent = "▶";
}

playButton.addEventListener("click", () => {
  if (!frames.length) return;
  if (frameTimer || animationRequest) {
    stopReplay();
    return;
  }
  if (currentFrameIndex >= frames.length - 1) renderFrame(0);
  playButton.textContent = "Ⅱ";
  playbackStartTime = frames[currentFrameIndex].time;
  playbackStartedAt = performance.now();
  const animate = (now) => {
    const elapsed = (now - playbackStartedAt) / 1000;
    const targetTime = playbackStartTime + elapsed;
    const finalTime = frames[frames.length - 1].time;
    if (targetTime >= finalTime) {
      renderFrame(frames.length - 1);
      stopReplay();
      return;
    }
    let low = 0, high = frames.length - 1;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (frames[mid].time < targetTime) low = mid + 1;
      else high = mid;
    }
    currentFrameIndex = Math.max(0, low);
    timeline.value = String(currentFrameIndex);
    renderCourt(courtSvg, frames, targetTime, homography, projectPoint, activeHalf);
    $("currentTime").textContent = formatTime(targetTime);
    $("totalTime").textContent = formatTime(finalTime);
    animationRequest = window.requestAnimationFrame(animate);
  };
  animationRequest = window.requestAnimationFrame(animate);
});

$("exportButton").addEventListener("click", () => {
  if (!frames.length) return;
  const rows = ["frame,time_seconds,track_id,object_type,x_normalized,y_normalized,confidence"];
  for (let i = 0; i < frames.length; i += 1) {
    for (const track of frames[i].tracks) {
      const point = toCourtPoint(track, homography, projectPoint, activeHalf);
      rows.push([i, frames[i].time.toFixed(3), track.id, track.kind, point.x.toFixed(6), point.y.toFixed(6), track.score.toFixed(4)].join(","));
    }
  }
  const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "courtvision-reconstruction.csv";
  link.click();
  URL.revokeObjectURL(url);
});

window.addEventListener("beforeunload", () => {
  if (videoUrl) URL.revokeObjectURL(videoUrl);
  detector?.close();
});
