#!/usr/bin/env python3
"""CourtVision offline YOLOv8 + ByteTrack reconstruction pipeline."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from sklearn.cluster import KMeans


COURT_W, COURT_H = 940, 500
PLAYER_CLASS = 0
BALL_CLASS = 32
TEAM_PALETTE = [(70, 200, 255), (255, 150, 80)]  # BGR
BALL_COLOR = (40, 145, 255)


def choose_court_points(frame: np.ndarray) -> np.ndarray:
    """Let the user click full-court corners: near-left, near-right, far-right, far-left."""
    display = frame.copy()
    points: list[tuple[int, int]] = []
    names = ["Near-left corner", "Near-right corner", "Far-right corner", "Far-left corner"]

    def on_mouse(event, x, y, _flags, _userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            cv2.circle(display, (x, y), 7, (0, 190, 255), -1)
            cv2.putText(display, str(len(points)), (x + 9, y - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Court calibration", display)

    cv2.namedWindow("Court calibration", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Court calibration", on_mouse)
    print("\nClick the four OUTER court corners in order:")
    for i, name in enumerate(names, 1):
        print(f"  {i}. {name}")
    print("Press r to reset the points, or Enter after all four are selected.")
    while True:
        prompt = display.copy()
        cv2.putText(prompt, f"Select {4-len(points)} more court point(s)",
                    (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
        cv2.imshow("Court calibration", prompt)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            points.clear()
            display = frame.copy()
        elif key in (10, 13) and len(points) == 4:
            break
        elif key == 27:
            cv2.destroyWindow("Court calibration")
            raise RuntimeError("Calibration cancelled.")
    cv2.destroyWindow("Court calibration")
    return np.asarray(points, dtype=np.float32)


def make_court_template() -> np.ndarray:
    court = np.full((COURT_H, COURT_W, 3), (43, 83, 63), dtype=np.uint8)
    white = (225, 235, 220)
    cv2.rectangle(court, (12, 12), (COURT_W - 12, COURT_H - 12), white, 2)
    cv2.line(court, (COURT_W // 2, 12), (COURT_W // 2, COURT_H - 12), white, 2)
    cv2.circle(court, (COURT_W // 2, COURT_H // 2), 60, white, 2)
    for x, direction in [(12, 1), (COURT_W - 12, -1)]:
        hoop_x = x + direction * 62
        cv2.rectangle(court, (min(x, x + direction * 190), 155),
                      (max(x, x + direction * 190), 345), white, 2)
        cv2.circle(court, (hoop_x, COURT_H // 2), 7, (80, 170, 255), 2)
        cv2.ellipse(court, (hoop_x, COURT_H // 2), (165, 165), 0,
                    90 if direction == 1 else 270,
                    270 if direction == 1 else 90, white, 2)
    cv2.putText(court, "COURTVISION  |  2D TRACK MAP", (COURT_W // 2 - 155, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, white, 1)
    return court


def torso_feature(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(int)
    width, height = x2 - x1, y2 - y1
    left = max(0, x1 + int(width * 0.22))
    right = min(frame.shape[1], x2 - int(width * 0.22))
    top = max(0, y1 + int(height * 0.18))
    bottom = min(frame.shape[0], y1 + int(height * 0.58))
    if right <= left or bottom <= top:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)
    crop = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3)
    # Exclude very dark/bright and nearly gray pixels to reduce shorts/background influence.
    useful = pixels[(pixels[:, 1] > 45) & (pixels[:, 2] > 35) & (pixels[:, 2] < 245)]
    if len(useful) < 5:
        useful = pixels
    return np.median(useful, axis=0).astype(np.float32)


def classify_teams(features_by_track: dict[int, list[np.ndarray]]) -> dict[int, int]:
    ids, vectors = [], []
    for track_id, values in features_by_track.items():
        if values:
            ids.append(track_id)
            vectors.append(np.median(np.asarray(values), axis=0))
    if len(vectors) < 2:
        return {track_id: 0 for track_id in ids}
    data = np.asarray(vectors, dtype=np.float32)
    # Hue is circular; represent it with sine/cosine before clustering.
    hue = data[:, 0] * (2 * np.pi / 180.0)
    samples = np.column_stack([np.sin(hue), np.cos(hue), data[:, 1] / 255.0,
                               data[:, 2] / 255.0]).astype(np.float32)
    clusters = min(2, len(samples))
    model = KMeans(n_clusters=clusters, random_state=7, n_init=10)
    labels = model.fit_predict(samples)
    return {track_id: int(label) for track_id, label in zip(ids, labels)}


def draw_track_map(court_base: np.ndarray, tracks: list[dict], trails: dict[int, list[tuple[int, int]]],
                   team_by_id: dict[int, int]) -> np.ndarray:
    canvas = court_base.copy()
    for track_id, trail in trails.items():
        if len(trail) > 1:
            cv2.polylines(canvas, [np.asarray(trail, dtype=np.int32)], False,
                          (165, 175, 190), 2, cv2.LINE_AA)
    for item in tracks:
        point = item["court"]
        if point is None:
            continue
        x, y = point
        if item["kind"] == "ball":
            cv2.circle(canvas, (x, y), 8, BALL_COLOR, -1, cv2.LINE_AA)
            cv2.putText(canvas, "BALL", (x + 10, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        else:
            team = team_by_id.get(item["id"], 0)
            color = TEAM_PALETTE[team % len(TEAM_PALETTE)]
            cv2.circle(canvas, (x, y), 10, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), 10, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"P{item['id']}", (x + 12, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct basketball video with YOLOv8 and ByteTrack.")
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics YOLOv8 model weights")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--device", default=None, help="Optional Ultralytics device, e.g. 0 or cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, first_frame = cap.read()
    if not ok:
        raise SystemExit("The input video contains no readable frames.")

    source_points = choose_court_points(first_frame)
    destination_points = np.asarray(
        [(12, 12), (COURT_W - 12, 12), (COURT_W - 12, COURT_H - 12), (12, COURT_H - 12)],
        dtype=np.float32,
    )
    homography, inliers = cv2.findHomography(source_points, destination_points, method=0)
    if homography is None:
        raise SystemExit("Could not calculate homography. Re-select four non-collinear court points.")

    print("Loading YOLOv8 model…")
    model = YOLO(args.model)
    tracker = sv.ByteTrack()
    detections_by_frame: list[list[dict]] = []
    features_by_track: dict[int, list[np.ndarray]] = defaultdict(list)

    frame_index = 0
    frame = first_frame
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    while True:
        result = model.predict(frame, conf=args.conf, classes=[PLAYER_CLASS, BALL_CLASS],
                               device=args.device, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        if len(detections):
            detections = tracker.update_with_detections(detections)
        frame_items = []
        for i in range(len(detections)):
            box = detections.xyxy[i].astype(float)
            class_id = int(detections.class_id[i]) if detections.class_id is not None else -1
            track_id = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
            kind = "player" if class_id == PLAYER_CLASS else "ball"
            foot_x = (box[0] + box[2]) / 2.0
            foot_y = box[3]
            projected = cv2.perspectiveTransform(
                np.asarray([[[foot_x, foot_y]]], dtype=np.float32), homography
            )[0, 0]
            court_point = (int(round(projected[0])), int(round(projected[1])))
            feature = None
            if kind == "player" and track_id >= 0:
                feature = torso_feature(frame, box)
                features_by_track[track_id].append(feature)
            frame_items.append({
                "id": track_id, "kind": kind, "box": box, "court": court_point,
                "confidence": float(detections.confidence[i]) if detections.confidence is not None else 0.0,
            })
        detections_by_frame.append(frame_items)
        frame_index += 1
        if total and (frame_index % 30 == 0 or frame_index == total):
            print(f"Processed {frame_index}/{total} frames", end="\r")
        ok, frame = cap.read()
        if not ok:
            break
    cap.release()
    print(f"\nFinished detection on {frame_index} frames.")

    team_by_id = classify_teams(features_by_track)
    court_base = make_court_template()
    output_video = args.output / f"{args.video.stem}_courtvision.mp4"
    csv_path = args.output / f"{args.video.stem}_tracks.csv"
    cap = cv2.VideoCapture(str(args.video))
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width + COURT_W, max(height, COURT_H)))
    trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
    with csv_path.open("w", newline="") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow(["frame", "time_seconds", "track_id", "object_type",
                             "team_cluster", "court_x_px", "court_y_px", "confidence"])
        index = 0
        while index < len(detections_by_frame):
            ok, original = cap.read()
            if not ok:
                break
            items = detections_by_frame[index]
            for item in items:
                x1, y1, x2, y2 = item["box"].astype(int)
                color = BALL_COLOR if item["kind"] == "ball" else TEAM_PALETTE[
                    team_by_id.get(item["id"], 0) % len(TEAM_PALETTE)]
                cv2.rectangle(original, (x1, y1), (x2, y2), color, 2)
                label = "BALL" if item["kind"] == "ball" else f"P{item['id']}"
                cv2.putText(original, label, (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                if item["id"] >= 0 and item["court"] is not None:
                    trails[item["id"]].append(item["court"])
                    trails[item["id"]] = trails[item["id"]][-35:]
                point = item["court"]
                csv_writer.writerow([index, f"{index / fps:.3f}", item["id"], item["kind"],
                                     team_by_id.get(item["id"], "") if item["kind"] == "player" else "",
                                     point[0], point[1], f"{item['confidence']:.4f}"])
            minimap = draw_track_map(court_base, items, trails, team_by_id)
            panel_h = max(height, COURT_H)
            left = cv2.resize(original, (width, panel_h), interpolation=cv2.INTER_AREA)
            right = cv2.resize(minimap, (COURT_W, panel_h), interpolation=cv2.INTER_AREA)
            combined = np.hstack([left, right])
            writer.write(combined)
            index += 1
            if index % 60 == 0:
                print(f"Rendering {index}/{len(detections_by_frame)} frames", end="\r")
    cap.release()
    writer.release()
    print(f"\nSaved video: {output_video}")
    print(f"Saved coordinates: {csv_path}")
    print("Team clusters are visual jersey-color groups, not verified real-world team identities.")


if __name__ == "__main__":
    main()
