# CourtVision — Play Reconstruction Lab

A browser-based basketball video reconstruction prototype. Upload a clip, optionally calibrate the visible court, detect people and the ball, track detections between sampled frames, and inspect a top-down 2D replay.

## Website (unchanged)

The Vite website remains the existing CourtVision interface. Run it with:

```bash
npm install
npm run dev
```

Vercel continues to build the website with `npm run build` and serve the `dist` directory. The Python pipeline below is a separate local tool and does not change the website's deployment or runtime.

## Python reconstruction pipeline

This optional offline pipeline uses Ultralytics YOLOv8 for person/ball detections, Supervision ByteTrack for tracking, OpenCV for interactive court calibration and homography projection, and k-means clustering for approximate jersey-color grouping.

### Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\\Scripts\\activate     # Windows
python -m pip install --upgrade pip
pip install -r python_pipeline/requirements.txt
```

### Run

From the repository root:

```bash
python python_pipeline/process_video.py path/to/your_clip.mp4
```

On the first frame, click the four OUTER court corners in this order: near-left, near-right, far-right, far-left. Press Enter to accept, or `r` to reset. These points map to the 94 × 50 ft court template. For a stable homography, use a clip with a fixed camera and all four selected points visible.

Optional arguments:

```bash
python python_pipeline/process_video.py clip.mp4 --model yolov8n.pt --conf 0.25 --device cpu --output outputs
```

The first run downloads the YOLOv8 weights. Output files are written to `outputs/`:
- `*_courtvision.mp4`: original footage beside the 2D court minimap.
- `*_tracks.csv`: frame-by-frame player/ball coordinates in court-template pixels.

### Important limitations

- ByteTrack IDs are tracking IDs, not guaranteed player identities. Occlusion, camera cuts, and crossings can cause ID switches.
- The two jersey clusters are unsupervised visual groups, not confirmed teams. Lighting, white jerseys, and court/background colors can affect clustering.
- The calibration maps the selected four points to a rectangular court template. The court surface is planar, but a broadcast camera can pan, zoom, or cut; recalibration or camera-motion compensation may be needed for those clips.
- The current pipeline processes every decoded frame. Long/high-resolution videos can take time and use substantial memory.
- It may detect fewer than ten players or miss the ball. YOLOv8n is a lightweight starting point; larger weights may improve detections at the cost of speed.

## Existing browser prototype

The website continues to use its existing browser-based MediaPipe detector and replay. The new Python pipeline is deliberately separate so it can be tested without changing the Vercel website.
