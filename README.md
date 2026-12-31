# CourtVision — Play Reconstruction Lab

A browser-based basketball video reconstruction prototype. Upload a clip, optionally calibrate the visible court, detect people and the ball, track detections between sampled frames, and inspect a top-down 2D replay.

## Run locally

Requirements: Node.js 20 or newer.

```bash
npm install
npm run dev
```

Open the local URL printed by Vite. To create a production build:

```bash
npm run build
npm run preview
```

## Deploy to Vercel

This repository is configured for Vercel's Vite preset:

- Framework: Vite
- Build command: `npm run build`
- Output directory: `dist`
- Install command: `npm install`

Import the GitHub repository into Vercel and deploy. No environment variables are required.

## How the prototype works

1. The uploaded video is loaded locally with the browser's media APIs.
2. MediaPipe Tasks Vision loads an EfficientDet Lite2 object-detection model.
3. The app samples up to 360 frames (up to 8 FPS) and detects the COCO classes `person` and `sports ball`.
4. A motion-prediction tracker associates player and ball detections. It caps player tracks at ten and uses sampled upper-body color to help preserve identity.
5. Four user-selected court corners define a planar projective transform (homography).
6. Tracked foot-point estimates are projected to a normalized full court, the more active half is selected, and that half is mirrored into a consistent half-court replay. Upper-body color estimates are clustered into two jersey-color groups.
7. Reconstructed coordinates can be exported as CSV.

## Current limitations

This is an initial baseline, not a professional-grade player-tracking system. It does not yet identify real player names or teams, understand basketball actions, estimate 3D positions, or robustly handle camera cuts and long occlusions. The motion-aware tracker can still switch identities when players cross or overlap. Jersey colors are rough pixel estimates, not reliable jersey segmentation, and ball detections may be intermittent. The detector's ball recall can be low because the ball is small and often blurred. The court calibration assumes the selected points lie on one planar court surface and that the camera view is sufficiently consistent across the clip.

For best initial results, use a short clip with a mostly stable camera and a clear view of the court. Processing speed depends on the device and browser GPU support.

## Privacy

Video frames are processed in the browser. The app does not upload the selected video to an application server. The MediaPipe runtime and model are downloaded from their public CDN/model hosting URLs when needed.
