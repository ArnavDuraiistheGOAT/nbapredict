const DISTANCE_LIMIT = 0.16;
const MAX_MISSED = 4;

export class CentroidTracker {
  constructor() {
    this.nextId = 1;
    this.tracks = [];
  }

  update(detections) {
    const candidates = [];
    for (let i = 0; i < this.tracks.length; i += 1) {
      for (let j = 0; j < detections.length; j += 1) {
        const track = this.tracks[i];
        const detection = detections[j];
        if (track.kind !== detection.kind) continue;
        const distance = Math.hypot(track.x - detection.x, track.y - detection.y);
        if (distance <= DISTANCE_LIMIT) candidates.push({ i, j, distance });
      }
    }
    candidates.sort((a, b) => a.distance - b.distance);
    const usedTracks = new Set();
    const usedDetections = new Set();

    for (const candidate of candidates) {
      if (usedTracks.has(candidate.i) || usedDetections.has(candidate.j)) continue;
      const track = this.tracks[candidate.i];
      const detection = detections[candidate.j];
      track.x = detection.x;
      track.y = detection.y;
      track.score = detection.score;
      track.missed = 0;
      track.seen = true;
      usedTracks.add(candidate.i);
      usedDetections.add(candidate.j);
    }

    for (let j = 0; j < detections.length; j += 1) {
      if (usedDetections.has(j)) continue;
      const detection = detections[j];
      this.tracks.push({
        id: this.nextId++,
        kind: detection.kind,
        x: detection.x,
        y: detection.y,
        score: detection.score,
        missed: 0,
        seen: true
      });
    }

    for (let i = 0; i < this.tracks.length; i += 1) {
      if (!usedTracks.has(i) && this.tracks[i].seen) {
        this.tracks[i].missed += 1;
        this.tracks[i].seen = false;
      }
    }

    this.tracks = this.tracks.filter((track) => track.missed <= MAX_MISSED);
    return this.tracks.filter((track) => track.missed === 0).map((track) => ({ ...track }));
  }
}
