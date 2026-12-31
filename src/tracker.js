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
    const matchedTracks = new Set();
    const matchedDetections = new Set();

    for (const candidate of candidates) {
      if (matchedTracks.has(candidate.i) || matchedDetections.has(candidate.j)) continue;
      const track = this.tracks[candidate.i];
      const detection = detections[candidate.j];
      track.x = detection.x;
      track.y = detection.y;
      track.score = detection.score;
      track.missed = 0;
      matchedTracks.add(candidate.i);
      matchedDetections.add(candidate.j);
    }

    for (let j = 0; j < detections.length; j += 1) {
      if (matchedDetections.has(j)) continue;
      const detection = detections[j];
      const newIndex = this.tracks.length;
      this.tracks.push({
        id: this.nextId++,
        kind: detection.kind,
        x: detection.x,
        y: detection.y,
        score: detection.score,
        missed: 0
      });
      matchedTracks.add(newIndex);
    }

    for (let i = 0; i < this.tracks.length; i += 1) {
      if (!matchedTracks.has(i)) this.tracks[i].missed += 1;
    }

    this.tracks = this.tracks.filter((track) => track.missed <= MAX_MISSED);
    return this.tracks.filter((track) => track.missed === 0).map((track) => ({ ...track }));
  }
}
