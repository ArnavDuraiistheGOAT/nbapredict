const PLAYER_LIMIT = 10;
const PLAYER_DISTANCE_LIMIT = 0.19;
const BALL_DISTANCE_LIMIT = 0.22;
const MAX_MISSED = 18;

function colorDistance(a, b) {
  if (!a || !b) return 0;
  return Math.sqrt(
    ((a[0] - b[0]) / 255) ** 2 +
    ((a[1] - b[1]) / 255) ** 2 +
    ((a[2] - b[2]) / 255) ** 2
  );
}

export class CentroidTracker {
  constructor() {
    this.nextId = 1;
    this.tracks = [];
  }

  update(detections) {
    const players = detections.filter((item) => item.kind === "player")
      .sort((a, b) => b.score - a.score).slice(0, PLAYER_LIMIT);
    const balls = detections.filter((item) => item.kind === "ball")
      .sort((a, b) => b.score - a.score).slice(0, 1);
    const selected = [...players, ...balls];
    const candidates = [];

    for (let i = 0; i < this.tracks.length; i += 1) {
      const track = this.tracks[i];
      const predictedX = track.x + track.vx;
      const predictedY = track.y + track.vy;
      for (let j = 0; j < selected.length; j += 1) {
        const detection = selected[j];
        if (track.kind !== detection.kind) continue;
        const distance = Math.hypot(predictedX - detection.x, predictedY - detection.y);
        const limit = track.kind === "ball" ? BALL_DISTANCE_LIMIT : PLAYER_DISTANCE_LIMIT;
        if (distance > limit) continue;
        const appearancePenalty = track.kind === "player"
          ? colorDistance(track.jerseyColor, detection.jerseyColor) * 0.055
          : 0;
        candidates.push({ i, j, cost: distance + appearancePenalty });
      }
    }

    candidates.sort((a, b) => a.cost - b.cost);
    const matchedTracks = new Set();
    const matchedDetections = new Set();

    for (const candidate of candidates) {
      if (matchedTracks.has(candidate.i) || matchedDetections.has(candidate.j)) continue;
      const track = this.tracks[candidate.i];
      const detection = selected[candidate.j];
      const oldX = track.x, oldY = track.y;
      track.x = detection.x;
      track.y = detection.y;
      track.vx = track.vx * 0.35 + (detection.x - oldX) * 0.65;
      track.vy = track.vy * 0.35 + (detection.y - oldY) * 0.65;
      track.score = detection.score;
      track.missed = 0;
      if (detection.jerseyColor) {
        track.jerseyColor = track.jerseyColor
          ? track.jerseyColor.map((v, k) => Math.round(v * 0.7 + detection.jerseyColor[k] * 0.3))
          : detection.jerseyColor;
      }
      matchedTracks.add(candidate.i);
      matchedDetections.add(candidate.j);
    }

    for (let j = 0; j < selected.length; j += 1) {
      if (matchedDetections.has(j)) continue;
      const detection = selected[j];
      let reusable = -1;
      if (detection.kind === "player") {
        const playerTracks = this.tracks.map((track, index) => ({ track, index }))
          .filter(({ track }) => track.kind === "player");
        if (playerTracks.length >= PLAYER_LIMIT) {
          const stale = playerTracks.filter(({ track }) => track.missed > 5)
            .sort((a, b) => b.track.missed - a.track.missed)[0];
          if (stale) reusable = stale.index;
          else continue;
        }
      } else {
        const existingBall = this.tracks.findIndex((track) => track.kind === "ball");
        if (existingBall >= 0) reusable = existingBall;
      }
      const fresh = {
        id: reusable >= 0 ? this.tracks[reusable].id : this.nextId++,
        kind: detection.kind,
        x: detection.x, y: detection.y,
        vx: 0, vy: 0,
        score: detection.score,
        jerseyColor: detection.jerseyColor || null,
        missed: 0
      };
      if (reusable >= 0) this.tracks[reusable] = fresh;
      else this.tracks.push(fresh);
      const index = reusable >= 0 ? reusable : this.tracks.length - 1;
      matchedTracks.add(index);
    }

    for (let i = 0; i < this.tracks.length; i += 1) {
      if (!matchedTracks.has(i)) this.tracks[i].missed += 1;
    }
    this.tracks = this.tracks.filter((track) => track.missed <= MAX_MISSED);
    return this.tracks.filter((track) => track.missed === 0).map((track) => ({ ...track }));
  }
}

// Cluster player jersey samples into two visual teams, then store stable team colors.
export function assignTeamColors(frames) {
  const byId = new Map();
  for (const frame of frames) {
    for (const track of frame.tracks) {
      if (track.kind !== "player" || !track.jerseyColor) continue;
      const current = byId.get(track.id) || { sums: [0, 0, 0], count: 0 };
      for (let k = 0; k < 3; k += 1) current.sums[k] += track.jerseyColor[k];
      current.count += 1;
      byId.set(track.id, current);
    }
  }
  const samples = [...byId.entries()].map(([id, item]) => ({
    id, color: item.sums.map((sum) => Math.round(sum / item.count))
  }));
  if (!samples.length) return ["#63c8ff", "#f4b45f"];

  const firstCenter = samples[0].color;
  const secondSample = samples.reduce((best, item) =>
    colorDistance(item.color, firstCenter) > colorDistance(best.color, firstCenter) ? item : best
  , samples[0]);
  let centers = [firstCenter, secondSample.color];
  if (samples.length === 1) centers = [samples[0].color, samples[0].color];

  for (let iteration = 0; iteration < 8; iteration += 1) {
    const groups = [[], []];
    for (const sample of samples) {
      const team = colorDistance(sample.color, centers[0]) <= colorDistance(sample.color, centers[1]) ? 0 : 1;
      groups[team].push(sample.color);
    }
    centers = centers.map((center, team) => {
      if (!groups[team].length) return center;
      return [0, 1, 2].map((k) => Math.round(groups[team].reduce((sum, color) => sum + color[k], 0) / groups[team].length));
    });
  }

  const teamById = new Map(samples.map((sample) => ({
    id: sample.id,
    team: colorDistance(sample.color, centers[0]) <= colorDistance(sample.color, centers[1]) ? 0 : 1
  })).map((item) => [item.id, item.team]));

  const toHex = (rgb) => "#" + rgb.map((v) => v.toString(16).padStart(2, "0")).join("");
  const teamColors = centers.map(toHex);
  for (const frame of frames) {
    for (const track of frame.tracks) {
      if (track.kind === "player") {
        track.team = teamById.get(track.id) ?? 0;
        track.teamColor = teamColors[track.team];
      }
    }
  }
  return teamColors;
}
