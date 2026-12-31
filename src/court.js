function project(track, homography, projectPoint) {
  return homography ? projectPoint(homography, track.x, track.y) : { x: track.x, y: track.y };
}

export function detectActiveHalf(frames, homography, projectPoint) {
  const xs = [];
  for (const frame of frames.slice(0, Math.min(18, frames.length))) {
    for (const track of frame.tracks) {
      if (track.kind !== "player") continue;
      const point = project(track, homography, projectPoint);
      if (Number.isFinite(point.x)) xs.push(point.x);
    }
  }
  if (!xs.length) return "left";
  xs.sort((a, b) => a - b);
  return xs[Math.floor(xs.length / 2)] <= 0.5 ? "left" : "right";
}

export function toCourtPoint(track, homography, projectPoint, activeHalf = "left") {
  const point = project(track, homography, projectPoint);
  const x = activeHalf === "left" ? point.x * 2 : (1 - point.x) * 2;
  return { x: Math.max(0, Math.min(1, x)), y: Math.max(0, Math.min(1, point.y)) };
}

function interpolateTrack(frames, id, time) {
  let before = null;
  let after = null;
  for (const frame of frames) {
    const track = frame.tracks.find((item) => item.id === id);
    if (!track) continue;
    if (frame.time <= time) before = { frame, track };
    if (frame.time >= time) {
      after = { frame, track };
      break;
    }
  }
  if (!before) return after?.track || null;
  if (!after) return before.track;
  if (before.frame === after.frame) return before.track;
  const span = Math.max(0.0001, after.frame.time - before.frame.time);
  const raw = Math.max(0, Math.min(1, (time - before.frame.time) / span));
  // Smoothstep removes the visible stop-start feeling between detector samples.
  const t = raw * raw * (3 - 2 * raw);
  return {
    ...before.track,
    x: before.track.x + (after.track.x - before.track.x) * t,
    y: before.track.y + (after.track.y - before.track.y) * t,
    score: Math.min(before.track.score || 0, after.track.score || 0)
  };
}

export function renderCourt(svg, frames, time, homography, projectPoint, activeHalf = "left") {
  if (!frames.length) return;
  const nearestIndex = frames.findIndex((frame) => frame.time >= time);
  const start = Math.max(0, (nearestIndex < 0 ? frames.length - 1 : nearestIndex) - 24);
  const ids = new Set();
  for (const frame of frames) {
    if (frame.time < time - 3 || frame.time > time + 0.001) continue;
    for (const track of frame.tracks) ids.add(track.id);
  }
  const currentFrame = frames[Math.max(0, nearestIndex < 0 ? frames.length - 1 : nearestIndex)];
  for (const track of currentFrame.tracks) ids.add(track.id);

  const pieces = [];
  for (const id of ids) {
    const track = interpolateTrack(frames, id, time);
    if (!track) continue;
    const history = [];
    for (let i = start; i < frames.length && frames[i].time <= time; i += 1) {
      const found = frames[i].tracks.find((item) => item.id === id);
      if (!found) continue;
      const point = toCourtPoint(found, homography, projectPoint, activeHalf);
      history.push([28 + point.x * 884, 28 + point.y * 444]);
    }
    const point = toCourtPoint(track, homography, projectPoint, activeHalf);
    const x = 28 + point.x * 884;
    const y = 28 + point.y * 444;
    const color = track.kind === "ball" ? "#f4a34d" : (track.teamColor || "#63c8ff");
    if (history.length > 1) {
      pieces.push(`<polyline points="${history.map((p) => p.join(",")).join(" ")} ${x},${y}" fill="none" stroke="${color}" stroke-width="${track.kind === "ball" ? 3 : 3.5}" stroke-linecap="round" stroke-linejoin="round" opacity=".28"/>`);
    }
    if (track.kind === "ball") {
      pieces.push(`<circle cx="${x}" cy="${y}" r="7" fill="#f4a34d" stroke="#fff1d8" stroke-width="2"/><path d="M ${x - 5} ${y} Q ${x} ${y - 6} ${x + 5} ${y} M ${x} ${y - 6} Q ${x - 3} ${y} ${x} ${y + 6}" fill="none" stroke="#75431c" stroke-width="1"/>`);
    } else {
      pieces.push(`<circle cx="${x}" cy="${y}" r="14" fill="${color}" stroke="#f4f7fb" stroke-width="2.2"/><text x="${x}" y="${y + 4}" text-anchor="middle" font-size="10" font-weight="800" fill="#101820">${track.id}</text>`);
    }
  }
  svg.querySelector("#dynamicTracks")?.remove();
  const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
  group.setAttribute("id", "dynamicTracks");
  group.innerHTML = pieces.join("");
  svg.appendChild(group);
}
