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
  const median = xs[Math.floor(xs.length / 2)];
  return median <= 0.5 ? "left" : "right";
}

export function toCourtPoint(track, homography, projectPoint, activeHalf = "left") {
  const point = project(track, homography, projectPoint);
  const x = activeHalf === "left" ? point.x * 2 : (1 - point.x) * 2;
  return { x: Math.max(0, Math.min(1, x)), y: Math.max(0, Math.min(1, point.y)) };
}

export function renderCourt(svg, frames, frameIndex, homography, projectPoint, activeHalf = "left") {
  const current = frames[frameIndex];
  if (!current) return;
  const pieces = [];
  for (const track of current.tracks) {
    const history = [];
    for (let i = Math.max(0, frameIndex - 36); i <= frameIndex; i += 1) {
      const found = frames[i].tracks.find((item) => item.id === track.id);
      if (found) {
        const point = toCourtPoint(found, homography, projectPoint, activeHalf);
        history.push([28 + point.x * 884, 28 + point.y * 444]);
      }
    }
    const color = track.kind === "ball" ? "#f4a34d" : (track.teamColor || "#63c8ff");
    if (history.length > 1) {
      pieces.push(`<polyline points="${history.map((point) => point.join(",")).join(" ")}" fill="none" stroke="${color}" stroke-width="${track.kind === "ball" ? 3 : 3.5}" stroke-linecap="round" stroke-linejoin="round" opacity=".48"/>`);
    }
    const [x, y] = history[history.length - 1] || [470, 250];
    if (track.kind === "ball") {
      pieces.push(`<circle cx="${x}" cy="${y}" r="8" fill="#f4a34d" stroke="#fff1d8" stroke-width="2"/><path d="M ${x - 6} ${y} Q ${x} ${y - 7} ${x + 6} ${y} M ${x} ${y - 7} Q ${x - 4} ${y} ${x} ${y + 7}" fill="none" stroke="#75431c" stroke-width="1"/>`);
    } else {
      pieces.push(`<circle cx="${x}" cy="${y}" r="15" fill="${color}" stroke="#f4f7fb" stroke-width="2.5"/><text x="${x}" y="${y + 4}" text-anchor="middle" font-size="10" font-weight="800" fill="#101820">${track.id}</text>`);
    }
  }
  svg.querySelector("#dynamicTracks")?.remove();
  const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
  group.setAttribute("id", "dynamicTracks");
  group.innerHTML = pieces.join("");
  svg.appendChild(group);
}
