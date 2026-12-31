const PALETTE = ["#63c8ff", "#f4b45f", "#b69cff", "#7de0b0", "#ff8f9a", "#e6d66d", "#72a6ff", "#f0a1df", "#a7d77a", "#ffad70", "#8bd5d2"];

function colorFor(id) {
  return PALETTE[(id - 1) % PALETTE.length];
}

export function renderCourt(svg, frames, frameIndex, homography, projectPoint) {
  const current = frames[frameIndex];
  if (!current) return;
  const pieces = [];
  for (const track of current.tracks) {
    const history = [];
    for (let i = Math.max(0, frameIndex - 28); i <= frameIndex; i += 1) {
      const found = frames[i].tracks.find((item) => item.id === track.id);
      if (found) {
        const point = homography ? projectPoint(homography, found.x, found.y) : { x: found.x, y: found.y };
        history.push([28 + point.x * 884, 28 + point.y * 444]);
      }
    }
    const color = track.kind === "ball" ? "#f4a34d" : colorFor(track.id);
    if (history.length > 1) {
      pieces.push(`<polyline points="${history.map((point) => point.join(",")).join(" ")}" fill="none" stroke="${color}" stroke-width="${track.kind === "ball" ? 2.5 : 3}" stroke-linecap="round" stroke-linejoin="round" opacity=".45" stroke-dasharray="${track.kind === "ball" ? "5 5" : "none"}"/>`);
    }
    const point = history[history.length - 1] || [470, 250];
    const [x, y] = point;
    if (track.kind === "ball") {
      pieces.push(`<circle cx="${x}" cy="${y}" r="8" fill="#f4a34d" stroke="#fff1d8" stroke-width="2"/><path d="M ${x - 6} ${y} Q ${x} ${y - 7} ${x + 6} ${y} M ${x} ${y - 7} Q ${x - 4} ${y} ${x} ${y + 7}" fill="none" stroke="#75431c" stroke-width="1"/>`);
    } else {
      pieces.push(`<circle cx="${x}" cy="${y}" r="13" fill="${color}" stroke="#eaf7ff" stroke-width="2"/><text x="${x}" y="${y + 4}" text-anchor="middle" font-size="10" font-weight="800" fill="#10202a">${track.id}</text>`);
    }
  }
  const oldDynamic = svg.querySelector("#dynamicTracks");
  if (oldDynamic) oldDynamic.remove();
  const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
  group.setAttribute("id", "dynamicTracks");
  group.innerHTML = pieces.join("");
  svg.appendChild(group);
}

export function toCourtPoint(track, homography, projectPoint) {
  return homography ? projectPoint(homography, track.x, track.y) : { x: track.x, y: track.y };
}
