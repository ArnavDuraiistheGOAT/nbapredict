/* HoopForecast: browser-side ridge regression for next-game NBA points. */
const $ = id => document.getElementById(id);
const state = { rows: [], samples: [], model: null, evaluation: null, demo: false, players: [] };
const REQUIRED = ["player", "game_date", "points"];
const OPTIONAL = ["minutes", "rebounds", "assists", "opponent_def_rating", "is_home"];
function setStatus(message, type = "") {
  const el = $("dataStatus");
  el.className = "status-box" + (type ? " " + type : "");
  el.innerHTML = '<span class="status-icon">' + (type === "success" ? "✓" : type === "error" ? "!" : "i") + '</span><span></span>';
  el.querySelector("span:last-child").textContent = message;
}
function parseCSV(text) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter(line => line.trim());
  if (lines.length < 3) throw new Error("The CSV needs a header and at least two game rows.");
  const parseLine = line => {
    const out = []; let value = "", quoted = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"' && line[i + 1] === '"' && quoted) { value += '"'; i++; }
      else if (ch === '"') quoted = !quoted;
      else if (ch === "," && !quoted) { out.push(value.trim()); value = ""; }
      else value += ch;
    }
    out.push(value.trim()); return out;
  };
  const headers = parseLine(lines[0]).map(h => h.toLowerCase().trim());
  const missing = REQUIRED.filter(h => !headers.includes(h));
  if (missing.length) throw new Error("Missing required columns: " + missing.join(", "));
  const rows = [];
  for (const line of lines.slice(1)) {
    const cells = parseLine(line), obj = {};
    headers.forEach((h, i) => obj[h] = cells[i] ?? "");
    const points = Number(obj.points), date = new Date(obj.game_date);
    if (!obj.player || !obj.game_date || !Number.isFinite(points) || Number.isNaN(date.getTime())) continue;
    const row = { player: obj.player.trim(), date, points };
    for (const key of OPTIONAL) {
      const n = Number(obj[key]);
      row[key] = obj[key] === "" || obj[key] == null || !Number.isFinite(n) ? null : n;
    }
    row.is_home = row.is_home == null ? 0.5 : (row.is_home ? 1 : 0);
    rows.push(row);
  }
  if (rows.length < 20) throw new Error("Only " + rows.length + " valid rows found. Add at least 20 game rows; more data is better.");
  return rows.sort((a, b) => a.date - b.date);
}
function average(values, fallback = 0) {
  const valid = values.filter(Number.isFinite);
  return valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : fallback;
}
function makeSamples(rows) {
  const byPlayer = new Map();
  rows.forEach(r => { if (!byPlayer.has(r.player)) byPlayer.set(r.player, []); byPlayer.get(r.player).push(r); });
  const samples = [];
  for (const [player, games] of byPlayer) {
    games.sort((a, b) => a.date - b.date);
    for (let i = 5; i < games.length; i++) {
      const prior = games.slice(0, i), last5 = prior.slice(-5), last10 = prior.slice(-10);
      const current = games[i], previousDate = prior[prior.length - 1].date;
      const restDays = Math.max(0, Math.round((current.date - previousDate) / 86400000) - 1);
      const features = [
        average(last5.map(g => g.points)), average(last10.map(g => g.points)),
        average(last5.map(g => g.minutes), 0), average(last5.map(g => g.rebounds), 0),
        average(last5.map(g => g.assists), 0), average(prior.map(g => g.points)),
        current.opponent_def_rating ?? 115, current.is_home ?? 0.5, restDays
      ];
      samples.push({ player, date: current.date, x: features, y: current.points, baseline: features[0] });
    }
  }
  return samples.sort((a, b) => a.date - b.date);
}
const FEATURE_NAMES = ["last5_points", "last10_points", "last5_minutes", "last5_rebounds", "last5_assists", "season_points", "opponent_def_rating", "is_home", "rest_days"];
function fitRidge(samples, lambda = 2) {
  const p = FEATURE_NAMES.length, means = Array(p).fill(0), scales = Array(p).fill(1);
  for (let j = 0; j < p; j++) means[j] = average(samples.map(s => s.x[j]));
  for (let j = 0; j < p; j++) scales[j] = Math.sqrt(average(samples.map(s => (s.x[j] - means[j]) ** 2))) || 1;
  const X = samples.map(s => [1, ...s.x.map((v, j) => (v - means[j]) / scales[j])]);
  const yMean = average(samples.map(s => s.y)), y = samples.map(s => s.y - yMean);
  const m = p + 1, A = Array.from({ length: m }, () => Array(m).fill(0)), b = Array(m).fill(0);
  for (let r = 0; r < samples.length; r++) for (let j = 0; j < m; j++) {
    b[j] += X[r][j] * y[r];
    for (let k = 0; k < m; k++) A[j][k] += X[r][j] * X[r][k];
  }
  for (let j = 1; j < m; j++) A[j][j] += lambda;
  for (let i = 0; i < m; i++) {
    let pivot = i;
    for (let r = i + 1; r < m; r++) if (Math.abs(A[r][i]) > Math.abs(A[pivot][i])) pivot = r;
    [A[i], A[pivot]] = [A[pivot], A[i]]; [b[i], b[pivot]] = [b[pivot], b[i]];
    const divisor = A[i][i] || 1e-10;
    for (let j = i; j < m; j++) A[i][j] /= divisor;
    b[i] /= divisor;
    for (let r = 0; r < m; r++) if (r !== i) {
      const factor = A[r][i];
      for (let j = i; j < m; j++) A[r][j] -= factor * A[i][j];
      b[r] -= factor * b[i];
    }
  }
  return { weights: b, means, scales, yMean };
}
function predict(model, features) {
  let value = model.weights[0] + model.yMean;
  for (let j = 0; j < features.length; j++) value += model.weights[j + 1] * ((features[j] - model.means[j]) / model.scales[j]);
  return Math.max(0, value);
}
function train() {
  if (state.samples.length < 30) throw new Error("Not enough training examples. Add more player game history.");
  const split = Math.floor(state.samples.length * 0.8);
  const training = state.samples.slice(0, split), testing = state.samples.slice(split);
  if (training.length < 20 || testing.length < 5) throw new Error("Need more historical games to create a reliable chronological test set.");
  const model = fitRidge(training);
  const errors = testing.map(s => ({ model: Math.abs(predict(model, s.x) - s.y), baseline: Math.abs(s.baseline - s.y) }));
  const mae = average(errors.map(e => e.model)), baselineMae = average(errors.map(e => e.baseline));
  const rmse = Math.sqrt(average(testing.map(s => (predict(model, s.x) - s.y) ** 2)));
  const actualMean = average(testing.map(s => s.y));
  const ssTot = testing.reduce((sum, s) => sum + (s.y - actualMean) ** 2, 0);
  const ssRes = testing.reduce((sum, s) => sum + (s.y - predict(model, s.x)) ** 2, 0);
  state.model = model;
  state.evaluation = { mae, baselineMae, rmse, r2: ssTot ? 1 - ssRes / ssTot : 0, count: testing.length, splitDate: testing[0].date };
  renderEvaluation(); populatePlayers();
}
function renderEvaluation() {
  const e = state.evaluation;
  $("mae").textContent = e.mae.toFixed(1) + " pts";
  $("baselineMae").textContent = e.baselineMae.toFixed(1) + " pts";
  $("testCount").textContent = e.count.toLocaleString();
  const improved = e.mae < e.baselineMae, note = $("evaluationNote");
  note.className = "evaluation-note " + (improved ? "good" : "bad");
  note.textContent = (improved ? "The model beat the last-five-games baseline by " + (e.baselineMae - e.mae).toFixed(1) + " points MAE." : "The model did not beat the simple baseline on this test set. More features or better data may be needed.") + " Test period begins " + e.splitDate.toLocaleDateString() + ". RMSE: " + e.rmse.toFixed(1) + " · R²: " + e.r2.toFixed(2) + ".";
}
function escapeHtml(value) { return String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }
function populatePlayers() {
  state.players = [...new Set(state.rows.map(r => r.player))].sort();
  $("playerSelect").innerHTML = '<option value="">Choose a player</option>' + state.players.map(p => '<option value="' + escapeHtml(p) + '">' + escapeHtml(p) + '</option>').join("");
  $("playerSelect").disabled = false; $("predictButton").disabled = false;
}
function predictPlayer() {
  const player = $("playerSelect").value;
  if (!player || !state.model) return;
  const games = state.rows.filter(r => r.player === player).sort((a, b) => a.date - b.date);
  if (games.length < 5) return;
  const last5 = games.slice(-5), last10 = games.slice(-10), rest = Math.max(0, Number($("restDays").value) || 0);
  const features = [
    average(last5.map(g => g.points)), average(last10.map(g => g.points)),
    average(last5.map(g => g.minutes), 0), average(last5.map(g => g.rebounds), 0),
    average(last5.map(g => g.assists), 0), average(games.map(g => g.points)),
    Number($("defRating").value) || 115, Number($("venue").value), rest
  ];
  const estimate = predict(state.model, features), output = $("predictionOutput");
  output.className = "prediction-output result";
  output.innerHTML = '<div class="prediction-number">' + estimate.toFixed(1) + '</div><div><strong>' + escapeHtml(player) + ' · projected points</strong><p class="prediction-detail">Last 5 games: ' + features[0].toFixed(1) + ' PPG · Last 10: ' + features[1].toFixed(1) + ' PPG · Ridge regression<br>Opponent defensive rating: ' + features[6].toFixed(1) + ' · ' + (features[7] ? "Home" : "Away") + ' · ' + rest + ' rest days</p></div>';
}
function loadRows(rows, isDemo = false) {
  state.rows = rows; state.samples = makeSamples(rows); state.model = null; state.evaluation = null; state.demo = isDemo;
  $("trainButton").disabled = false; $("playerSelect").disabled = true; $("predictButton").disabled = true;
  $("trainStatus").textContent = state.samples.length + " pre-game examples created from " + rows.length + " game rows. Click train.";
  setStatus(rows.length.toLocaleString() + " game rows loaded for " + new Set(rows.map(r => r.player)).size + " players." + (isDemo ? " DEMO DATA IS SYNTHETIC — do not treat results as real NBA performance." : ""), "success");
  $("mae").textContent = "—"; $("baselineMae").textContent = "—"; $("testCount").textContent = "—";
  $("evaluationNote").className = "evaluation-note"; $("evaluationNote").textContent = "Train the model to see its performance on later, unseen games.";
  $("predictionOutput").className = "prediction-output empty-output";
  $("predictionOutput").innerHTML = '<div class="empty-symbol">◎</div><div><strong>Your projection will appear here.</strong><p>Train the model, select a player, and enter the upcoming game context.</p></div>';
}
function downloadTemplate() {
  const csv = "player,game_date,points,minutes,rebounds,assists,opponent_def_rating,is_home\nExample Player,2025-01-01,24,34,7,5,113,1\nExample Player,2025-01-03,19,31,6,4,117,0\n";
  const blob = new Blob([csv], { type: "text/csv" }), url = URL.createObjectURL(blob), a = document.createElement("a");
  a.href = url; a.download = "hoopforecast-template.csv"; a.click(); URL.revokeObjectURL(url);
}
function makeDemoData() {
  const rows = [], players = ["Demo Player A", "Demo Player B", "Demo Player C", "Demo Player D", "Demo Player E"];
  const start = new Date("2024-10-01T12:00:00Z");
  players.forEach((player, pi) => {
    let seed = 42 + pi * 91; const random = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
    let date = new Date(start), base = 16 + pi * 2.2;
    for (let i = 0; i < 95; i++) {
      date = new Date(date.getTime() + (2 + Math.floor(random() * 3)) * 86400000);
      const minutes = 23 + random() * 14, rebounds = 3 + random() * 7, assists = 2 + random() * 6;
      const opponent = 109 + random() * 13, home = random() > .5 ? 1 : 0;
      const points = Math.max(2, Math.round(base + (minutes - 30) * .45 + (opponent - 115) * .12 + (home ? .8 : 0) + (random() - .5) * 13));
      rows.push({ player, date: new Date(date), points, minutes, rebounds, assists, opponent_def_rating: opponent, is_home: home });
    }
  });
  return rows.sort((a, b) => a.date - b.date);
}
$("csvFile").addEventListener("change", async e => {
  const file = e.target.files[0]; if (!file) return;
  try { loadRows(parseCSV(await file.text())); } catch (err) { setStatus(err.message, "error"); }
  e.target.value = "";
});
$("dropzone").addEventListener("dragover", e => { e.preventDefault(); $("dropzone").classList.add("dragover"); });
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragover"));
$("dropzone").addEventListener("drop", async e => {
  e.preventDefault(); $("dropzone").classList.remove("dragover");
  const file = e.dataTransfer.files[0]; if (!file) return;
  try { loadRows(parseCSV(await file.text())); } catch (err) { setStatus(err.message, "error"); }
});
$("downloadTemplate").addEventListener("click", downloadTemplate);
$("loadDemo").addEventListener("click", () => loadRows(makeDemoData(), true));
$("trainButton").addEventListener("click", () => {
  $("trainStatus").textContent = "Training and evaluating…";
  try { train(); $("trainStatus").textContent = "Model trained. " + (state.demo ? "Remember: this dataset is synthetic." : "Evaluation uses later games held out from training."); }
  catch (err) { $("trainStatus").textContent = err.message; }
});
$("predictButton").addEventListener("click", predictPlayer);
