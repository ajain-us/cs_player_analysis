const els = {
  playerSelect: document.getElementById("playerSelect"),
  mapFilterSelect: document.getElementById("mapFilterSelect"),
  matchSelect: document.getElementById("matchSelect"),
  heatmapSelect: document.getElementById("heatmapSelect"),
  roundCurveSelect: document.getElementById("roundCurveSelect"),
  nnBadge: document.getElementById("nnBadge"),
  rating100: document.getElementById("rating100"),
  hltvRating: document.getElementById("hltvRating"),
  wpaDelta: document.getElementById("wpaDelta"),
  playerMeta: document.getElementById("playerMeta"),
  ctRole: document.getElementById("ctRole"),
  ctZone: document.getElementById("ctZone"),
  tRole: document.getElementById("tRole"),
  tZone: document.getElementById("tZone"),
  roleBreakdown: document.getElementById("roleBreakdown"),
  radarSvg: document.getElementById("radarSvg"),
  pillarList: document.getElementById("pillarList"),
  strengthsList: document.getElementById("strengthsList"),
  leaksList: document.getElementById("leaksList"),
  drillsList: document.getElementById("drillsList"),
  mistakesList: document.getElementById("mistakesList"),
  heatmapCanvas: document.getElementById("heatmapCanvas"),
  wpaCanvas: document.getElementById("wpaCanvas"),
  econKpis: document.getElementById("econKpis"),
  buyTierBody: document.getElementById("buyTierBody"),
  perMapBody: document.getElementById("perMapBody"),
  matchHistoryBody: document.getElementById("matchHistoryBody"),
  faceitSeasonSection: document.getElementById("faceitSeasonSection"),
  seasonTitle: document.getElementById("seasonTitle"),
  seasonEloBadge: document.getElementById("seasonEloBadge"),
  seasonKpis: document.getElementById("seasonKpis"),
  seasonMapBody: document.getElementById("seasonMapBody"),
  seasonMatchesBody: document.getElementById("seasonMatchesBody"),
  swingKpis: document.getElementById("swingKpis"),
  posDuelsList: document.getElementById("posDuelsList"),
  negDuelsList: document.getElementById("negDuelsList"),
  sideSplitsBody: document.getElementById("sideSplitsBody"),
  clutchMultiStrip: document.getElementById("clutchMultiStrip"),
  weaponsBody: document.getElementById("weaponsBody"),
  telemetryGrid: document.getElementById("telemetryGrid"),
  roundsBody: document.getElementById("roundsBody"),
  loadDemosToggleBtn: document.getElementById("loadDemosToggleBtn"),
  exportHtmlBtn: document.getElementById("exportHtmlBtn"),
  loadDemosDrawer: document.getElementById("loadDemosDrawer"),
  demoDropZone: document.getElementById("demoDropZone"),
  demoFileInput: document.getElementById("demoFileInput"),
  demoBrowseBtn: document.getElementById("demoBrowseBtn"),
  ingestPathInput: document.getElementById("ingestPathInput"),
  ingestPathBtn: document.getElementById("ingestPathBtn"),
  useRawDirBtn: document.getElementById("useRawDirBtn"),
  retrainNnBtn: document.getElementById("retrainNnBtn"),
  demoActionStatus: document.getElementById("demoActionStatus"),
  emptyStateBanner: document.getElementById("emptyStateBanner"),
  faceitPlayerInput: document.getElementById("faceitPlayerInput"),
  faceitKeyInput: document.getElementById("faceitKeyInput"),
  faceitLimitInput: document.getElementById("faceitLimitInput"),
  faceitFetchBtn: document.getElementById("faceitFetchBtn"),
  faceitStatus: document.getElementById("faceitStatus"),
};

let currentOverview = null;
let listenersWired = false;

let currentPlayer = null;
let currentMatch = null;
const mapImgCache = new Map();

function getMapImage(mapName) {
  if (!mapName || mapName === "unknown") return null;
  if (!mapImgCache.has(mapName)) {
    const img = new Image();
    img._loaded = false;
    img._failed = false;
    img.onload = () => {
      img._loaded = true;
      if (currentPlayer?.heatmaps) {
        const idx = Number(els.heatmapSelect.value || 0);
        if (currentPlayer.heatmaps[idx]?.map_name === mapName) drawHeatmap(currentPlayer.heatmaps[idx]);
      }
    };
    img.onerror = () => { img._failed = true; };
    const embedded = window.__CS2_STATIC_DATA__?.map_images?.[mapName];
    img.src = embedded || `/static/maps/${encodeURIComponent(mapName)}.png`;
    mapImgCache.set(mapName, img);
  }
  return mapImgCache.get(mapName);
}

async function fetchJson(url) {
  const staticData = window.__CS2_STATIC_DATA__;
  if (staticData) {
    if (url === "/api/overview") return staticData.overview;
    if (url.startsWith("/api/players/")) {
      const [pathPart, queryPart] = url.slice("/api/players/".length).split("?");
      const sid = decodeURIComponent(pathPart);
      const mapParam = new URLSearchParams(queryPart || "").get("map") || "all";
      const pMap = staticData.players?.[sid];
      if (pMap) return pMap[mapParam] || pMap.all;
    }
    if (url.startsWith("/api/matches/")) {
      const mid = decodeURIComponent(url.slice("/api/matches/".length));
      if (staticData.matches?.[mid]) return staticData.matches[mid];
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function drawRadar(pillars) {
  const labels = [
    ["impact_wpa", "Impact/WPA"],
    ["mechanics", "Mechanics"],
    ["combat_trading", "Combat"],
    ["utility", "Utility"],
    ["economy_resources", "Economy"],
  ];
  const cx = 130, cy = 112, r = 74;
  const ptsFor = (scaleFn) =>
    labels.map(([k], i) => {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / labels.length;
      const rad = r * scaleFn(k);
      return [cx + rad * Math.cos(ang), cy + rad * Math.sin(ang)];
    });

  let svg = "";
  [0.25, 0.5, 0.75, 1.0].forEach((lvl) => {
    const pts = ptsFor(() => lvl).map((p) => p.join(",")).join(" ");
    svg += `<polygon points="${pts}" fill="none" stroke="#273248" stroke-width="1"/>`;
  });
  labels.forEach(([, lbl], i) => {
    const ang = -Math.PI / 2 + (i * 2 * Math.PI) / labels.length;
    const x = cx + (r + 16) * Math.cos(ang);
    const y = cy + (r + 14) * Math.sin(ang);
    svg += `<line x1="${cx}" y1="${cy}" x2="${cx + r * Math.cos(ang)}" y2="${cy + r * Math.sin(ang)}" stroke="#273248"/>`;
    svg += `<text x="${x}" y="${y}" fill="#8ea0bd" font-size="10" text-anchor="middle" dominant-baseline="middle">${lbl}</text>`;
  });

  const valPts = ptsFor((k) => Math.max(0.08, (pillars[k] || 0) / 100.0)).map((p) => p.join(",")).join(" ");
  svg += `<polygon points="${valPts}" fill="rgba(77,166,255,0.28)" stroke="#4da6ff" stroke-width="2"/>`;
  els.radarSvg.innerHTML = svg;

  els.pillarList.innerHTML = labels
    .map(([k, lbl]) => `<div class="pillar-item"><span>${lbl}</span><strong>${(pillars[k] ?? 0).toFixed(1)}</strong></div>`)
    .join("");
}

function drawHeatmap(hm) {
  const ctx = els.heatmapCanvas.getContext("2d");
  const w = els.heatmapCanvas.width, h = els.heatmapCanvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#080c13";
  ctx.fillRect(0, 0, w, h);

  if (!hm) return;

  // Draw official CS2 radar minimap image underneath
  const img = getMapImage(hm.map_name);
  if (img && img._loaded && !img._failed) {
    ctx.globalAlpha = 0.88;
    ctx.drawImage(img, 0, 0, w, h);
    ctx.globalAlpha = 1.0;
    // Slight dark tint so bright heatmap points pop clearly
    ctx.fillStyle = "rgba(8, 12, 19, 0.25)";
    ctx.fillRect(0, 0, w, h);
  } else {
    ctx.strokeStyle = "#162033";
    ctx.lineWidth = 1;
    for (let i = 1; i < 8; i++) {
      ctx.beginPath(); ctx.moveTo((w / 8) * i, 0); ctx.lineTo((w / 8) * i, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, (h / 8) * i); ctx.lineTo(w, (h / 8) * i); ctx.stroke();
    }
  }

  const grid = hm.grid || [];
  const rows = grid.length, cols = rows ? grid[0].length : 0;
  let maxVal = 1;
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) maxVal = Math.max(maxVal, grid[y][x]);

  const cw = w / Math.max(cols, 1), ch = h / Math.max(rows, 1);
  // Render soft glowing radial heat cells over the radar
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const v = grid[y][x];
      if (v <= 0) continue;
      const intensity = Math.min(1, Math.pow(v / maxVal, 0.55));
      const cx = (x + 0.5) * cw;
      const cy = (y + 0.5) * ch;
      const rad = Math.max(cw, ch) * 1.15;
      const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, rad);
      if (hm.side === "CT") {
        grad.addColorStop(0, `rgba(56, 189, 248, ${0.28 + intensity * 0.62})`);
        grad.addColorStop(1, "rgba(56, 189, 248, 0)");
      } else {
        grad.addColorStop(0, `rgba(251, 146, 60, ${0.28 + intensity * 0.62})`);
        grad.addColorStop(1, "rgba(251, 146, 60, 0)");
      }
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Overlay sampled trajectory dots for crisp spot accuracy
  const pts = hm.points || [];
  ctx.fillStyle = hm.side === "CT" ? "rgba(186, 230, 253, 0.75)" : "rgba(254, 215, 170, 0.75)";
  for (const [px, py] of pts) {
    ctx.beginPath();
    ctx.arc(px * w, py * h, 1.8, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = "rgba(8, 12, 19, 0.72)";
  ctx.fillRect(8, 8, 185, 22);
  ctx.fillStyle = "#e6edf7";
  ctx.font = "bold 12px Inter, sans-serif";
  ctx.fillText(`${hm.map_name || "unknown"} • ${hm.side} presence`, 14, 23);
}

function drawWpaCurve(curve) {
  const ctx = els.wpaCanvas.getContext("2d");
  const w = els.wpaCanvas.width, h = els.wpaCanvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#080c13";
  ctx.fillRect(0, 0, w, h);

  // 50% line
  ctx.strokeStyle = "#273248";
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  ctx.setLineDash([]);

  if (!curve || !curve.length) return;
  const maxSec = Math.max(10, curve[curve.length - 1].sec || 10);

  ctx.strokeStyle = "#4da6ff";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  curve.forEach((pt, idx) => {
    const x = 36 + ((w - 56) * (pt.sec || 0)) / maxSec;
    const y = h - 18 - ((h - 36) * (pt.ct_win_prob || 50)) / 100;
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#8ea0bd";
  ctx.font = "11px Inter, sans-serif";
  ctx.fillText("100% CT", 6, 16);
  ctx.fillText("50%", 10, h / 2 + 4);
  ctx.fillText("0% (T)", 6, h - 8);
}

function renderPlayer(p) {
  currentPlayer = p;
  const scopeLabel = p.active_map && p.active_map !== "all" ? p.active_map : "All Maps (Overall)";
  els.rating100.textContent = p.overall_rating_100.toFixed(1);
  els.hltvRating.textContent = `HLTV Hybrid: ${p.hltv_hybrid_rating.toFixed(2)}`;
  els.wpaDelta.textContent = `NN WPA/rd: ${p.avg_wpa_pct >= 0 ? "+" : ""}${p.avg_wpa_pct.toFixed(2)}%`;
  const seasonNote = p.faceit_season?.overall?.matches ? ` • ${p.faceit_season.overall.matches} FACEIT season matches` : "";
  els.playerMeta.textContent = `${p.name} • ${scopeLabel} • ${p.matches_played} demo(s) (${p.rounds_played} rounds)${seasonNote}`;

  // Populate map filter dropdown while preserving selection
  const maps = p.maps_played || [];
  els.mapFilterSelect.innerHTML = [
    `<option value="all">All Maps (Overall)</option>`,
    ...maps.map((m) => `<option value="${m}">${m}</option>`),
  ].join("");
  els.mapFilterSelect.value = p.active_map || "all";

  // Per-Map Breakdown table
  const ovs = p.overall_summary || {
    matches: p.matches_played,
    rounds: p.rounds_played,
    overall_rating_100: p.overall_rating_100,
    hltv_hybrid_rating: p.hltv_hybrid_rating,
    avg_wpa_pct: p.avg_wpa_pct,
    kd_ratio: (p.combat.kills / Math.max(p.combat.deaths, 1)),
    adr: p.combat.adr,
    primary_ct_role: p.roles.primary_ct_role,
    primary_t_role: p.roles.primary_t_role,
  };
  const overallRow = `
    <tr class="clickable-row ${p.active_map === "all" ? "active-row" : ""}" data-map="all">
      <td><strong>All Maps (Overall)</strong></td>
      <td>${ovs.matches}</td>
      <td>${ovs.rounds}</td>
      <td><strong>${ovs.overall_rating_100.toFixed(1)}</strong></td>
      <td>${ovs.hltv_hybrid_rating.toFixed(2)}</td>
      <td class="${ovs.avg_wpa_pct >= 0 ? "pos" : "neg"}">${ovs.avg_wpa_pct >= 0 ? "+" : ""}${ovs.avg_wpa_pct.toFixed(2)}%</td>
      <td>${Number(ovs.kd_ratio).toFixed(2)}</td>
      <td>${ovs.adr}</td>
      <td>${String(ovs.primary_ct_role).replace("CT_", "")} / ${String(ovs.primary_t_role).replace("T_", "")}</td>
    </tr>`;
  els.perMapBody.innerHTML = overallRow + (p.per_map_breakdown || [])
    .map((m) => `
      <tr class="clickable-row ${p.active_map === m.map_name ? "active-row" : ""}" data-map="${m.map_name}">
        <td><strong>${m.map_name}</strong></td>
        <td>${m.matches}</td>
        <td>${m.rounds}</td>
        <td><strong>${m.overall_rating_100.toFixed(1)}</strong></td>
        <td>${m.hltv_hybrid_rating.toFixed(2)}</td>
        <td class="${m.avg_wpa_pct >= 0 ? "pos" : "neg"}">${m.avg_wpa_pct >= 0 ? "+" : ""}${m.avg_wpa_pct.toFixed(2)}%</td>
        <td>${m.kd_ratio.toFixed(2)}</td>
        <td>${m.adr}</td>
        <td>${m.primary_ct_role.replace("CT_", "")} / ${m.primary_t_role.replace("T_", "")}</td>
      </tr>`)
    .join("");

  els.perMapBody.querySelectorAll("tr[data-map]").forEach((tr) => {
    tr.addEventListener("click", () => loadPlayer(els.playerSelect.value, tr.dataset.map));
  });

  // Match History table
  els.matchHistoryBody.innerHTML = (p.match_history || []).slice().reverse()
    .map((m) => `
      <tr class="clickable-row" data-match-id="${m.match_id}">
        <td title="${m.match_id}">${m.match_id.slice(0, 14)}…</td>
        <td>${m.map_name}</td>
        <td>${m.rounds_played}</td>
        <td><strong>${m.overall_rating_100.toFixed(1)}</strong></td>
        <td class="${m.avg_wpa_pct >= 0 ? "pos" : "neg"}">${m.avg_wpa_pct >= 0 ? "+" : ""}${m.avg_wpa_pct.toFixed(2)}%</td>
        <td>${m.kills}/${m.deaths}</td>
        <td>${m.adr}</td>
        <td>${m.kast_pct}%</td>
      </tr>`)
    .join("");

  els.matchHistoryBody.querySelectorAll("tr[data-match-id]").forEach((tr) => {
    tr.addEventListener("click", () => {
      els.matchSelect.value = tr.dataset.matchId;
      loadMatch(tr.dataset.matchId);
    });
  });

  // 2026 FACEIT Season History (all matches via Data API)
  const fs = p.faceit_season;
  if (fs && fs.overall) {
    els.faceitSeasonSection.style.display = "";
    const sc = fs.scoped || fs.overall;
    const scopeTxt = p.active_map && p.active_map !== "all" ? p.active_map : "All Maps";
    els.seasonTitle.textContent = `2026 FACEIT Season (${scopeTxt} • ${sc.matches} matches, ${sc.rounds} rounds)`;
    els.seasonEloBadge.textContent = sc.faceit_elo ? `Lvl ${sc.skill_level} • ${sc.faceit_elo} Elo` : "FACEIT Season";
    els.seasonKpis.innerHTML = [
      ["Matches (W-L)", `${sc.matches} (${sc.wins}-${sc.losses})`],
      ["Win Rate", `${sc.win_rate_pct}%`],
      ["Season K/D", `${sc.kd_ratio.toFixed(2)}`],
      ["Season ADR", `${sc.adr}`],
      ["HS %", `${sc.hs_pct}%`],
      ["Entry Win %", `${sc.entry_win_pct}% (${sc.entry_wins}/${sc.entry_count})`],
      ["Util ADR / Flashes", `${sc.utility_adr} / ${sc.enemies_flashed_per_rd} rd`],
      ["Clutches (1v1 / 1v2)", `${sc.c1v1_win}-${sc.c1v1_att} | ${sc.c1v2_win}-${sc.c1v2_att}`],
    ].map(([lbl, val]) => `<div class="kpi-box"><div class="val" style="font-size:15px">${val}</div><div class="lbl">${lbl}</div></div>`).join("");

    els.seasonMapBody.innerHTML = (fs.per_map || []).map((m) => `
      <tr class="clickable-row ${p.active_map === m.map_name ? "active-row" : ""}" data-smap="${m.map_name}">
        <td><strong>${m.map_name}</strong></td><td>${m.matches}</td><td>${m.wins}-${m.losses}</td>
        <td class="${m.win_rate_pct >= 50 ? "pos" : "neg"}">${m.win_rate_pct}%</td>
        <td>${m.kd_ratio.toFixed(2)}</td><td>${m.adr}</td><td>${m.hs_pct}%</td>
        <td>${m.entry_win_pct}%</td><td>${m.utility_adr}</td>
      </tr>`).join("");

    els.seasonMapBody.querySelectorAll("tr[data-smap]").forEach((tr) => {
      tr.addEventListener("click", () => {
        if ((p.maps_played || []).includes(tr.dataset.smap)) loadPlayer(els.playerSelect.value, tr.dataset.smap);
      });
    });

    els.seasonMatchesBody.innerHTML = (fs.matches || []).map((m) => `
      <tr>
        <td>${m.date}</td><td>${m.map_name}</td><td>${m.score}</td>
        <td class="${m.won ? "pos" : "neg"}">${m.won ? "W" : "L"}</td>
        <td>${m.kills}/${m.deaths}/${m.assists}</td><td>${m.adr}</td><td>${m.hs_pct}%</td>
        <td>${m.has_demo ? '<span class="pos">Demo Parsed</span>' : '<span style="color:var(--muted)">API Stats</span>'}</td>
      </tr>`).join("");
  } else {
    els.faceitSeasonSection.style.display = "none";
  }

  els.ctRole.textContent = p.roles.primary_ct_role;
  els.tRole.textContent = p.roles.primary_t_role;
  els.ctZone.textContent = `CT rounds: ${Object.values(p.roles.ct_distribution || {}).reduce((a, b) => a + b, 0)}`;
  els.tZone.textContent = `T rounds: ${Object.values(p.roles.t_distribution || {}).reduce((a, b) => a + b, 0)}`;

  const allRoles = [
    ...Object.entries(p.roles.ct_distribution || {}).map(([r, c]) => ({ r, c, side: "CT" })),
    ...Object.entries(p.roles.t_distribution || {}).map(([r, c]) => ({ r, c, side: "T" })),
  ].sort((a, b) => b.c - a.c).slice(0, 5);
  const maxRole = Math.max(1, ...allRoles.map((x) => x.c));
  els.roleBreakdown.innerHTML = allRoles
    .map((x) => `
      <div class="role-bar-row">
        <span style="width:130px">${x.r}</span>
        <div class="role-bar-track"><div class="role-bar-fill" style="width:${(x.c / maxRole) * 100}%;background:${x.side === "CT" ? "#4da6ff" : "#f5a623"}"></div></div>
        <span style="width:32px;text-align:right">${x.c}</span>
      </div>`)
    .join("");

  drawRadar(p.pillars || {});

  const c = p.coaching || {};
  els.strengthsList.innerHTML = (c.strengths || []).map((s) => `<li class="strength"><strong>${s.title}</strong><br>${s.detail}</li>`).join("") || "<li>No standout strengths flagged yet.</li>";
  els.leaksList.innerHTML = (c.leaks || []).map((l) => `<li class="leak"><strong>[${l.severity}] ${l.title}</strong><br>${l.detail}</li>`).join("") || "<li>No major leaks detected.</li>";
  els.drillsList.innerHTML = (c.drills || []).map((d) => `<li class="drill"><strong>${d.focus}</strong><br>${d.drill}</li>`).join("");
  els.mistakesList.innerHTML = (c.worst_rounds || []).map((m) => `<li class="mistake"><strong>${m.match_id} Rd ${m.round_num} (${m.side} ${m.role})</strong> • WPA ${m.wpa_delta_pct}%<br>${(m.reasons || []).join(", ")}</li>`).join("") || "<li>No severe negative-WPA mistakes recorded.</li>";

  // Economy
  const ec = p.economy || {};
  els.econKpis.innerHTML = [
    ["Avg Equip", `$${Math.round(ec.avg_equip_value || 0)}`],
    ["Dmg / $1k", `${(ec.dmg_per_1k_equip || 0).toFixed(1)}`],
    ["Survival", `${(ec.survival_rate_pct || 0).toFixed(1)}%`],
  ].map(([lbl, val]) => `<div class="kpi-box"><div class="val">${val}</div><div class="lbl">${lbl}</div></div>`).join("");

  els.buyTierBody.innerHTML = (p.buy_tier_breakdown || [])
    .map((b) => `<tr>
      <td><strong>${b.buy_tier}</strong></td><td>${b.rounds}</td><td>${b.win_rate_pct}%</td>
      <td>$${Math.round(b.avg_equip)}</td><td>${b.avg_damage}</td>
      <td class="${b.avg_wpa_pct >= 0 ? "pos" : "neg"}">${b.avg_wpa_pct >= 0 ? "+" : ""}${b.avg_wpa_pct}%</td>
      <td>${b.survival_pct}%</td>
    </tr>`).join("");

  // Telemetry grid
  const cb = p.combat || {}, mc = p.mechanics || {}, ut = p.utility || {};
  const stats = [
    ["ADR", cb.adr], ["KAST %", `${cb.kast_pct}%`], ["K/D", `${(cb.kills / Math.max(cb.deaths, 1)).toFixed(2)}`],
    ["Opening Win %", `${cb.opening_duel_win_pct}%`], ["Untraded Death %", `${cb.untraded_death_pct}%`], ["Clutches", `${cb.clutch_wins}/${cb.clutch_attempts}`],
    ["Counter-Strafe %", `${mc.counter_strafe_pct}%`], ["Headshot %", `${mc.headshot_pct}%`], ["Median TTK", `${mc.median_ttk_ms} ms`],
    ["Util ADR", ut.utility_dmg_per_round], ["Flash Assists", ut.flash_assists], ["Wasted Util %", `${ut.wasted_util_pct}%`],
  ];
  els.telemetryGrid.innerHTML = stats
    .map(([lbl, val]) => `<div class="kpi-box"><div class="val">${val ?? "--"}</div><div class="lbl">${lbl}</div></div>`)
    .join("");

  // Heatmaps
  const hms = p.heatmaps || [];
  els.heatmapSelect.innerHTML = hms.map((h, i) => `<option value="${i}">${h.map_name} — ${h.side}</option>`).join("");
  drawHeatmap(hms[0]);

  // Round Swings & Duel Swings (per-round and per-duel normalized)
  const sw = p.swings || {};
  const avgRsw = Number(sw.avg_round_swing_pct || 0);
  const avgDsw = Number(sw.avg_duel_swing_pct || 0);
  const kRd = Number(sw.kill_swing_per_round_pct || 0);
  const dRd = Number(sw.death_swing_per_round_pct || 0);
  const kAvg = Number(sw.avg_swing_per_kill_pct || 0);
  const dAvg = Number(sw.avg_swing_per_death_pct || 0);
  els.swingKpis.innerHTML = [
    ["Round Swing / Rd", `${avgRsw >= 0 ? "+" : ""}${avgRsw.toFixed(2)}%`],
    ["Duel Swing / Rd", `${avgDsw >= 0 ? "+" : ""}${avgDsw.toFixed(2)}%`],
    ["Duels (W - L)", `${sw.duels_won || 0}W - ${sw.duels_lost || 0}L`],
    ["Kill Swing / Rd", `+${Math.abs(kRd).toFixed(2)}% (+${Math.abs(kAvg).toFixed(1)}%/kill)`],
    ["Death Swing / Rd", `${dRd.toFixed(2)}% (${dAvg.toFixed(1)}%/death)`],
    ["Underdog / Throws", `${sw.underdog_duels_won || 0} / ${sw.advantage_deaths || 0}`],
  ].map(([lbl, val]) => `<div class="kpi-box"><div class="val" style="font-size:15px">${val}</div><div class="lbl">${lbl}</div></div>`).join("");

  els.posDuelsList.innerHTML = (sw.top_positive_duels || []).map((d) => `
    <li class="strength">
      <strong>+${d.duel_swing_pct.toFixed(1)}% • ${d.context_tag}</strong> (${d.map_name} Rd ${d.round_num}, ${d.side})<br>
      ${d.weapon}${d.headshot ? " HS" : ""} vs ${d.opponent} • Win Prob: ${d.before_prob_pct}% → ${d.after_prob_pct}%
    </li>`).join("") || "<li>No positive duel swings recorded.</li>";

  els.negDuelsList.innerHTML = (sw.top_negative_duels || []).map((d) => `
    <li class="leak">
      <strong>${d.duel_swing_pct.toFixed(1)}% • ${d.context_tag}</strong> (${d.map_name} Rd ${d.round_num}, ${d.side})<br>
      Lost to ${d.opponent} (${d.weapon}) • Win Prob: ${d.before_prob_pct}% → ${d.after_prob_pct}%
    </li>`).join("") || "<li>No negative duel swings recorded.</li>";

  // CT vs T Side Splits
  const ss = p.side_splits || {};
  els.sideSplitsBody.innerHTML = ["CT", "T"].filter((sd) => ss[sd]).map((sd) => {
    const s = ss[sd];
    return `<tr>
      <td><strong>${sd}</strong></td><td>${s.rounds}</td><td>${s.win_pct}%</td><td>${s.kd_ratio.toFixed(2)}</td>
      <td>${s.adr}</td><td>${s.kast_pct}%</td><td>${s.opening_win_pct}%</td>
      <td class="${s.avg_round_swing_pct >= 0 ? "pos" : "neg"}">${s.avg_round_swing_pct >= 0 ? "+" : ""}${s.avg_round_swing_pct}%</td>
      <td class="${s.avg_duel_swing_pct >= 0 ? "pos" : "neg"}">${s.avg_duel_swing_pct >= 0 ? "+" : ""}${s.avg_duel_swing_pct}%</td>
    </tr>`;
  }).join("");

  // Clutch & Multi-kill strip
  els.clutchMultiStrip.innerHTML = [
    ["Multi-Kills (2K/3K/4K/5K)", `${cb.k2_rounds || 0} / ${cb.k3_rounds || 0} / ${cb.k4_rounds || 0} / ${cb.k5_rounds || 0}`],
    ["Clutches (1v1 / 1v2 / 1v3+)", `${cb.clutch_1v1_win || 0}-${cb.clutch_1v1_att || 0} | ${cb.clutch_1v2_win || 0}-${cb.clutch_1v2_att || 0} | ${cb.clutch_1v3p_win || 0}-${cb.clutch_1v3p_att || 0}`],
    ["Special (Smoke/WB/Blind)", `${cb.smoke_kills || 0} / ${cb.wallbang_kills || 0} / ${cb.blind_kills || 0}`],
  ].map(([lbl, val]) => `<div class="kpi-box"><div class="val" style="font-size:14px">${val}</div><div class="lbl">${lbl}</div></div>`).join("");

  // Weapons table
  els.weaponsBody.innerHTML = (p.weapon_stats || []).map((w) => `
    <tr>
      <td><strong>${w.weapon}</strong></td><td>${w.kills}</td><td>${w.hs_pct}%</td>
      <td>${w.damage}</td><td>${w.accuracy_pct}%</td><td>${w.counter_strafe_pct}%</td>
    </tr>`).join("");

  // Recent rounds table
  els.roundsBody.innerHTML = (p.recent_rounds || []).slice().reverse().map((r) => {
    const dsw = Number(r.duel_swing_pct || 0);
    return `
    <tr>
      <td>${r.match_id}</td><td>${r.round_num}</td><td>${r.side}</td><td>${r.role}</td>
      <td>${r.buy_tier}</td><td>$${Math.round(r.equip_value)}</td><td>${r.primary_weapon}</td>
      <td>${r.kills}/${r.deaths}</td><td>${Math.round(r.damage_dealt)}</td>
      <td>${r.kast ? "Yes" : "No"}</td>
      <td class="${dsw >= 0 ? "pos" : "neg"}">${dsw >= 0 ? "+" : ""}${dsw.toFixed(1)}%</td>
      <td class="${r.wpa_delta_pct >= 0 ? "pos" : "neg"}">${r.wpa_delta_pct >= 0 ? "+" : ""}${r.wpa_delta_pct.toFixed(1)}%</td>
      <td>${r.won_round ? "WIN" : "LOSS"}</td>
    </tr>`;
  }).join("");
}

async function loadMatch(matchId) {
  if (!matchId) return;
  currentMatch = await fetchJson(`/api/matches/${encodeURIComponent(matchId)}`);
  const keys = Object.keys(currentMatch.win_prob_curves || {}).sort((a, b) => Number(a) - Number(b));
  els.roundCurveSelect.innerHTML = keys.map((k) => `<option value="${k}">Round ${k}</option>`).join("");
  if (keys.length) drawWpaCurve(currentMatch.win_prob_curves[keys[0]]);
}

async function loadPlayer(playerId, mapName = "all") {
  const qs = mapName && mapName !== "all" ? `?map=${encodeURIComponent(mapName)}` : "";
  const p = await fetchJson(`/api/players/${encodeURIComponent(playerId)}${qs}`);
  renderPlayer(p);
}

async function uploadSelectedFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => /\.(dem|dem\.zst|dem\.gz)$/i.test(f.name));
  if (!files.length) {
    els.demoActionStatus.textContent = "Please select valid .dem, .dem.zst, or .dem.gz replay files.";
    return;
  }
  els.demoBrowseBtn.disabled = true;
  els.ingestPathBtn.disabled = true;
  let loaded = 0;
  const errors = [];
  for (let i = 0; i < files.length; i += 1) {
    const f = files[i];
    els.demoActionStatus.textContent = `Uploading & parsing (${i + 1}/${files.length}): ${f.name}...`;
    try {
      const resp = await fetch(`/api/upload-demo?filename=${encodeURIComponent(f.name)}`, {
        method: "POST",
        body: f,
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      loaded += 1;
    } catch (err) {
      errors.push(`${f.name}: ${err.message}`);
    }
  }
  els.demoBrowseBtn.disabled = false;
  els.ingestPathBtn.disabled = false;
  els.demoFileInput.value = "";
  els.demoActionStatus.textContent = errors.length
    ? `Loaded ${loaded}/${files.length} demo(s). Errors: ${errors.join("; ")}`
    : `Loaded & analyzed ${loaded} match(es) cleanly!`;
  if (loaded > 0) await init();
}

function wireEventListeners() {
  if (listenersWired) return;
  listenersWired = true;

  els.playerSelect.addEventListener("change", () => loadPlayer(els.playerSelect.value, "all"));
  els.mapFilterSelect.addEventListener("change", () => loadPlayer(els.playerSelect.value, els.mapFilterSelect.value));
  els.matchSelect.addEventListener("change", () => loadMatch(els.matchSelect.value));
  els.heatmapSelect.addEventListener("change", () => {
    if (currentPlayer?.heatmaps) drawHeatmap(currentPlayer.heatmaps[Number(els.heatmapSelect.value)]);
  });
  els.roundCurveSelect.addEventListener("change", () => {
    if (currentMatch?.win_prob_curves) drawWpaCurve(currentMatch.win_prob_curves[els.roundCurveSelect.value]);
  });

  els.loadDemosToggleBtn?.addEventListener("click", () => {
    els.loadDemosDrawer.classList.toggle("hidden");
  });

  els.exportHtmlBtn?.addEventListener("click", () => {
    const player = els.playerSelect.value || "";
    const qs = player ? `?player=${encodeURIComponent(player)}` : "";
    window.location.href = `/api/export-html${qs}`;
  });

  els.demoBrowseBtn?.addEventListener("click", () => els.demoFileInput.click());
  els.demoFileInput?.addEventListener("change", (e) => uploadSelectedFiles(e.target.files));

  if (els.demoDropZone) {
    ["dragenter", "dragover"].forEach((ev) => {
      els.demoDropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        els.demoDropZone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      els.demoDropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        els.demoDropZone.classList.remove("drag-over");
      });
    });
    els.demoDropZone.addEventListener("drop", (e) => uploadSelectedFiles(e.dataTransfer?.files));
  }

  els.useRawDirBtn?.addEventListener("click", () => {
    if (currentOverview?.raw_demos_dir) els.ingestPathInput.value = currentOverview.raw_demos_dir;
  });

  els.ingestPathBtn?.addEventListener("click", async () => {
    const pathVal = els.ingestPathInput.value.trim();
    els.ingestPathBtn.disabled = true;
    els.demoActionStatus.textContent = "Scanning & parsing demos at path (larger matches may take 15-30s each)...";
    try {
      const resp = await fetch("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: pathVal }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      els.demoActionStatus.textContent = `Analyzed ${data.ingested.length} match(es) into dashboard!`;
      await init();
    } catch (err) {
      els.demoActionStatus.textContent = `Error: ${err.message}`;
    } finally {
      els.ingestPathBtn.disabled = false;
    }
  });

  els.retrainNnBtn?.addEventListener("click", async () => {
    els.retrainNnBtn.disabled = true;
    els.demoActionStatus.textContent = "Training CS2WinProbNet on all parsed matches and rescoring...";
    try {
      const resp = await fetch("/api/train-nn", { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      els.demoActionStatus.textContent =
        `Trained on ${data.num_rounds} rounds (${data.num_matches} matches) | Val AUC: ${data.final_auc}, Brier: ${data.final_brier} | Rescored ${data.rescored_matches} match(es).`;
      await init();
    } catch (err) {
      els.demoActionStatus.textContent = `Error: ${err.message}`;
    } finally {
      els.retrainNnBtn.disabled = false;
    }
  });

  els.faceitFetchBtn?.addEventListener("click", async () => {
    const player = els.faceitPlayerInput.value.trim();
    if (!player) {
      els.faceitStatus.textContent = "Enter a FACEIT nickname or SteamID64.";
      return;
    }
    els.faceitFetchBtn.disabled = true;
    els.faceitStatus.textContent = "Fetching & analyzing FACEIT demos...";
    try {
      const resp = await fetch("/api/fetch-faceit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          player,
          max_matches: Number(els.faceitLimitInput.value || 5),
          api_key: els.faceitKeyInput.value.trim() || null,
          auto_ingest: true,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      els.faceitStatus.textContent = `Downloaded ${data.downloaded_files.length} demo(s), ingested ${data.ingested.length} match(es).`;
      await init();
    } catch (err) {
      els.faceitStatus.textContent = `Error: ${err.message}`;
    } finally {
      els.faceitFetchBtn.disabled = false;
    }
  });
}

async function init() {
  const isStatic = Boolean(window.__CS2_STATIC_DATA__);
  const ov = await fetchJson("/api/overview");
  currentOverview = ov;

  if (isStatic) {
    els.loadDemosToggleBtn?.classList.add("hidden");
    els.exportHtmlBtn?.classList.add("hidden");
    els.loadDemosDrawer?.classList.add("hidden");
    els.emptyStateBanner?.classList.add("hidden");
  } else if (!(ov.matches || []).length) {
    els.emptyStateBanner?.classList.remove("hidden");
    els.loadDemosDrawer?.classList.remove("hidden");
    if (ov.raw_demos_dir && !els.ingestPathInput.value) els.ingestPathInput.value = ov.raw_demos_dir;
  } else {
    els.emptyStateBanner?.classList.add("hidden");
  }

  els.nnBadge.textContent = ov.nn_checkpoint_exists ? "NN WPA: Trained PyTorch" : "NN WPA: Calibrated Prior";
  els.nnBadge.classList.toggle("prior", !ov.nn_checkpoint_exists);

  els.playerSelect.innerHTML = (ov.players || [])
    .map((p) => {
      const sTxt = p.season_matches ? `, ${p.season_matches} season` : "";
      return `<option value="${p.steamid}">${p.name} (${p.matches_played}m${sTxt} • ${p.avg_rating_100}/100)</option>`;
    }).join("");
  els.matchSelect.innerHTML = (ov.matches || [])
    .map((m) => `<option value="${m.match_id}">${m.match_id} (${m.map_name}, ${m.ct_score}-${m.t_score})</option>`).join("");

  wireEventListeners();

  if (ov.players?.length) {
    const defaultSid = window.__CS2_STATIC_DATA__?.default_player || ov.players[0].steamid;
    els.playerSelect.value = defaultSid;
    await loadPlayer(defaultSid, "all");
  }
  if (ov.matches?.length) await loadMatch(ov.matches[0].match_id);
}

init().catch((err) => console.error(err));
