(() => {
  const C = {
    bg: "#14120F",
    surface: "#1C1915",
    hairline: "#3A342B",
    bone: "#EAE3D4",
    muted: "#8F8677",
    amber: "#E3A13A",
    moss: "#7C9A72",
    copper: "#C9683A",
    oxblood: "#A23B3B",
  };

  const state = {
    pnl: [],
    tox: [],
    regimes: [],
    ws: null,
    replayEvents: [],
  };

  const navBtns = document.querySelectorAll(".nav-btn");
  const views = {
    live: document.getElementById("viewLive"),
    league: document.getElementById("viewLeague"),
    autopsy: document.getElementById("viewAutopsy"),
  };

  navBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      navBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.view;
      Object.entries(views).forEach(([k, el]) => {
        el.className = k === target ? "view-active" : "view-hidden";
      });
      if (target === "league") loadLeague();
      if (target === "autopsy") loadReplay();
    });
  });

  function drawLadder(frame) {
    const canvas = document.getElementById("ladderCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);

    const mid = frame.mid || 10000;
    document.getElementById("midLabel").textContent = `MID ${mid.toFixed(1)}`;
    const centerX = w * 0.5;
    const rows = 15;
    const rowH = h / rows;
    const topPx = Math.round(mid) + Math.floor(rows / 2);

    const bidMap = new Map(frame.bids || []);
    const askMap = new Map(frame.asks || []);
    const ourBids = new Set(frame.our_bids || []);
    const ourAsks = new Set(frame.our_asks || []);
    let maxQ = 10;
    bidMap.forEach((q) => { if (q > maxQ) maxQ = q; });
    askMap.forEach((q) => { if (q > maxQ) maxQ = q; });

    ctx.font = "12px BundledMono, ui-monospace, monospace";
    for (let i = 0; i < rows; i++) {
      const px = topPx - i;
      const y = i * rowH;
      ctx.strokeStyle = "#211D17";
      ctx.beginPath();
      ctx.moveTo(0, y + rowH);
      ctx.lineTo(w, y + rowH);
      ctx.stroke();

      const bq = bidMap.get(px) || 0;
      const aq = askMap.get(px) || 0;
      if (bq > 0) {
        const bw = (bq / maxQ) * (centerX - 48);
        ctx.fillStyle = C.moss;
        ctx.fillRect(centerX - 36 - bw, y + 4, bw, rowH - 8);
      }
      if (aq > 0) {
        const aw = (aq / maxQ) * (centerX - 48);
        ctx.fillStyle = C.copper;
        ctx.fillRect(centerX + 36, y + 4, aw, rowH - 8);
      }

      const isOur = ourBids.has(px) || ourAsks.has(px);
      ctx.fillStyle = isOur ? C.amber : C.bone;
      ctx.textAlign = "center";
      ctx.fillText(String(px), centerX, y + rowH * 0.68);
      if (isOur) {
        ctx.fillStyle = C.amber;
        ctx.fillRect(centerX - 30, y + 3, 4, rowH - 6);
        ctx.fillRect(centerX + 26, y + 3, 4, rowH - 6);
      }
    }
  }

  function drawPnl() {
    const canvas = document.getElementById("pnlCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);

    const pts = state.pnl;
    if (pts.length < 2) return;
    let minV = Math.min(0, ...pts);
    let maxV = Math.max(10, ...pts);
    if (maxV === minV) maxV = minV + 10;

    const toX = (i) => (i / (pts.length - 1)) * (w - 20) + 10;
    const toY = (v) => h - 14 - ((v - minV) / (maxV - minV)) * (h - 28);

    // Zero rule
    ctx.strokeStyle = C.hairline;
    ctx.beginPath();
    ctx.moveTo(0, toY(0));
    ctx.lineTo(w, toY(0));
    ctx.stroke();

    // Drawdown shading in oxblood beneath peak
    let peak = pts[0];
    ctx.fillStyle = "rgba(162, 59, 59, 0.26)";
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(peak));
    for (let i = 0; i < pts.length; i++) {
      if (pts[i] > peak) peak = pts[i];
      ctx.lineTo(toX(i), toY(peak));
    }
    for (let i = pts.length - 1; i >= 0; i--) {
      ctx.lineTo(toX(i), toY(pts[i]));
    }
    ctx.closePath();
    ctx.fill();

    // PnL line in bone/amber
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((v, i) => {
      if (i === 0) ctx.moveTo(toX(i), toY(v));
      else ctx.lineTo(toX(i), toY(v));
    });
    ctx.stroke();
  }

  function drawInventoryRuler(pos, qMax, softCap) {
    const svg = document.getElementById("invSvg");
    const w = 720;
    const mapX = (q) => 40 + ((q + qMax) / (2 * qMax)) * (w - 80);
    const nx = mapX(Math.max(-qMax, Math.min(qMax, pos)));
    const sxL = mapX(-softCap);
    const sxR = mapX(softCap);

    svg.innerHTML = `
      <line x1="40" y1="32" x2="${w - 40}" y2="32" stroke="${C.hairline}" stroke-width="2" />
      <line x1="40" y1="20" x2="40" y2="44" stroke="${C.oxblood}" stroke-width="2" />
      <line x1="${w - 40}" y1="20" x2="${w - 40}" y2="44" stroke="${C.oxblood}" stroke-width="2" />
      <line x1="${sxL}" y1="24" x2="${sxL}" y2="40" stroke="${C.muted}" stroke-width="1" />
      <line x1="${sxR}" y1="24" x2="${sxR}" y2="40" stroke="${C.muted}" stroke-width="1" />
      <line x1="${mapX(0)}" y1="22" x2="${mapX(0)}" y2="42" stroke="${C.hairline}" stroke-width="1" />
      <circle cx="${nx}" cy="32" r="6" fill="${C.amber}" />
      <text x="40" y="58" fill="${C.muted}" font-size="11" font-family="monospace">-${qMax}</text>
      <text x="${w - 58}" y="58" fill="${C.muted}" font-size="11" font-family="monospace">+${qMax}</text>
    `;
  }

  function drawToxicity() {
    const canvas = document.getElementById("toxCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);

    const thresholds = [
      { v: 0.30, c: C.muted },
      { v: 0.60, c: C.amber },
      { v: 0.85, c: C.oxblood },
    ];
    thresholds.forEach((th) => {
      const y = h - 12 - th.v * (h - 24);
      ctx.strokeStyle = th.c;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
      ctx.setLineDash([]);
    });

    const pts = state.tox;
    if (pts.length < 2) return;
    ctx.strokeStyle = C.bone;
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    pts.forEach((v, i) => {
      const x = (i / (pts.length - 1)) * (w - 20) + 10;
      const y = h - 12 - v * (h - 24);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  function updateTape(tape) {
    const el = document.getElementById("decisionTape");
    el.innerHTML = (tape || [])
      .map((row) => {
        const cls = row.status === "PULLED" || row.status === "HALTED" ? "oxblood" : row.status === "WIDENED" ? "amber" : "moss";
        return `<div class="tape-row">
          <span class="muted">${row.t}ms</span>
          <span class="${cls}">${row.status}</span>
          <span class="bone">${(row.reasons || []).join(", ")}</span>
          <span class="muted">tox=${row.tox} q=${row.pos}</span>
          <span class="amber">${row.bid ?? "—"} / ${row.ask ?? "—"}</span>
        </div>`;
      })
      .join("");
  }

  function connectLive(scenario) {
    if (state.ws) state.ws.close();
    state.pnl = [];
    state.tox = [];
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live?scenario=${encodeURIComponent(scenario)}`);
    state.ws = ws;

    ws.onmessage = (ev) => {
      const f = JSON.parse(ev.data);
      state.pnl.push(f.pnl);
      state.tox.push(f.toxicity);
      if (state.pnl.length > 150) state.pnl.shift();
      if (state.tox.length > 150) state.tox.shift();

      document.getElementById("clockVal").textContent = `${(f.t_ms / 1000).toFixed(1)}s`;
      document.getElementById("statusWord").textContent = f.status;
      const dot = document.getElementById("statusDot");
      dot.style.background =
        f.status === "QUOTING" ? C.moss : f.status === "WIDENED" ? C.amber : C.oxblood;

      document.getElementById("pnlHead").textContent = String(f.pnl);
      document.getElementById("invHead").textContent = `q = ${f.pos} (p99 ${f.p99_us} us)`;
      document.getElementById("regimeHead").textContent = f.regime;

      document.getElementById("figRealized").textContent = String(f.realized);
      document.getElementById("figUnrealized").textContent = String(f.unrealized);
      document.getElementById("figSharpe").textContent = f.sharpe.toFixed(2);
      document.getElementById("figFillRate").textContent = f.fill_rate.toFixed(3);
      document.getElementById("figMarkout").textContent = f.markout.toFixed(3);

      drawLadder(f);
      drawPnl();
      drawInventoryRuler(f.pos, f.q_max, f.soft_cap);
      drawToxicity();
      updateTape(f.tape);
    };
  }

  async function loadLeague() {
    const res = await fetch("/api/league");
    const data = await res.json();
    const tbody = document.getElementById("leagueBody");
    tbody.innerHTML = (data.standings || [])
      .map(
        (r, i) => `<tr>
          <td class="rank-num">#${i + 1}</td>
          <td>${r.agent}</td>
          <td class="amber">${r.elo.toFixed(1)}</td>
          <td>${r.wins}-${r.losses}-${r.draws}</td>
          <td>${r.mean_pnl.toFixed(1)}</td>
          <td class="muted">${r.matches}</td>
        </tr>`
      )
      .join("");
  }

  async function loadReplay() {
    const res = await fetch("/api/replay");
    const data = await res.json();
    state.replayEvents = data.events || [];
    const scrub = document.getElementById("replayScrubber");
    scrub.max = Math.max(0, state.replayEvents.length - 1);
    scrub.value = scrub.max;
    renderReplayAt(Number(scrub.value));
    scrub.oninput = () => renderReplayAt(Number(scrub.value));
  }

  function renderReplayAt(idx) {
    const evs = state.replayEvents.slice(0, idx + 1);
    document.getElementById("replayCursor").textContent = `${evs.length} / ${state.replayEvents.length}`;
    const el = document.getElementById("replayEvents");
    el.innerHTML = evs
      .slice(-40)
      .reverse()
      .map((e) => `<div class="tape-row"><span class="muted">${e.t}ms</span><span class="amber">${e.k}</span><span>${JSON.stringify(e)}</span></div>`)
      .join("");
  }

  const sel = document.getElementById("scenarioSelect");
  sel.addEventListener("change", () => connectLive(sel.value));
  connectLive(sel.value);
})();
