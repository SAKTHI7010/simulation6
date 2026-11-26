const state = {
  summary: null,
  config: null,
  grind: null,
  sensitivity: null,
  explorerOffset: 0,
  explorerLimit: 50,
  explorerTotal: 0,
  charts: {},
};

function fmt(num, digits = 2) {
  if (num === null || num === undefined || Number.isNaN(Number(num))) return "—";
  return Number(num).toFixed(digits);
}

function destroyChart(id) {
  if (state.charts[id]) {
    state.charts[id].destroy();
    delete state.charts[id];
  }
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`API ${res.status}: ${errText}`);
  }
  return res.json();
}

function readSimPayload() {
  return {
    separator_sharpness: parseFloat(document.getElementById("ctrl-sharpness").value),
    magnetic_flux_density_t: parseFloat(document.getElementById("ctrl-b-field").value),
    field_gradient_t_per_m: parseFloat(document.getElementById("ctrl-grad-b").value),
    water_recovery: parseFloat(document.getElementById("ctrl-water-rec").value),
    entrainment_scale: parseFloat(document.getElementById("ctrl-ent-scale").value),
    liberated_hematite_min: parseFloat(document.getElementById("ctrl-lib-thresh").value),
  };
}

function readFeedPayload() {
  return {
    n_particles: parseInt(document.getElementById("ctrl-n-particles").value, 10),
    seed: parseInt(document.getElementById("ctrl-seed").value, 10),
    target_p80_um: parseFloat(document.getElementById("ctrl-p80").value),
    liberation_degree: parseFloat(document.getElementById("ctrl-lib-degree").value),
  };
}

function renderOverview(summary) {
  const k = summary.kpis;
  const mb = summary.mass_balance;

  document.getElementById("kpi-feed-iron").textContent = `${fmt(k.feed_iron_mass_mg, 2)} mg`;
  document.getElementById("kpi-feed-p80").textContent = `Feed P80: ${fmt(k.feed_p80_um, 1)} µm`;
  document.getElementById("kpi-tail-iron").textContent = `${fmt(k.tailings_iron_mass_mg, 2)} mg`;
  document.getElementById("kpi-loss-pct").textContent = `${fmt(k.total_iron_loss_pct, 2)}%`;
  document.getElementById("kpi-recovery-pct").textContent = `${fmt(k.iron_recovery_pct, 2)}%`;
  document.getElementById("kpi-lib-share").textContent = `Liberated Fe share: ${fmt(k.liberated_iron_share_pct, 1)}%`;

  const maxErr = Math.max(
    Math.abs(mb.overall_mass_closure_error_mg),
    Math.abs(mb.overall_iron_closure_error_mg),
    Math.abs(mb.mechanism_iron_closure_error_mg)
  );
  const closureBadge = document.getElementById("badge-closure");
  closureBadge.textContent = `CLOSURE ERR: ${maxErr.toExponential(1)} mg`;

  const tbody = document.querySelector("#table-mechanisms tbody");
  tbody.innerHTML = "";
  const mechs = summary.mechanisms;
  const order = ["Unliberated", "Misreported", "Entrained"];
  order.forEach((name) => {
    const m = mechs[name];
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${name}</strong></td>
      <td>${m.particle_count}</td>
      <td>${fmt(m.iron_mass_mg, 2)}</td>
      <td>${fmt(m.loss_pct_of_feed, 2)}%</td>
      <td>${fmt(m.share_of_tailings_pct, 2)}%</td>
    `;
    tbody.appendChild(tr);
  });

  // Diagnostic answers to Section 3 questions
  const hotspot = summary.heatmap.top_hotspot;
  const diagList = document.getElementById("diagnostic-list");
  diagList.innerHTML = `
    <li><strong>Feed vs Tailings Fe:</strong> ${fmt(k.feed_iron_mass_mg, 2)} mg enters feed; ${fmt(k.tailings_iron_mass_mg, 2)} mg (${fmt(k.total_iron_loss_pct, 2)}%) reports to tailings.</li>
    <li><strong>Unliberated composites:</strong> ${fmt(mechs.Unliberated.iron_mass_mg, 2)} mg (${fmt(mechs.Unliberated.loss_pct_of_feed, 2)}% of feed Fe, ${fmt(mechs.Unliberated.share_of_tailings_pct, 1)}% of tailings Fe).</li>
    <li><strong>Misreported liberated hematite:</strong> ${fmt(mechs.Misreported.iron_mass_mg, 2)} mg (${fmt(mechs.Misreported.loss_pct_of_feed, 2)}% of feed Fe, ${fmt(mechs.Misreported.share_of_tailings_pct, 1)}% of tailings Fe).</li>
    <li><strong>Fine-particle entrainment (froth tailings):</strong> ${fmt(mechs.Entrained.iron_mass_mg, 2)} mg (${fmt(mechs.Entrained.loss_pct_of_feed, 2)}% of feed Fe, ${fmt(mechs.Entrained.share_of_tailings_pct, 1)}% of tailings Fe).</li>
    <li><strong>Top loss hotspot:</strong> ${hotspot ? `${hotspot.size_bin} × ${hotspot.liberation_class} (${fmt(hotspot.lost_iron_mass_mg, 2)} mg, ${fmt(hotspot.lost_pct_of_tailings_iron, 1)}% of tailings)` : "—"}.</li>
  `;

  // Mechanism bar chart
  destroyChart("mechBar");
  if (window.Chart) {
    state.charts.mechBar = new Chart(document.getElementById("chart-mech-bar"), {
      type: "bar",
      data: {
        labels: order,
        datasets: [
          {
            label: "Iron Mass Lost (mg)",
            data: order.map((n) => mechs[n].iron_mass_mg),
            backgroundColor: ["#d97706", "#dc2626", "#2563eb"],
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false }, title: { display: true, text: "Iron Loss by Mechanism (mg)" } },
      },
    });

    destroyChart("mechDoughnut");
    state.charts.mechDoughnut = new Chart(document.getElementById("chart-mech-doughnut"), {
      type: "doughnut",
      data: {
        labels: order,
        datasets: [
          {
            data: order.map((n) => mechs[n].share_of_tailings_pct),
            backgroundColor: ["#d97706", "#dc2626", "#2563eb"],
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { title: { display: true, text: "Share of Total Tailings Iron (%)" } },
      },
    });
  }
}

function renderHeatmap(summary) {
  const hm = summary.heatmap;
  const maxVal = Math.max(hm.max_cell_iron_mg, 1e-6);
  const hotspot = hm.top_hotspot;
  document.getElementById("heatmap-hotspot").textContent = hotspot
    ? `Top Hotspot: ${hotspot.size_bin} × ${hotspot.liberation_class} (${fmt(hotspot.lost_iron_mass_mg, 2)} mg)`
    : "Hotspot: —";

  const cellMap = {};
  hm.cells.forEach((c) => {
    cellMap[`${c.size_bin}__${c.liberation_class}`] = c;
  });

  let html = `<table class="heatmap-table"><thead><tr><th>Size Bin \\ Liberation Class</th>`;
  hm.liberation_classes.forEach((lib) => {
    html += `<th>${lib}</th>`;
  });
  html += `<th>Size Bin Total</th></tr></thead><tbody>`;

  hm.size_bins.forEach((sb, idx) => {
    html += `<tr><th>${sb}</th>`;
    hm.liberation_classes.forEach((lib) => {
      const cell = cellMap[`${sb}__${lib}`];
      const val = cell ? cell.lost_iron_mass_mg : 0;
      const pctTail = cell ? cell.lost_pct_of_tailings_iron : 0;
      const intensity = Math.min(1.0, val / maxVal);
      const bg = `rgba(220, 38, 38, ${(0.06 + 0.78 * intensity).toFixed(3)})`;
      const fg = intensity > 0.55 ? "#ffffff" : "#182230";
      const title = cell
        ? `Lost: ${fmt(val, 2)} mg | Unlib: ${fmt(cell.mechanisms.Unliberated, 2)} | Misrep: ${fmt(cell.mechanisms.Misreported, 2)} | Entrain: ${fmt(cell.mechanisms.Entrained, 2)}`
        : "";
      html += `<td class="heatmap-cell" style="background:${bg};color:${fg}" title="${title}">
        <span class="cell-main">${fmt(val, 2)} mg</span>
        <span class="cell-sub">${fmt(pctTail, 1)}% of tails</span>
      </td>`;
    });
    const st = hm.size_totals[idx];
    html += `<td><strong>${fmt(st.lost_iron_mass_mg, 2)} mg</strong><br><span class="muted">${fmt(st.share_of_tailings_pct, 1)}%</span></td></tr>`;
  });

  html += `<tr><th>Liberation Total</th>`;
  hm.liberation_totals.forEach((lt) => {
    html += `<td><strong>${fmt(lt.lost_iron_mass_mg, 2)} mg</strong><br><span class="muted">${fmt(lt.share_of_tailings_pct, 1)}%</span></td>`;
  });
  html += `<td><strong>${fmt(summary.kpis.tailings_iron_mass_mg, 2)} mg</strong></td></tr></tbody></table>`;
  document.getElementById("heatmap-container").innerHTML = html;

  if (window.Chart) {
    destroyChart("sizeLoss");
    state.charts.sizeLoss = new Chart(document.getElementById("chart-size-loss"), {
      type: "bar",
      data: {
        labels: hm.size_totals.map((x) => x.size_bin),
        datasets: [{ label: "Lost Fe (mg)", data: hm.size_totals.map((x) => x.lost_iron_mass_mg), backgroundColor: "#1d4ed8" }],
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
    });

    destroyChart("libLoss");
    state.charts.libLoss = new Chart(document.getElementById("chart-lib-loss"), {
      type: "bar",
      data: {
        labels: hm.liberation_totals.map((x) => x.liberation_class),
        datasets: [{ label: "Lost Fe (mg)", data: hm.liberation_totals.map((x) => x.lost_iron_mass_mg), backgroundColor: "#0f766e" }],
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
    });
  }
}

function renderStreams(summary) {
  const conv = summary.stream_convention;
  document.getElementById("stream-convention-note").textContent =
    `${conv.magnetic_separator} | ${conv.reverse_cationic_flotation}`;

  const specs = [
    ["feed", "1. Synthetic Feed", "feed"],
    ["magnetic_concentrate", "2a. Magnetic Concentrate", "conc"],
    ["magnetic_tailings", "2b. Magnetic Tailings", "tail"],
    ["flotation_concentrate", "3a. Final Concentrate (Sink)", "conc"],
    ["flotation_tailings", "3b. Flotation Tailings (Froth)", "tail"],
    ["total_tailings", "4. Combined Final Tailings", "tail"],
  ];

  const container = document.getElementById("flowsheet-cards");
  container.innerHTML = "";
  specs.forEach(([key, title, cls]) => {
    const s = summary.streams[key];
    const card = document.createElement("div");
    card.className = `stream-card ${cls}`;
    card.innerHTML = `
      <h4>${title}</h4>
      <div class="metric-row"><span>Particles</span><strong>${s.particle_count}</strong></div>
      <div class="metric-row"><span>Total Mass</span><strong>${fmt(s.total_mass_mg, 2)} mg</strong></div>
      <div class="metric-row"><span>Iron Mass</span><strong>${fmt(s.iron_mass_mg, 2)} mg</strong></div>
      <div class="metric-row"><span>Hematite Grade</span><strong>${fmt(s.iron_grade_pct, 2)}%</strong></div>
    `;
    container.appendChild(card);
  });

  const mb = summary.mass_balance;
  const rows = [
    ["Stage 1 (Magnetic) Total Mass Closure", mb.stage1_mass_closure_error_mg],
    ["Stage 1 (Magnetic) Iron Mass Closure", mb.stage1_iron_closure_error_mg],
    ["Stage 2 (Flotation) Total Mass Closure", mb.stage2_mass_closure_error_mg],
    ["Stage 2 (Flotation) Iron Mass Closure", mb.stage2_iron_closure_error_mg],
    ["Overall Circuit Mass Closure", mb.overall_mass_closure_error_mg],
    ["Overall Circuit Iron Closure", mb.overall_iron_closure_error_mg],
    ["Tailings Mechanism Attribution Closure", mb.mechanism_iron_closure_error_mg],
  ];
  const tbody = document.querySelector("#table-closure tbody");
  tbody.innerHTML = rows
    .map(([label, err]) => {
      const ok = Math.abs(err) < 1e-6;
      return `<tr><td>${label}</td><td>${Number(err).toExponential(3)}</td><td><span class="badge ${ok ? "badge-ok" : "badge-warn"}">${ok ? "CLOSED" : "CHECK"}</span></td></tr>`;
    })
    .join("");
}

function renderGrindScenario(data) {
  state.grind = data;
  const meta = data.transform_metadata;
  document.getElementById("grind-transform-desc").textContent =
    `${meta.size_transform_description} | Liberation gain strength: ${meta.liberation_gain_strength} (${meta.composite_particles_liberated_count} composites liberated, mass & iron conserved).`;

  const c = data.comparison;
  const rows = [
    ["Feed P80 (µm)", c.feed_p80_um, false],
    ["Liberated Iron Share (%)", c.liberated_iron_share_pct, false],
    ["Unliberated Iron Loss (mg)", c.unliberated_iron_loss_mg, true],
    ["Misreported Iron Loss (mg)", c.misreported_iron_loss_mg, true],
    ["Entrained Iron Loss (mg)", c.entrained_iron_loss_mg, true],
    ["Total Tailings Iron Loss (mg)", c.total_tailings_iron_loss_mg, true],
    ["Total Iron Loss (%)", c.total_iron_loss_pct, true],
    ["Final Iron Recovery (%)", c.iron_recovery_pct, false],
  ];

  const tbody = document.querySelector("#table-grind tbody");
  tbody.innerHTML = rows
    .map(([label, d, lossMetric]) => {
      const cls = lossMetric
        ? d.absolute_change <= 0 ? "delta-neg" : "delta-pos"
        : "";
      const sign = d.absolute_change > 0 ? "+" : "";
      return `<tr>
        <td><strong>${label}</strong></td>
        <td>${fmt(d.baseline, 2)}</td>
        <td>${fmt(d.scenario, 2)}</td>
        <td class="${cls}">${sign}${fmt(d.absolute_change, 2)}</td>
        <td class="${cls}">${sign}${fmt(d.relative_change_pct, 2)}%</td>
      </tr>`;
    })
    .join("");

  if (window.Chart) {
    destroyChart("grindCompare");
    const labels = ["Unliberated", "Misreported", "Entrained", "Total Tailings"];
    const baseVals = [
      c.unliberated_iron_loss_mg.baseline,
      c.misreported_iron_loss_mg.baseline,
      c.entrained_iron_loss_mg.baseline,
      c.total_tailings_iron_loss_mg.baseline,
    ];
    const scenVals = [
      c.unliberated_iron_loss_mg.scenario,
      c.misreported_iron_loss_mg.scenario,
      c.entrained_iron_loss_mg.scenario,
      c.total_tailings_iron_loss_mg.scenario,
    ];
    state.charts.grindCompare = new Chart(document.getElementById("chart-grind-compare"), {
      type: "bar",
      data: {
        labels,
        datasets: [
          { label: "Baseline", data: baseVals, backgroundColor: "#475569" },
          { label: "P80 −20%", data: scenVals, backgroundColor: "#b45309" },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { title: { display: true, text: "Loss Conversion: Baseline vs P80 −20% (mg Fe)" } },
      },
    });
  }
}

function renderSensitivity(data) {
  state.sensitivity = data;
  document.getElementById("sensitivity-status").textContent =
    "Completed sensitivity sweeps across magnetic sharpness, flotation water recovery, and feed liberation degree.";
  if (!window.Chart) return;

  const mkLine = (canvasId, chartKey, title, rows, xLabel) => {
    destroyChart(chartKey);
    state.charts[chartKey] = new Chart(document.getElementById(canvasId), {
      type: "line",
      data: {
        labels: rows.map((r) => r.parameter_value),
        datasets: [
          { label: "Total Loss %", data: rows.map((r) => r.total_iron_loss_pct), borderColor: "#111827", tension: 0.2 },
          { label: "Unliberated %", data: rows.map((r) => r.unliberated_loss_pct), borderColor: "#d97706", tension: 0.2 },
          { label: "Misreported %", data: rows.map((r) => r.misreported_loss_pct), borderColor: "#dc2626", tension: 0.2 },
          { label: "Entrained %", data: rows.map((r) => r.entrained_loss_pct), borderColor: "#2563eb", tension: 0.2 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { title: { display: true, text: title } },
        scales: { x: { title: { display: true, text: xLabel } }, y: { title: { display: true, text: "% Feed Fe" } } },
      },
    });
  };

  mkLine("chart-sens-mag", "sensMag", "Magnetic Sharpness Sweep", data.magnetic_sharpness_sweep, "Sharpness (k)");
  mkLine("chart-sens-ent", "sensEnt", "Water Recovery / Entrainment Sweep", data.entrainment_water_recovery_sweep, "Water Recovery (Rw)");
  mkLine("chart-sens-lib", "sensLib", "Liberation Degree Sweep", data.liberation_degree_sweep, "Liberation Degree");
}

function renderAssumptions(summary, config) {
  const disc = summary.calibration_disclosure;
  const cards = [
    ["Data Origin: Synthetic", disc.synthetic_data_note],
    ["Magnetic Force Balance", disc.magnetic_separator_note],
    ["Reverse Flotation & HZDR Entrainment", disc.flotation_entrainment_note],
    ["Liberation Thresholds", disc.liberation_thresholds_note],
  ];
  document.getElementById("disclosure-cards").innerHTML = cards
    .map(([title, body]) => `<div class="disclosure-card"><h4>${title}</h4><p>${body}</p></div>`)
    .join("");
  document.getElementById("config-json").textContent = JSON.stringify(config, null, 2);
}

async function loadParticles() {
  const params = new URLSearchParams({
    limit: String(state.explorerLimit),
    offset: String(state.explorerOffset),
  });
  const fields = [
    ["min_size", "flt-min-size"],
    ["max_size", "flt-max-size"],
    ["min_hem", "flt-min-hem"],
    ["max_hem", "flt-max-hem"],
    ["liberation_class", "flt-lib"],
    ["loss_mechanism", "flt-mech"],
    ["final_stream", "flt-stream"],
  ];
  fields.forEach(([param, elId]) => {
    const val = document.getElementById(elId).value;
    if (val !== "" && val !== "All") params.set(param, val);
  });

  const data = await apiJson(`/api/particles?${params.toString()}`);
  state.explorerTotal = data.total_matched;
  const start = data.total_matched === 0 ? 0 : data.offset + 1;
  const end = Math.min(data.offset + data.particles.length, data.total_matched);
  document.getElementById("explorer-meta").textContent =
    `Matched ${data.total_matched} particles (${fmt(data.total_matched_iron_mg, 2)} mg iron) • Showing ${start}–${end}`;
  document.getElementById("page-info").textContent =
    `Page ${Math.floor(state.explorerOffset / state.explorerLimit) + 1} of ${Math.max(1, Math.ceil(data.total_matched / state.explorerLimit))}`;

  const tbody = document.querySelector("#table-particles tbody");
  tbody.innerHTML = data.particles
    .map(
      (p) => `<tr>
        <td>${p.particle_id}</td>
        <td>${p.data_origin}</td>
        <td>${p.feed_domain}</td>
        <td>${fmt(p.particle_size_um, 1)}</td>
        <td>${fmt(p.particle_mass_mg, 3)}</td>
        <td>${fmt(p.hematite_fraction, 3)}</td>
        <td>${p.liberation_class}</td>
        <td>${fmt(p.density_kg_m3, 0)}</td>
        <td>${Number(p.magnetic_susceptibility).toExponential(2)}</td>
        <td>${p.final_stream}</td>
        <td><strong>${p.primary_loss_label}</strong></td>
        <td>${p.secondary_diagnostic_flag}</td>
      </tr>`
    )
    .join("");
}

async function runSimulation(withFeed = false) {
  const payload = readSimPayload();
  if (withFeed) payload.feed = readFeedPayload();
  const res = await apiJson("/api/simulate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  state.summary = res.summary;
  state.config = res.config;
  renderOverview(res.summary);
  renderHeatmap(res.summary);
  renderStreams(res.summary);
  renderAssumptions(res.summary, res.config);
  state.explorerOffset = 0;
  await loadParticles();
}

async function runGrind() {
  const payload = {
    ...readSimPayload(),
    p80_reduction_fraction: 0.20,
    size_transform_method: document.getElementById("ctrl-grind-method").value,
    liberation_gain_strength: parseFloat(document.getElementById("ctrl-lib-gain").value),
  };
  const res = await apiJson("/api/scenario/grind", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  renderGrindScenario(res);
}

async function runSensitivity() {
  const res = await apiJson("/api/experiments/sensitivity", { method: "POST" });
  renderSensitivity(res);
}

function setupTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  setupTabs();

  document.getElementById("btn-generate-feed").addEventListener("click", async () => {
    await apiJson("/api/generate-feed", {
      method: "POST",
      body: JSON.stringify(readFeedPayload()),
    });
    await runSimulation(false);
    await runGrind();
  });

  document.getElementById("btn-simulate").addEventListener("click", async () => {
    await runSimulation(false);
    await runGrind();
  });

  document.getElementById("btn-grind").addEventListener("click", async () => {
    await runGrind();
    document.querySelector('[data-tab="grind"]').click();
  });

  document.getElementById("btn-sensitivity").addEventListener("click", async () => {
    await runSensitivity();
    document.querySelector('[data-tab="grind"]').click();
  });

  document.getElementById("btn-filter-particles").addEventListener("click", async () => {
    state.explorerOffset = 0;
    await loadParticles();
  });

  document.getElementById("btn-prev-page").addEventListener("click", async () => {
    state.explorerOffset = Math.max(0, state.explorerOffset - state.explorerLimit);
    await loadParticles();
  });

  document.getElementById("btn-next-page").addEventListener("click", async () => {
    if (state.explorerOffset + state.explorerLimit < state.explorerTotal) {
      state.explorerOffset += state.explorerLimit;
      await loadParticles();
    }
  });

  // Initial load: baseline simulation + grind scenario
  await runSimulation(false);
  await runGrind();
});
