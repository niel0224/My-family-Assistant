/* My Family Assistant - Frontend Controller */
const STATE = {
  filters: null,
  selectedCompareRegions: ["서울특별시", "경기도", "세종특별자치시"],
  lastCompareData: null,
  t2ScoreView: "bar",
  charts: {},
  t1Map: null,
  t1Markers: null,
  t3Map: null,
  t3Markers: null,
};

function fmtNum(v, digits = 0) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  return Number(v).toLocaleString("ko-KR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtMoney(v, digits = 0) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  const num = Number(v);
  const base = `${fmtNum(num, digits)}만원`;
  if (num >= 10000) {
    return `${base} (약 ${(num / 10000).toFixed(1)}억원)`;
  }
  return base;
}

function showAlert(msg) {
  const el = document.getElementById("globalAlert");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
  console.error("[ERROR]", msg);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const json = await res.json();
  if (!res.ok || json.status === "error") {
    throw new Error(json.message || `HTTP ${res.status}`);
  }
  return json.data;
}

function destroyChart(id) {
  if (STATE.charts[id]) {
    STATE.charts[id].destroy();
    delete STATE.charts[id];
  }
}

/* ==================== TAB NAVIGATION ==================== */
function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      console.log("[TAB] Switched to:", target);
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(target).classList.add("active");

      if (target === "tab1" && STATE.t1Map) setTimeout(() => STATE.t1Map.invalidateSize(), 120);
      if (target === "tab3" && STATE.t3Map) setTimeout(() => STATE.t3Map.invalidateSize(), 120);
    });
  });
}

/* ==================== TAB 1: MIGRATION ==================== */
function initTab1Map() {
  STATE.t1Map = L.map("t1Map").setView([36.35, 127.8], 6.5);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap",
    maxZoom: 12,
  }).addTo(STATE.t1Map);
  STATE.t1Markers = L.layerGroup().addTo(STATE.t1Map);
  console.log("[MAP] Tab 1 Leaflet map initialized");
}

function renderTab1Map(regions) {
  if (!STATE.t1Map) initTab1Map();
  STATE.t1Markers.clearLayers();
  regions.forEach((r) => {
    if (r.lat == null || r.lon == null) return;
    const rate = r.net_migration_rate_pct ?? 0;
    const color = rate >= 0 ? "#4a8b71" : "#d9534f";
    const radius = Math.max(8, Math.min(26, 8 + Math.abs(rate) * 14));
    const marker = L.circleMarker([r.lat, r.lon], {
      radius,
      color,
      fillColor: color,
      fillOpacity: 0.65,
      weight: 2,
    });
    marker.bindPopup(
      `<strong>${r.region}</strong><br/>순이동: ${fmtNum(r.net_migration)}명 (${fmtNum(rate, 3)}%)<br/>청년(19~39세): ${fmtNum(r.youth_pop)}명`
    );
    marker.on("click", () => {
      console.log("[MAP] Region clicked:", r.region);
      document.getElementById("t1Region").value = r.region;
      loadMigration();
    });
    marker.addTo(STATE.t1Markers);
  });
}

async function loadMigration() {
  try {
    showAlert(null);
    const year = document.getElementById("t1Year").value;
    const region = document.getElementById("t1Region").value;
    const move_type = document.getElementById("t1MoveType").value;
    const age_band = document.getElementById("t1AgeBand").value;
    const gender = document.getElementById("t1Gender").value;
    console.log("[FILTER] Tab 1 filters:", { year, region, move_type, age_band, gender });

    const data = await apiFetch("/api/migration", {
      method: "POST",
      body: JSON.stringify({ year, region, move_type, age_band, gender }),
    });
    console.log("[MIGRATION] Loaded migration data for", year);

    const k = data.kpi;
    document.getElementById("kpiYouthPop").textContent = `${fmtNum(k.youth_pop)}명`;
    document.getElementById("kpiYouthRatio").textContent = `${k.scope} · 총인구 대비 ${fmtNum(k.youth_ratio_pct, 2)}% (19~34세)`;
    document.getElementById("kpiInfantPop").textContent = `${fmtNum(k.infant_pop)}명`;
    document.getElementById("kpiNewlywed").textContent = k.newlywed_couples != null ? `${fmtNum(k.newlywed_couples)}쌍` : "-";
    document.getElementById("kpiNetMig").textContent = `${k.net_migration > 0 ? "+" : ""}${fmtNum(k.net_migration)}명`;
    document.getElementById("kpiNetRate").textContent = `순이동률: ${fmtNum(k.net_migration_rate_pct, 3)}%`;
    document.getElementById("t1DataNote").textContent = `${data.data_notes.migration_scope} (${data.data_notes.caution})`;
    document.getElementById("t1BarPeriod").textContent = `${year}년 기준`;
    document.getElementById("t1TrendScope").textContent = k.scope;
    document.getElementById("t1BenchYear").textContent = `${year}년 · ${k.scope}`;

    renderTab1Map(data.regions);
    renderTab1Charts(data);
    renderTab1Table(data.regions);
  } catch (err) {
    showAlert(err.message);
  }
}

function renderTab1Charts(data) {
  // 1. Net migration rate bar
  destroyChart("t1NetRate");
  const labels = data.regions.map((r) => r.short_name || r.region);
  const vals = data.regions.map((r) => r.net_migration_rate_pct ?? 0);
  STATE.charts["t1NetRate"] = new Chart(document.getElementById("t1NetRateChart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "순이동률 (%)",
          data: vals,
          backgroundColor: vals.map((v) => (v >= 0 ? "#4a8b71" : "#d9534f")),
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { title: { display: true, text: "순이동률 (%)" } } },
    },
  });

  // 2. Trend line chart
  destroyChart("t1Trend");
  const tr = data.trend;
  const netKey = data.age_band === "all_pop" ? "net_migration" : "youth_19_34_net_migration";
  STATE.charts["t1Trend"] = new Chart(document.getElementById("t1TrendChart"), {
    type: "line",
    data: {
      labels: tr.map((d) => d.year),
      datasets: [
        {
          label: "청년인구 19~34세 (만명)",
          data: tr.map((d) => (d.youth_19_34_pop ? +(d.youth_19_34_pop / 10000).toFixed(1) : null)),
          borderColor: "#1b365d",
          tension: 0.25,
          yAxisID: "y",
        },
        {
          label: "순이동 (천명)",
          data: tr.map((d) => (d[netKey] != null ? +(d[netKey] / 1000).toFixed(1) : null)),
          borderColor: "#4a8b71",
          backgroundColor: "rgba(74,139,113,0.15)",
          fill: true,
          tension: 0.25,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { type: "linear", position: "left", title: { display: true, text: "청년인구 (만명)" } },
        y1: { type: "linear", position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "순이동 (천명)" } },
      },
    },
  });

  // 3. Youth 20~34 age-band & gender net migration chart
  destroyChart("t1IncomeChild");
  const ag = data.age_gender_breakdown || [];
  const ageGroups = ["20~24세", "25~29세", "30~34세"];
  const maleVals = ageGroups.map((g) => (ag.find((x) => x.age_group === g && x.gender === "남자") || {}).net_migration ?? 0);
  const femaleVals = ageGroups.map((g) => (ag.find((x) => x.age_group === g && x.gender === "여자") || {}).net_migration ?? 0);
  STATE.charts["t1IncomeChild"] = new Chart(document.getElementById("t1IncomeChildChart"), {
    type: "bar",
    data: {
      labels: ageGroups,
      datasets: [
        { label: "남자 순이동 (명)", data: maleVals, backgroundColor: "#2b5c8f", borderRadius: 4 },
        { label: "여자 순이동 (명)", data: femaleVals, backgroundColor: "#4a8b71", borderRadius: 4 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { title: { display: true, text: "순이동 (명)" } } },
    },
  });
  console.log("[CHART] Tab 1 charts rendered");
}

function renderTab1Table(regions) {
  const tbody = document.querySelector("#t1Table tbody");
  tbody.innerHTML = regions
    .map((r) => {
      const cls = (r.net_migration ?? 0) >= 0 ? "pos-val" : "neg-val";
      return `<tr>
        <td>${r.region}</td>
        <td>${fmtNum(r.total_pop)}</td>
        <td>${fmtNum(r.youth_pop)}</td>
        <td>${fmtNum(r.youth_ratio_pct, 2)}%</td>
        <td>${fmtNum(r.infant_pop)}</td>
        <td>${fmtNum(r.newlywed_couples)}</td>
        <td>${fmtNum(r.in_migration)}</td>
        <td>${fmtNum(r.out_migration)}</td>
        <td class="${cls}">${r.net_migration > 0 ? "+" : ""}${fmtNum(r.net_migration)}</td>
        <td class="${cls}">${fmtNum(r.net_migration_rate_pct, 3)}%</td>
      </tr>`;
    })
    .join("");
}

/* ==================== TAB 2: COMPARE ==================== */
function initTab2Chips(regions) {
  const container = document.getElementById("t2RegionChips");
  container.innerHTML = "";
  regions.forEach((reg) => {
    const chip = document.createElement("span");
    chip.className = "region-chip" + (STATE.selectedCompareRegions.includes(reg) ? " selected" : "");
    chip.textContent = reg;
    chip.addEventListener("click", () => {
      if (STATE.selectedCompareRegions.includes(reg)) {
        STATE.selectedCompareRegions = STATE.selectedCompareRegions.filter((x) => x !== reg);
      } else {
        if (STATE.selectedCompareRegions.length >= 5) {
          showAlert("비교 지역은 최대 5개까지 선택할 수 있습니다.");
          return;
        }
        STATE.selectedCompareRegions.push(reg);
      }
      showAlert(null);
      initTab2Chips(regions);
    });
    container.appendChild(chip);
  });
}

async function loadCompare() {
  try {
    showAlert(null);
    const year = document.getElementById("t2Year").value;
    console.log("[COMPARE] Comparing regions:", STATE.selectedCompareRegions, year);
    const data = await apiFetch("/api/region/compare", {
      method: "POST",
      body: JSON.stringify({ regions: STATE.selectedCompareRegions, year }),
    });

    // Domain badges
    const statusEl = document.getElementById("t2DomainStatus");
    const activeBadges = Object.values(data.domain_labels)
      .map((lbl) => `<span class="badge-active">활성: ${lbl}</span>`)
      .join("");
    const disabledBadges = data.unavailable_domains
      .map((d) => `<span class="badge-disabled">데이터 미제공: ${d.label}</span>`)
      .join("");
    statusEl.innerHTML = activeBadges + disabledBadges;

    const t2Note = document.getElementById("t2YearNote");
    if (Number(year) < 2024) {
      t2Note.textContent = "※ 교육·생활·안전 데이터는 2024년 이후만 제공됩니다.";
      t2Note.classList.remove("hidden");
    } else {
      t2Note.classList.add("hidden");
    }

    STATE.lastCompareData = data;
    renderTab2Charts(data);
    renderTab2Summaries(data.regions);
    renderTab2Table(data.regions);
  } catch (err) {
    showAlert(err.message);
  }
}

function renderTab2ScoreChart(data) {
  const palette = ["#1b365d", "#4a8b71", "#2b5c8f", "#e69d35", "#d9534f"];
  const domainKeys = ["housing", "economy", "childcare", "education", "medical", "living", "safety"];
  const domainNames = ["주거·자산", "경제·소득", "육아·보육", "교육", "의료", "생활", "안전"];
  destroyChart("t2Radar");

  if (STATE.t2ScoreView === "radar") {
    STATE.charts["t2Radar"] = new Chart(document.getElementById("t2RadarChart"), {
      type: "radar",
      data: {
        labels: domainNames,
        datasets: data.regions.map((r, i) => ({
          label: r.short_name || r.region,
          data: domainKeys.map((k) => r.domain_scores[k] ?? 0),
          borderColor: palette[i % palette.length],
          backgroundColor: palette[i % palette.length] + "28",
          borderWidth: 2.5,
          pointRadius: 4,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { r: { min: 0, max: 100, ticks: { stepSize: 20 } } },
      },
    });
  } else {
    const scoreLabelPlugin = {
      id: "scoreLabelPlugin",
      afterDatasetsDraw(chart) {
        const { ctx } = chart;
        ctx.save();
        ctx.font = "600 11px Pretendard, Malgun Gothic, sans-serif";
        ctx.textBaseline = "middle";
        chart.data.datasets.forEach((ds, dsIdx) => {
          const meta = chart.getDatasetMeta(dsIdx);
          if (meta.hidden) return;
          meta.data.forEach((bar, idx) => {
            const val = Number(ds.data[idx] ?? 0);
            ctx.fillStyle = val === 0 ? "#d63333" : "#334155";
            ctx.fillText(`${val.toFixed(1)}점`, bar.x + 5, bar.y);
          });
        });
        ctx.restore();
      },
    };

    STATE.charts["t2Radar"] = new Chart(document.getElementById("t2RadarChart"), {
      type: "bar",
      data: {
        labels: domainNames,
        datasets: data.regions.map((r, i) => ({
          label: r.short_name || r.region,
          data: domainKeys.map((k) => r.domain_scores[k] ?? 0),
          backgroundColor: palette[i % palette.length],
          borderRadius: 4,
          minBarLength: 3,
        })),
      },
      plugins: [scoreLabelPlugin],
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", axis: "y", intersect: false },
        layout: { padding: { right: 42 } },
        scales: {
          x: { min: 0, max: 100, title: { display: true, text: "정규화 점수 (0~100점)" } },
        },
        plugins: {
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.raw).toFixed(2)}점`,
              afterLabel: (ctx) => {
                const val = Number(ctx.raw ?? 0);
                if (val > 0) return "";
                const dk = domainKeys[ctx.dataIndex];
                if (dk === "housing") return "  └ 매매·전세·월세 전국 최고가 & 소유율·3억이하 비율 최저로 0.00점";
                if (dk === "living") return "  └ 인구 대비 공원 면적·도서관 열람석 수 전국 최저로 0.00점";
                return "  └ 해당 분야 지표가 17개 시도 중 최하위로 0.00점";
              },
            },
          },
        },
      },
    });
  }
}

function renderTab2Charts(data) {
  const palette = ["#1b365d", "#4a8b71", "#2b5c8f", "#e69d35", "#d9534f"];
  renderTab2ScoreChart(data);

  destroyChart("t2Bar");
  STATE.charts["t2Bar"] = new Chart(document.getElementById("t2BarChart"), {
    type: "bar",
    data: {
      labels: data.regions.map((r) => r.short_name || r.region),
      datasets: [
        {
          label: "소득 중앙값 (백만원)",
          data: data.regions.map((r) => (r.metrics.income_median_manwon ? +(r.metrics.income_median_manwon / 100).toFixed(1) : null)),
          backgroundColor: "#1b365d",
        },
        {
          label: "주택 소유율 (%)",
          data: data.regions.map((r) => r.metrics.homeownership_rate_pct),
          backgroundColor: "#4a8b71",
        },
        {
          label: "맞벌이 비율 (%)",
          data: data.regions.map((r) => r.metrics.dual_income_ratio_pct),
          backgroundColor: "#2b5c8f",
        },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
}

function renderTab2Summaries(regions) {
  const el = document.getElementById("t2SummaryCards");
  el.innerHTML = regions
    .map(
      (r) => `<div class="summary-box">
        <h4>${r.region}</h4>
        <strong>강점 (상위권 지표)</strong>
        <ul>${r.strengths.length ? r.strengths.map((s) => `<li>${s}</li>`).join("") : "<li>특이 상위 지표 없음</li>"}</ul>
        <strong>약점 (하위권 지표)</strong>
        <ul>${r.weaknesses.length ? r.weaknesses.map((w) => `<li>${w}</li>`).join("") : "<li>특이 하위 지표 없음</li>"}</ul>
      </div>`
    )
    .join("");
}

function renderTab2Table(regions) {
  const thead = document.querySelector("#t2CompareTable thead");
  const tbody = document.querySelector("#t2CompareTable tbody");
  thead.innerHTML = `<tr><th>지표</th>${regions.map((r) => `<th>${r.region}</th>`).join("")}</tr>`;
  const rows = [
    ["아파트 평균 매매가 (만원)", "apt_sale_manwon", 0],
    ["아파트 평균 전세가 (만원)", "apt_jeonse_manwon", 0],
    ["아파트 평균 월세가 (만원)", "apt_rent_manwon", 1],
    ["주택종합 평균 매매가 (만원)", "housing_all_sale_manwon", 0],
    ["주택종합 평균 전세가 (만원)", "housing_all_jeonse_manwon", 0],
    ["신혼부부 소득 중앙값 (만원)", "income_median_manwon", 0],
    ["맞벌이 비율 (%)", "dual_income_ratio_pct", 1],
    ["신혼부부 주택 소유율 (%)", "homeownership_rate_pct", 1],
    ["3억원 이하 주택자산 비율 (%)", "asset_share_under_300m_pct", 2],
    ["영유아 천명당 어린이집 수 (개소)", "daycare_per_1000_infants", 2],
    ["평균 출생아 수 (명)", "avg_children", 2],
    ["초등 학급당 학생 수 (명)", "elementary_students_per_class", 2],
    ["인구 10만명당 공공도서관 (개)", "libraries_per_100k", 2],
    ["인구 천명당 의사 수 (명)", "doctors_per_1000", 2],
    ["아동 만명당 소아청소년과 (개소)", "pediatrics_per_10k_children", 2],
    ["종합병원 수 (개소)", "general_hospitals", 0],
    ["인구 10만명당 종합병원 (개소)", "general_hospitals_per_100k", 2],
    ["인구 만명당 병·의원 수 (개소)", "total_medical_per_10k", 2],
    ["인구 천명당 도시공원 면적 (천㎡)", "park_area_per_1000", 1],
    ["인구 만명당 교통사고 (건)", "traffic_accidents_per_10k", 1],
    ["아동 만명당 어린이 교통사고 (건)", "child_traffic_accidents_per_10k", 2],
    ["청년(19~34세) 순이동률 (%)", "youth_19_34_net_rate_pct", 3],
  ];
  tbody.innerHTML = rows
    .map(([label, key, d]) => `<tr><td>${label}</td>${regions.map((r) => `<td>${fmtNum(r.metrics[key], d)}</td>`).join("")}</tr>`)
    .join("");
}

async function loadCorrelation() {
  try {
    const x_col = document.getElementById("corrX").value;
    const y_col = document.getElementById("corrY").value;
    const year = document.getElementById("t2Year").value;
    const data = await apiFetch("/api/correlation", {
      method: "POST",
      body: JSON.stringify({ x_col, y_col, year }),
    });
    const absR = Math.abs(data.pearson_r ?? 0);
    const strengthTxt = absR >= 0.7 ? "뚜렷한 상관관계" : (absR >= 0.4 ? "중간 정도의 상관관계" : "약한 상관관계");
    const dirTxt = (data.pearson_r ?? 0) >= 0 ? "함께 높아지는 경향(양의 관계)" : "반대로 움직이는 경향(음의 관계)";
    document.getElementById("corrStatsBox").innerHTML = `
      <div><strong>표본:</strong> ${data.geo_unit} (n=${data.n}, ${data.year}년)</div>
      <div style="margin-top:6px;"><strong>Pearson r:</strong> ${fmtNum(data.pearson_r, 3)} (p=${fmtNum(data.pearson_p, 4)})</div>
      <div><strong>Spearman ρ:</strong> ${fmtNum(data.spearman_rho, 3)} (p=${fmtNum(data.spearman_p, 4)})</div>
      <div style="margin-top:6px;color:#0066cc;font-weight:600;">해석: ${strengthTxt} · ${dirTxt}</div>
      <p style="margin:6px 0 0; font-size:12px; color:#6b7280;">※ ${data.disclaimer}</p>
    `;
    destroyChart("t2Corr");
    STATE.charts["t2Corr"] = new Chart(document.getElementById("t2CorrChart"), {
      type: "scatter",
      data: {
        datasets: [
          {
            label: "17개 시도",
            data: data.points.map((p) => ({ x: p[x_col], y: p[y_col], label: p.short_name })),
            backgroundColor: "#2b5c8f",
            pointRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.raw.label}: (${fmtNum(ctx.raw.x, 2)}, ${fmtNum(ctx.raw.y, 2)})`,
            },
          },
        },
      },
    });
  } catch (err) {
    showAlert(err.message);
  }
}

/* ==================== TAB 3: RECOMMEND ==================== */
function getWeightsFromSliders() {
  return {
    housing: Number(document.getElementById("w_housing").value || 0),
    economy: Number(document.getElementById("w_economy").value || 0),
    childcare: Number(document.getElementById("w_childcare").value || 0),
    education: Number(document.getElementById("w_education").value || 0),
    medical: Number(document.getElementById("w_medical").value || 0),
    living: Number(document.getElementById("w_living").value || 0),
    safety: Number(document.getElementById("w_safety").value || 0),
  };
}

function updateWeightLabels() {
  const w = getWeightsFromSliders();
  const sum = Object.values(w).reduce((a, b) => a + b, 0);
  Object.keys(w).forEach((k) => {
    const pct = sum > 0 ? ((w[k] / sum) * 100).toFixed(1) : "0.0";
    const el = document.getElementById(`lblW_${k}`);
    if (el) el.textContent = `${pct}% (입력 ${w[k]})`;
  });
  const badge = document.getElementById("weightSumBadge");
  if (sum <= 0) {
    badge.textContent = "모두 0 (실행 불가)";
    badge.style.background = "#fee2e2";
    badge.style.color = "#991b1b";
  } else {
    badge.textContent = "정규화 합계 100%";
    badge.style.background = "";
    badge.style.color = "";
  }
}

function readNumInput(id, fallbackVal, useFallbackOnEmpty = false) {
  const raw = document.getElementById(id).value.trim();
  if (raw === "") return useFallbackOnEmpty ? fallbackVal : 0;
  return Number(raw);
}

function getRecommendPayload(usePlaceholderDefaults = false) {
  return {
    year: document.getElementById("recYear").value,
    monthly_income_manwon: readNumInput("recIncome", 550, usePlaceholderDefaults),
    own_funds_manwon: readNumInput("recOwnFunds", 12000, usePlaceholderDefaults),
    max_loan_manwon: readNumInput("recMaxLoan", 18000, usePlaceholderDefaults),
    loan_rate_pct: readNumInput("recLoanRate", 4.0, true),
    housing_type: document.getElementById("recHousingType").value,
    housing_unit_type: document.getElementById("recHousingUnit").value,
    max_budget_manwon: readNumInput("recMaxBudget", 30000, usePlaceholderDefaults),
    monthly_rent_manwon: readNumInput("recMonthlyRent", 0, true),
    target_burden_pct: readNumInput("recTargetBurden", 30, true),
    weights: getWeightsFromSliders(),
  };
}

function renderTab3Map(top5) {
  if (!STATE.t3Map) {
    STATE.t3Map = L.map("t3Map").setView([36.35, 127.8], 6.3);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "&copy; OpenStreetMap" }).addTo(STATE.t3Map);
    STATE.t3Markers = L.layerGroup().addTo(STATE.t3Map);
  }
  STATE.t3Markers.clearLayers();
  top5.forEach((r) => {
    if (r.lat == null || r.lon == null) return;
    L.circleMarker([r.lat, r.lon], {
      radius: 14 - r.rank,
      color: r.rank === 1 ? "#4a8b71" : "#1b365d",
      fillColor: r.rank === 1 ? "#4a8b71" : "#2b5c8f",
      fillOpacity: 0.75,
      weight: 2,
    })
      .bindPopup(`<strong>${r.rank}위 ${r.region}</strong><br/>종합 적합도: ${r.total_score}점`)
      .addTo(STATE.t3Markers);
  });
}

async function runRecommendation(usePlaceholderDefaults = false) {
  try {
    showAlert(null);
    const payload = getRecommendPayload(usePlaceholderDefaults);
    const t3Note = document.getElementById("t3YearNote");
    if (Number(payload.year) < 2024) {
      t3Note.textContent = "※ 교육·생활·안전 데이터는 2024년 이후만 제공됩니다.";
      t3Note.classList.remove("hidden");
    } else {
      t3Note.classList.add("hidden");
    }
    console.log("[RECOMMEND] Running recommendation with weights:", payload.weights);
    const data = await apiFetch("/api/region/recommend", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    const bEl = document.getElementById("recBudgetBanner");
    bEl.innerHTML = `
      <strong>예산 분석 (${data.housing_type}):</strong>
      유효 가용 예산 <strong>${fmtMoney(data.effective_budget_manwon)}</strong> |
      예상 월 주거비(이자+월세) <strong>${fmtNum(data.est_monthly_cost_manwon, 1)}만원</strong> |
      월 소득 대비 주거비 부담률 <strong>${fmtNum(data.housing_burden_pct, 1)}%</strong>
      (목표 ${data.target_burden_pct}%)<br/>
      <span style="font-size:12px;color:#4b5563;">${data.note}</span>
    `;

    const w = data.normalized_weights_pct;
    document.getElementById("recWeightSummary").textContent = `주거 ${w.housing}% · 경제 ${w.economy}% · 육아 ${w.childcare}% · 교육 ${w.education}% · 의료 ${w.medical}% · 생활 ${w.living}% · 안전 ${w.safety}%`;

    document.getElementById("t3Top5Cards").innerHTML = data.top5
      .map(
        (r) => `<div class="top-card ${r.rank === 1 ? "rank-1" : ""}">
          <span class="rank-badge">${r.rank}위</span>
          <div class="score-big">${r.region} <small>${r.total_score}점</small></div>
          <div style="font-size:12px;">평균가: <strong>${fmtMoney(r.region_avg_price_manwon, r.region_avg_price_manwon < 500 ? 1 : 0)}</strong> (${r.budget_met ? "예산 충족" : "예산 초과"})</div>
          <div style="font-size:11.5px;color:#6b7280;">예상 부담률: ${fmtNum(r.housing_burden_pct, 1)}% · 충족률: ${r.data_completeness_pct}%</div>
          <ul>${r.strengths.slice(0, 2).map((s) => `<li>${s}</li>`).join("")}</ul>
        </div>`
      )
      .join("");

    destroyChart("t3Stacked");
    STATE.charts["t3Stacked"] = new Chart(document.getElementById("t3StackedChart"), {
      type: "bar",
      data: {
        labels: data.top5.map((r) => `${r.rank}위 ${r.short_name}`),
        datasets: [
          { label: "주거·자산", data: data.top5.map((r) => r.weighted_contributions.housing), backgroundColor: "#1b365d" },
          { label: "경제·소득", data: data.top5.map((r) => r.weighted_contributions.economy), backgroundColor: "#2b5c8f" },
          { label: "육아·보육", data: data.top5.map((r) => r.weighted_contributions.childcare), backgroundColor: "#4a8b71" },
          { label: "교육", data: data.top5.map((r) => r.weighted_contributions.education), backgroundColor: "#63a375" },
          { label: "의료", data: data.top5.map((r) => r.weighted_contributions.medical), backgroundColor: "#e69d35" },
          { label: "생활", data: data.top5.map((r) => r.weighted_contributions.living), backgroundColor: "#8b6bb1" },
          { label: "안전", data: data.top5.map((r) => r.weighted_contributions.safety), backgroundColor: "#d9534f" },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { x: { stacked: true }, y: { stacked: true, max: 100, title: { display: true, text: "점" } } },
      },
    });

    renderTab3Map(data.top5);

    document.querySelector("#t3AllTable tbody").innerHTML = data.all_regions
      .map(
        (r) => `<tr>
          <td>${r.rank}</td><td>${r.region}</td><td><strong>${r.total_score}</strong></td>
          <td>${r.budget_met ? '<span class="pos-val">충족</span>' : '<span class="neg-val">미충족</span>'}</td>
          <td>${fmtNum(r.region_avg_price_manwon, r.region_avg_price_manwon < 500 ? 1 : 0)}만원</td>
          <td>${fmtNum(r.housing_burden_pct, 1)}%</td>
          <td>${r.domain_scores.housing}</td><td>${r.domain_scores.economy}</td>
          <td>${r.domain_scores.childcare}</td><td>${r.domain_scores.education}</td>
          <td>${r.domain_scores.medical}</td><td>${r.domain_scores.living}</td><td>${r.domain_scores.safety}</td>
        </tr>`
      )
      .join("");
    await runSensitivity(usePlaceholderDefaults);
  } catch (err) {
    showAlert(err.message);
  }
}

async function runSensitivity(usePlaceholderDefaults = false) {
  try {
    const payload = getRecommendPayload(usePlaceholderDefaults);
    payload.target_domain = document.getElementById("sensDomain").value;
    const data = await apiFetch("/api/sensitivity", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    document.getElementById("t3SensitivityBox").innerHTML = data.scenarios
      .map(
        (s) => `<div class="sens-card">
          <strong>${s.scenario}</strong>
          <div style="font-size:11px;color:#6b7280;margin-bottom:4px;">(${data.target_label} 비중 ${s.weights_pct[data.target_domain]}%)</div>
          <ol style="margin:0;padding-left:18px;">${s.top5.map((t) => `<li>${t.region} (${t.score}점)</li>`).join("")}</ol>
        </div>`
      )
      .join("");
  } catch (err) {
    showAlert(err.message);
  }
}

/* ==================== BOOTSTRAP ==================== */
async function bootstrap() {
  console.log("[PAGE] Initializing My Family Assistant...");
  initTabs();
  try {
    const filters = await apiFetch("/api/filters");
    STATE.filters = filters;
    console.log("[DATA] Filters loaded:", filters);

    // Populate year selects
    ["t1Year", "t2Year", "recYear"].forEach((id) => {
      const sel = document.getElementById(id);
      const yrs = id === "t1Year" ? filters.all_years : filters.years;
      sel.innerHTML = yrs.map((y) => `<option value="${y}" ${y === filters.default_year ? "selected" : ""}>${y}년</option>`).join("");
    });

    // Populate region, ageBand, gender selects in Tab 1
    const t1Reg = document.getElementById("t1Region");
    filters.regions.forEach((r) => {
      t1Reg.innerHTML += `<option value="${r}">${r}</option>`;
    });
    const t1Age = document.getElementById("t1AgeBand");
    (filters.age_bands || []).forEach((a) => {
      t1Age.innerHTML += `<option value="${a.value}">${a.label}</option>`;
    });
    const t1Gen = document.getElementById("t1Gender");
    (filters.genders || ["계", "남자", "여자"]).forEach((g) => {
      t1Gen.innerHTML += `<option value="${g}">${g}</option>`;
    });

    // Populate correlation selects
    const corrX = document.getElementById("corrX");
    const corrY = document.getElementById("corrY");
    filters.correlation_indicators.forEach((ind, idx) => {
      corrX.innerHTML += `<option value="${ind.col}" ${idx === 0 ? "selected" : ""}>${ind.label}</option>`;
      corrY.innerHTML += `<option value="${ind.col}" ${ind.col === "net_migration_rate_pct" ? "selected" : ""}>${ind.label}</option>`;
    });

    // Populate presets in Tab 3
    const presetBox = document.getElementById("presetButtons");
    Object.entries(filters.presets).forEach(([key, p]) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.textContent = p.label.replace(" (예시 프리셋)", "");
      btn.addEventListener("click", () => {
        console.log("[WEIGHT] Applied preset:", key);
        Object.entries(p.weights).forEach(([dk, dv]) => {
          document.getElementById(`w_${dk}`).value = dv;
        });
        updateWeightLabels();
        runRecommendation(true);
      });
      presetBox.appendChild(btn);
    });

    document.querySelectorAll(".weight-slider").forEach((sl) => {
      sl.addEventListener("input", updateWeightLabels);
    });
    updateWeightLabels();

    initTab2Chips(filters.regions);

    document.getElementById("t1ApplyBtn").addEventListener("click", loadMigration);
    document.getElementById("t2CompareBtn").addEventListener("click", loadCompare);
    document.getElementById("t2BtnBar").addEventListener("click", () => {
      STATE.t2ScoreView = "bar";
      document.getElementById("t2BtnBar").classList.add("active");
      document.getElementById("t2BtnRadar").classList.remove("active");
      if (STATE.lastCompareData) renderTab2ScoreChart(STATE.lastCompareData);
    });
    document.getElementById("t2BtnRadar").addEventListener("click", () => {
      STATE.t2ScoreView = "radar";
      document.getElementById("t2BtnRadar").classList.add("active");
      document.getElementById("t2BtnBar").classList.remove("active");
      if (STATE.lastCompareData) renderTab2ScoreChart(STATE.lastCompareData);
    });
    document.getElementById("corrBtn").addEventListener("click", loadCorrelation);
    document.getElementById("recRunBtn").addEventListener("click", () => runRecommendation(false));
    document.getElementById("sensBtn").addEventListener("click", () => runSensitivity(true));

    await loadMigration();
    await loadCompare();
    await loadCorrelation();
    await runRecommendation(true);
  } catch (err) {
    showAlert("초기 데이터 로딩 중 오류가 발생했습니다: " + err.message);
  }
}

document.addEventListener("DOMContentLoaded", bootstrap);
