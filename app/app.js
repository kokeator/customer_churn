(() => {
  "use strict";

  // ── Estado global ──
  const state = {
    activeView: "overview",
    overview: null,
    modelMetrics: null,
    hypotheses: null,
    portfolioCache: null,
    scatterFilter: "Todos",
    activeSegment: "contract",
    currentCustomer: null,
    currentCustomerId: "Perfil personalizado",
    batchResults: [],
    batchCsvContent: "",
    batchTierFilter: "Todos",
    batchSearch: "",
    batchSortKey: "churn_probability",
    batchSortDir: "desc",
    roiTimer: null,
    simTimer: null,
    gaugePrevPct: 0,
  };

  const VIEW_META = {
    overview: {
      title: "Resumen Ejecutivo",
      lead: "Panorama de riesgo, segmentos críticos y capacidad de captura del modelo sobre clientes holdout no vistos en entrenamiento.",
    },
    simulator: {
      title: "Simulador Individual",
      lead: "Predicción calibrada de riesgo de abandono, descomposición aditiva Shapley por variable y simulación interactiva de palancas de retención.",
    },
    batch: {
      title: "Evaluación Batch (CSV)",
      lead: "Puntúa carteras completas de clientes desde un archivo CSV o ejecuta la demostración instantánea con 500 clientes reales del holdout.",
    },
    models: {
      title: "Modelos e Hipótesis",
      lead: "Comparativa de validación cruzada 5-fold, calibración probabilística, curvas diagnósticas y contraste estadístico de las 5 hipótesis del EDA.",
    },
    roi: {
      title: "Umbral de Decisión y ROI",
      lead: "Simula impacto financiero neto, retorno de inversión y matriz de confusión según tus supuestos operativos de campaña.",
    },
  };

  const PRESETS = {
    high_risk: {
      gender: "Female",
      SeniorCitizen: "0",
      Partner: "No",
      Dependents: "No",
      tenure: 4,
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "Fiber optic",
      OnlineSecurity: "No",
      OnlineBackup: "No",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "Yes",
      StreamingMovies: "Yes",
      Contract: "Month-to-month",
      PaperlessBilling: "Yes",
      PaymentMethod: "Electronic check",
      MonthlyCharges: 94.5,
      TotalCharges: 378.0,
      label: "Perfil · Fibra mensual alto riesgo",
    },
    new_dsl: {
      gender: "Male",
      SeniorCitizen: "0",
      Partner: "No",
      Dependents: "No",
      tenure: 2,
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "DSL",
      OnlineSecurity: "No",
      OnlineBackup: "No",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "No",
      StreamingMovies: "No",
      Contract: "Month-to-month",
      PaperlessBilling: "Yes",
      PaymentMethod: "Mailed check",
      MonthlyCharges: 46.0,
      TotalCharges: 92.0,
      label: "Perfil · Nuevo cliente DSL",
    },
    mid_annual: {
      gender: "Female",
      SeniorCitizen: "1",
      Partner: "Yes",
      Dependents: "No",
      tenure: 22,
      PhoneService: "Yes",
      MultipleLines: "Yes",
      InternetService: "Fiber optic",
      OnlineSecurity: "No",
      OnlineBackup: "Yes",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "Yes",
      StreamingMovies: "No",
      Contract: "One year",
      PaperlessBilling: "Yes",
      PaymentMethod: "Electronic check",
      MonthlyCharges: 89.0,
      TotalCharges: 1958.0,
      label: "Perfil · Anual riesgo medio",
    },
    loyal_two_year: {
      gender: "Male",
      SeniorCitizen: "0",
      Partner: "Yes",
      Dependents: "Yes",
      tenure: 64,
      PhoneService: "Yes",
      MultipleLines: "Yes",
      InternetService: "DSL",
      OnlineSecurity: "Yes",
      OnlineBackup: "Yes",
      DeviceProtection: "Yes",
      TechSupport: "Yes",
      StreamingTV: "No",
      StreamingMovies: "Yes",
      Contract: "Two year",
      PaperlessBilling: "No",
      PaymentMethod: "Bank transfer (automatic)",
      MonthlyCharges: 76.5,
      TotalCharges: 4896.0,
      label: "Perfil · Bienal protegido",
    },
  };

  const CONTRACT_ES = {
    "Month-to-month": "Mensual",
    "One year": "Anual",
    "Two year": "Bienal",
  };
  const INTERNET_ES = {
    "Fiber optic": "Fibra óptica",
    DSL: "DSL",
    No: "Sin internet",
  };
  const PAYMENT_ES = {
    "Electronic check": "Cheque electrónico",
    "Mailed check": "Cheque postal",
    "Bank transfer (automatic)": "Transferencia auto.",
    "Credit card (automatic)": "Tarjeta auto.",
  };

  // ── Utilidades ──
  const $ = (id) => document.getElementById(id);
  const esc = (v) =>
    String(v ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  const fmtMoney = (n, decimals = 0) =>
    "$" + Number(n || 0).toLocaleString("es-ES", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  const fmtPct = (n, decimals = 1) => Number(n || 0).toFixed(decimals) + "%";
  const fmtNum = (n, decimals = 3) => Number(n || 0).toFixed(decimals);

  function showToast(msg) {
    const el = $("global-toast");
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => {
      el.hidden = true;
    }, 3200);
  }

  function showTooltip(event, html) {
    const tt = $("chart-tooltip");
    tt.innerHTML = html;
    tt.hidden = false;
    const x = Math.min(window.innerWidth - 260, event.clientX + 14);
    const y = Math.max(10, event.clientY - 12);
    tt.style.left = x + "px";
    tt.style.top = y + "px";
  }

  function hideTooltip() {
    $("chart-tooltip").hidden = true;
  }

  async function apiGet(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Error ${res.status} en ${url}`);
    return res.json();
  }

  async function apiPostJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      let detail = `Error ${res.status}`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch {}
      throw new Error(detail);
    }
    return res.json();
  }

  // ── Navegación ──
  function switchView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.hidden = sec.id !== `view-${viewName}`;
    });
    const meta = VIEW_META[viewName] || VIEW_META.overview;
    $("page-heading").textContent = meta.title;
    $("page-lead").textContent = meta.lead;

    if (viewName === "models" && !state.modelMetrics) {
      loadModelsView();
    } else if (viewName === "roi") {
      runRoiSimulation();
    } else if (viewName === "simulator" && !state.currentCustomer) {
      applyPreset("high_risk");
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ══════════════════════════════════════════════════════════════════════
  // VISTA 1: RESUMEN EJECUTIVO
  // ══════════════════════════════════════════════════════════════════════
  async function loadOverview() {
    const data = await apiGet("/api/overview");
    state.overview = data;

    $("header-champion-name").textContent = data.champion_model;
    $("kpi-base-churn").textContent = fmtPct(data.dataset.baseline_churn_rate_pct, 1);
    $("kpi-total-records").textContent = `${data.dataset.total_records.toLocaleString("es-ES")} clientes IBM Telco`;
    $("kpi-test-records").textContent = data.dataset.test_records.toLocaleString("es-ES");
    $("kpi-high-risk-count").textContent = `${data.dataset.risk_tier_counts.Alto} en riesgo alto (≥50%)`;
    $("kpi-revenue-risk").textContent = fmtMoney(data.dataset.test_monthly_revenue_at_risk, 0);
    $("kpi-revenue-total").textContent = `sobre ${fmtMoney(data.dataset.test_monthly_revenue_total, 0)} / mes`;
    $("kpi-top20-capture").textContent = fmtPct(data.headline_metrics.top_20_capture_pct, 1);
    $("kpi-roc-ap").textContent = `Lift D1: ${data.headline_metrics.top_decile_lift}× · ROC-AUC ${data.headline_metrics.roc_auc.toFixed(3)} · AP ${data.headline_metrics.average_precision.toFixed(3)}`;

    renderScatterChart();
    renderSegmentBars();
    renderDecileLift();
  }

  function renderScatterChart() {
    const container = $("scatter-chart-container");
    if (!state.overview) return;
    const rawPts = state.overview.scatter_points;
    const pts =
      state.scatterFilter === "Todos"
        ? rawPts
        : rawPts.filter((p) => p.Contract === state.scatterFilter);

    const W = 680;
    const H = 310;
    const pad = { top: 20, right: 20, bottom: 42, left: 52 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    const xMin = 15, xMax = 122;
    const yMin = 0, yMax = 100;
    const sx = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * pw;
    const sy = (v) => pad.top + ph - ((v - yMin) / (yMax - yMin)) * ph;

    const gridY = [0, 25, 50, 75, 100]
      .map(
        (v) => `
        <line x1="${pad.left}" y1="${sy(v)}" x2="${W - pad.right}" y2="${sy(v)}" stroke="#E5E2DA" stroke-dasharray="${v === 50 ? "4 3" : "none"}" />
        <text x="${pad.left - 8}" y="${sy(v) + 4}" text-anchor="end" font-size="11" fill="#6F7785" font-family="JetBrains Mono, monospace">${v}%</text>`
      )
      .join("");

    const gridX = [20, 40, 60, 80, 100, 120]
      .map(
        (v) => `
        <line x1="${sx(v)}" y1="${pad.top}" x2="${sx(v)}" y2="${H - pad.bottom}" stroke="#EEEDE7" />
        <text x="${sx(v)}" y="${H - pad.bottom + 18}" text-anchor="middle" font-size="11" fill="#6F7785" font-family="JetBrains Mono, monospace">$${v}</text>`
      )
      .join("");

    const colorFor = (tier) =>
      tier === "Alto" ? "#C43B34" : tier === "Medio" ? "#B86E14" : "#1A7555";

    const circles = pts
      .map(
        (p, i) =>
          `<circle class="sc-pt" data-idx="${i}" cx="${sx(p.MonthlyCharges).toFixed(1)}" cy="${sy(p.churn_probability_pct).toFixed(1)}" r="${p.risk_tier === "Alto" ? 4.4 : 3.6}" fill="${colorFor(p.risk_tier)}" fill-opacity="0.72" stroke="#ffffff" stroke-width="0.7" style="cursor:pointer" />`
      )
      .join("");

    // Zona sombreada de máxima prioridad ($70+, >=50% prob)
    const prioX = sx(70);
    const prioY = sy(100);
    const prioW = sx(xMax) - prioX;
    const prioH = sy(50) - prioY;

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" aria-label="Matriz de prioridad riesgo vs ingreso mensual">
        <rect x="${prioX}" y="${prioY}" width="${prioW}" height="${prioH}" fill="#FCEFED" fill-opacity="0.55" />
        <text x="${W - pad.right - 8}" y="${prioY + 14}" text-anchor="end" font-size="10" font-weight="600" fill="#C43B34">Zona crítica de retención</text>
        ${gridY}
        ${gridX}
        ${circles}
        <text x="${pad.left + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="11.5" fill="#4A5262" font-weight="500">Cargo mensual ($ USD)</text>
        <text transform="translate(15 ${pad.top + ph / 2}) rotate(-90)" text-anchor="middle" font-size="11.5" fill="#4A5262" font-weight="500">Probabilidad de abandono</text>
      </svg>`;

    container.querySelectorAll(".sc-pt").forEach((el) => {
      const p = pts[Number(el.dataset.idx)];
      el.addEventListener("mouseenter", (e) => {
        showTooltip(
          e,
          `<strong>${esc(p.customerID)}</strong><br/>
           Prob: <b>${p.churn_probability_pct.toFixed(1)}%</b> (${esc(p.risk_tier)})<br/>
           Cuota: ${fmtMoney(p.MonthlyCharges, 2)} · ${esc(CONTRACT_ES[p.Contract] || p.Contract)}<br/>
           Antigüedad: ${Math.round(p.tenure)} meses`
        );
      });
      el.addEventListener("mousemove", (e) => {
        const tt = $("chart-tooltip");
        tt.style.left = Math.min(window.innerWidth - 260, e.clientX + 14) + "px";
        tt.style.top = Math.max(10, e.clientY - 12) + "px";
      });
      el.addEventListener("mouseleave", hideTooltip);
      el.addEventListener("click", () => loadCustomerById(p.customerID));
    });
  }

  function renderSegmentBars() {
    const container = $("segment-bars-container");
    if (!state.overview) return;
    const rows = state.overview.segments[state.activeSegment] || [];
    const maxRate = Math.max(...rows.map((r) => r.churn_rate_pct), 50);

    const translateLabel = (seg) =>
      CONTRACT_ES[seg] || INTERNET_ES[seg] || PAYMENT_ES[seg] || seg;

    container.innerHTML = rows
      .map((r) => {
        const color =
          r.churn_rate_pct >= 38
            ? "#C43B34"
            : r.churn_rate_pct >= 22
            ? "#B86E14"
            : "#1A7555";
        const width = Math.max(3, (r.churn_rate_pct / maxRate) * 100);
        return `
          <div class="seg-bar-row">
            <div class="seg-bar-head">
              <span class="seg-bar-name">${esc(translateLabel(r.segment))}</span>
              <span class="seg-bar-meta">${r.churn_rate_pct.toFixed(1)}% · n=${r.customers.toLocaleString("es-ES")}</span>
            </div>
            <div class="seg-bar-track">
              <div class="seg-bar-fill" style="width:${width.toFixed(1)}%; background:${color};"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderDecileLift() {
    const deciles = state.overview.decile_lift;
    const W = 620;
    const H = 265;
    const pad = { top: 20, right: 24, bottom: 38, left: 48 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    const sx = (pct) => pad.left + (pct / 100) * pw;
    const sy = (pct) => pad.top + ph - (pct / 100) * ph;

    const barW = (pw / deciles.length) * 0.62;
    const bars = deciles
      .map((d, i) => {
        const cx = pad.left + (i + 0.5) * (pw / deciles.length);
        const h = (d.churn_rate_pct / 100) * ph;
        return `<rect class="dl-bar" data-idx="${i}" x="${(cx - barW / 2).toFixed(1)}" y="${(pad.top + ph - h).toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="#0E5A6D" fill-opacity="0.22" />`;
      })
      .join("");

    const pathPts = [{ x: 0, y: 0 }, ...deciles.map((d) => ({ x: d.cum_population_pct, y: d.cum_churn_captured_pct }))];
    const lineD = pathPts
      .map((pt, i) => `${i === 0 ? "M" : "L"}${sx(pt.x).toFixed(1)},${sy(pt.y).toFixed(1)}`)
      .join(" ");

    const dots = deciles
      .map(
        (d, i) =>
          `<circle class="dl-dot" data-idx="${i}" cx="${sx(d.cum_population_pct).toFixed(1)}" cy="${sy(d.cum_churn_captured_pct).toFixed(1)}" r="4.2" fill="#0E5A6D" stroke="#ffffff" stroke-width="1.5" style="cursor:pointer" />`
      )
      .join("");

    const xTicks = deciles
      .map((d, i) => {
        const cx = pad.left + (i + 0.5) * (pw / deciles.length);
        return `<text x="${cx}" y="${H - pad.bottom + 17}" text-anchor="middle" font-size="11" fill="#6F7785" font-family="JetBrains Mono, monospace">${d.label}</text>`;
      })
      .join("");

    const yTicks = [0, 25, 50, 75, 100]
      .map(
        (v) => `
        <line x1="${pad.left}" y1="${sy(v)}" x2="${W - pad.right}" y2="${sy(v)}" stroke="#E5E2DA" />
        <text x="${pad.left - 8}" y="${sy(v) + 4}" text-anchor="end" font-size="10.5" fill="#6F7785" font-family="JetBrains Mono, monospace">${v}%</text>`
      )
      .join("");

    $("lift-chart-container").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" aria-label="Curva de ganancia acumulada por deciles">
        ${yTicks}
        ${bars}
        <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(100)}" y2="${sy(100)}" stroke="#9BA1AE" stroke-dasharray="5 4" />
        <path d="${lineD}" fill="none" stroke="#0E5A6D" stroke-width="2.5" stroke-linejoin="round" />
        ${dots}
        ${xTicks}
      </svg>`;

    const bindHover = (el) => {
      const d = deciles[Number(el.dataset.idx)];
      el.addEventListener("mouseenter", (e) => {
        showTooltip(
          e,
          `<strong>${d.label}</strong> (Top ${d.cum_population_pct}%)<br/>
           Tasa abandono real: <b>${d.churn_rate_pct.toFixed(1)}%</b><br/>
           Lift del decil: <b>${d.decile_lift.toFixed(2)}×</b><br/>
           Captura acumulada: <b>${d.cum_churn_captured_pct.toFixed(1)}%</b>`
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    };
    $("lift-chart-container").querySelectorAll(".dl-bar, .dl-dot").forEach(bindHover);

    $("decile-table-body").innerHTML = deciles
      .map(
        (d) => `
        <tr>
          <td><strong>${d.label}</strong></td>
          <td class="num">${d.customers}</td>
          <td class="num">${d.churn_rate_pct.toFixed(1)}%</td>
          <td class="num">${d.decile_lift.toFixed(2)}×</td>
          <td class="num">${d.cum_churn_captured_pct.toFixed(1)}%</td>
        </tr>`
      )
      .join("");
  }

  // ══════════════════════════════════════════════════════════════════════
  // VISTA 2: SIMULADOR INDIVIDUAL
  // ══════════════════════════════════════════════════════════════════════
  const ADDONS = [
    "OnlineSecurity",
    "TechSupport",
    "OnlineBackup",
    "DeviceProtection",
    "StreamingTV",
    "StreamingMovies",
  ];

  const fmtMonths = (n) => {
    const m = Math.round(Number(n || 0));
    return m === 1 ? "1 mes" : `${m} meses`;
  };

  function syncFormFromCustomer(cust, label = "Perfil personalizado") {
    state.currentCustomer = { ...cust };
    state.currentCustomerId = label;
    $("sim-customer-id").textContent = label;

    $("f-tenure").value = Math.round(Number(cust.tenure || 0));
    $("out-tenure").textContent = fmtMonths(cust.tenure);

    const mc = Number(cust.MonthlyCharges || 0);
    $("f-monthly").value = mc;
    $("out-monthly").textContent = fmtMoney(mc, 2);

    $("f-total").value = Number(cust.TotalCharges || 0).toFixed(2);
    $("f-payment").value = cust.PaymentMethod || "Electronic check";
    $("f-paperless").value = cust.PaperlessBilling || "Yes";
    $("f-phone").value = cust.PhoneService || "Yes";
    $("f-multiline").value = cust.MultipleLines || "No";
    $("f-gender").value = cust.gender || "Female";
    $("f-senior").value = String(cust.SeniorCitizen ?? "0");
    $("f-partner").value = cust.Partner || "No";
    $("f-dependents").value = cust.Dependents || "No";

    ["Contract", "InternetService"].forEach((field) => {
      document.querySelectorAll(`#seg-${field} .seg-btn`).forEach((btn) => {
        btn.classList.toggle("is-active", btn.dataset.value === cust[field]);
      });
    });

    const noNet = cust.InternetService === "No";
    ADDONS.forEach((col) => {
      const cb = $(`f-${col}`);
      cb.disabled = noNet;
      cb.checked = !noNet && cust[col] === "Yes";
    });
  }

  function readCustomerFromForm() {
    const getSeg = (field) => {
      const active = document.querySelector(`#seg-${field} .seg-btn.is-active`);
      return active ? active.dataset.value : field === "Contract" ? "Month-to-month" : "Fiber optic";
    };
    const tenure = Number($("f-tenure").value);
    const monthly = Number($("f-monthly").value);
    if ($("f-auto-total").checked) {
      $("f-total").value = (tenure * monthly).toFixed(2);
    }
    const total = Number($("f-total").value || 0);
    const internet = getSeg("InternetService");
    const phone = $("f-phone").value;
    let multiline = $("f-multiline").value;
    if (phone === "No") multiline = "No phone service";
    else if (multiline === "No phone service") multiline = "No";

    const cust = {
      gender: $("f-gender").value,
      SeniorCitizen: $("f-senior").value,
      Partner: $("f-partner").value,
      Dependents: $("f-dependents").value,
      tenure,
      PhoneService: phone,
      MultipleLines: multiline,
      InternetService: internet,
      Contract: getSeg("Contract"),
      PaperlessBilling: $("f-paperless").value,
      PaymentMethod: $("f-payment").value,
      MonthlyCharges: monthly,
      TotalCharges: total,
    };

    ADDONS.forEach((col) => {
      const cb = $(`f-${col}`);
      cb.disabled = internet === "No";
      cust[col] = internet === "No" ? "No internet service" : cb.checked ? "Yes" : "No";
    });

    $("out-tenure").textContent = fmtMonths(tenure);
    $("out-monthly").textContent = fmtMoney(monthly, 2);
    state.currentCustomer = cust;
    return cust;
  }

  function applyPreset(key) {
    const p = PRESETS[key];
    if (!p) return;
    $("f-auto-total").checked = true;
    const { label, ...cust } = p;
    syncFormFromCustomer(cust, label);
    requestPrediction();
  }

  async function loadRandomRealCustomer() {
    if (!state.portfolioCache) {
      const res = await apiGet("/api/portfolio?limit=500");
      state.portfolioCache = res.items;
    }
    const items = state.portfolioCache;
    const pick = items[Math.floor(Math.random() * items.length)];
    loadCustomerObject(pick);
  }

  async function loadCustomerById(customerId) {
    if (!state.portfolioCache) {
      const res = await apiGet("/api/portfolio?limit=1409");
      state.portfolioCache = res.items;
    }
    const found = state.portfolioCache.find((r) => r.customerID === customerId);
    if (found) {
      loadCustomerObject(found);
    }
  }

  function loadCustomerObject(row) {
    $("f-auto-total").checked = false;
    syncFormFromCustomer(row, row.customerID || "Cliente seleccionado");
    switchView("simulator");
    requestPrediction();
  }

  function requestPrediction() {
    clearTimeout(state.simTimer);
    state.simTimer = setTimeout(async () => {
      try {
        const cust = readCustomerFromForm();
        const res = await apiPostJson("/api/predict", {
          ...cust,
          include_explain: true,
          include_what_if: true,
        });
        renderPrediction(res);
      } catch (err) {
        showToast("Error al calcular predicción: " + err.message);
      }
    }, 90);
  }

  function renderGauge(pct, tier) {
    const color = tier === "Alto" ? "#C43B34" : tier === "Medio" ? "#B86E14" : "#1A7555";
    const r = 74;
    const cx = 92;
    const cy = 96;
    const circumference = Math.PI * r;
    const clamped = Math.max(0, Math.min(100, pct));
    const dashOffset = circumference * (1 - clamped / 100);

    $("risk-gauge-wrap").innerHTML = `
      <svg viewBox="0 0 184 118" aria-label="Probabilidad calibrada ${clamped.toFixed(1)}%">
        <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}" fill="none" stroke="#ECE9E1" stroke-width="14" stroke-linecap="round" />
        <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}" fill="none" stroke="${color}" stroke-width="14" stroke-linecap="round"
          stroke-dasharray="${circumference.toFixed(2)}" stroke-dashoffset="${dashOffset.toFixed(2)}" style="transition: stroke-dashoffset 0.38s ease, stroke 0.25s ease;" />
        <text x="${cx}" y="${cy - 14}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="27" font-weight="700" fill="#141923">${clamped.toFixed(1)}%</text>
        <text x="${cx}" y="${cy + 7}" text-anchor="middle" font-size="11" fill="#6F7785">Probabilidad calibrada</text>
      </svg>`;
  }

  function renderPrediction(res) {
    renderGauge(res.churn_probability_pct, res.risk_tier);
    const badge = $("sim-risk-badge");
    badge.className = `risk-badge risk-${res.risk_tier}`;
    badge.textContent = `Riesgo ${res.risk_tier}`;

    $("sim-threshold-note").textContent = `Umbral ROI OOF: ${(res.thresholds.business_optimal_oof * 100).toFixed(1)}%`;
    $("sim-monthly-risk").textContent = fmtMoney(res.monthly_revenue_at_risk, 2);
    $("sim-annual-risk").textContent = fmtMoney(res.annual_revenue_at_risk, 0);

    const actionText =
      res.churn_probability >= res.thresholds.business_optimal_oof
        ? "Supera el umbral óptimo de campaña: candidato prioritario para intervención comercial."
        : "Por debajo del umbral óptimo de campaña: mantener seguimiento habitual sin incentivo.";
    $("sim-summary-caption").textContent = actionText;

    // Shapley local
    if (res.explanation) {
      const exp = res.explanation;
      $("shap-base-desc").textContent = `Valor base medio: ${exp.base_value_pct.toFixed(1)}% · Suma exacta reconstruida: ${(exp.predicted_proba * 100).toFixed(1)}% (error < ${exp.additivity_error.toExponential(1)}).`;
      const top = exp.contributions.slice(0, 10);
      const maxAbs = Math.max(...top.map((c) => Math.abs(c.contribution_pp)), 1);

      $("shap-waterfall-container").innerHTML = top
        .map((c) => {
          const wPct = Math.min(48, (Math.abs(c.contribution_pp) / maxAbs) * 48);
          const leftPct = c.contribution_pp >= 0 ? 50 : 50 - wPct;
          const sign = c.contribution_pp >= 0 ? "+" : "";
          const cls = c.contribution_pp >= 0 ? "risk" : "protect";
          const txtCls = c.contribution_pp >= 0 ? "text-high" : "text-protect";
          return `
            <div class="shap-row" title="${esc(c.label_es)}: ${esc(c.value_es)} (${sign}${c.contribution_pp.toFixed(2)} pp)">
              <span class="shap-label">${esc(c.label_es)} <small>· ${esc(c.value_es)}</small></span>
              <div class="shap-track">
                <div class="shap-center-line"></div>
                <div class="shap-bar ${cls}" style="left:${leftPct.toFixed(2)}%; width:${wPct.toFixed(2)}%;"></div>
              </div>
              <span class="shap-val ${txtCls}">${sign}${c.contribution_pp.toFixed(1)} pp</span>
            </div>`;
        })
        .join("");
    }

    // What-If
    if (res.what_if) {
      const items = res.what_if.scenarios || [];
      $("whatif-disclaimer").textContent = res.what_if.disclaimer;
      if (items.length === 0) {
        $("whatif-container").innerHTML = `<p class="panel-desc">Este perfil ya cuenta con todas las palancas protectoras principales activas.</p>`;
      } else {
        $("whatif-container").innerHTML = items
          .map((s, idx) => {
            const sign = s.delta_pp > 0 ? "+" : "";
            const cls = s.delta_pp < 0 ? "text-protect" : "text-high";
            return `
              <div class="whatif-item">
                <div class="whatif-copy">
                  <div class="whatif-title">${esc(s.title)}</div>
                  <div class="whatif-desc">${esc(s.description)}</div>
                </div>
                <div class="whatif-right">
                  <div class="whatif-delta">
                    <span class="whatif-delta-num ${cls}">${sign}${s.delta_pp.toFixed(1)} pp</span>
                    <span class="whatif-delta-new">Nuevo: ${s.new_probability_pct.toFixed(1)}% (${esc(s.new_risk_tier)})</span>
                  </div>
                  <button type="button" class="btn btn-secondary btn-sm btn-apply-whatif" data-idx="${idx}">Aplicar simulación</button>
                </div>
              </div>`;
          })
          .join("");

        $("whatif-container").querySelectorAll(".btn-apply-whatif").forEach((btn) => {
          const scenario = items[Number(btn.dataset.idx)];
          btn.addEventListener("click", () => {
            const updated = { ...state.currentCustomer, ...scenario.modified_fields };
            if ("MonthlyCharges" in scenario.modified_fields) {
              $("f-auto-total").checked = false;
            }
            syncFormFromCustomer(updated, `${state.currentCustomerId} · Simulado`);
            requestPrediction();
            showToast(`Aplicado: ${scenario.title}`);
          });
        });
      }
    }
  }

  // ══════════════════════════════════════════════════════════════════════
  // VISTA 3: EVALUACIÓN BATCH (CSV)
  // ══════════════════════════════════════════════════════════════════════
  async function runBatchFromFile(file) {
    try {
      const fd = new FormData();
      fd.append("file", file);
      showToast(`Analizando ${file.name}…`);
      const res = await fetch("/api/predict/batch", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Error ${res.status}`);
      }
      const data = await res.json();
      displayBatchResults(data);
      showToast(`${data.total_customers.toLocaleString("es-ES")} clientes puntuados correctamente.`);
    } catch (err) {
      showToast("Error en evaluación batch: " + err.message);
    }
  }

  async function runDemoBatch() {
    try {
      showToast("Descargando muestra de 500 clientes y puntuando…");
      const csvResp = await fetch("/api/portfolio/sample-csv?rows=500");
      const csvText = await csvResp.text();
      const blob = new Blob([csvText], { type: "text/csv" });
      const file = new File([blob], "muestra_500_clientes.csv", { type: "text/csv" });
      await runBatchFromFile(file);
    } catch (err) {
      showToast("Error en demo batch: " + err.message);
    }
  }

  function displayBatchResults(data) {
    state.batchResults = data.results || [];
    state.batchCsvContent = data.csv_content || "";
    $("batch-results-area").hidden = false;

    const total = data.total_customers || 1;
    $("batch-total").textContent = data.total_customers.toLocaleString("es-ES");
    $("batch-avg-prob").textContent = `Prob. media ${data.avg_probability_pct.toFixed(1)}%`;
    $("batch-high").textContent = data.risk_tier_counts.Alto;
    $("batch-high-pct").textContent = `${((data.risk_tier_counts.Alto / total) * 100).toFixed(1)}% del total`;
    $("batch-medium").textContent = data.risk_tier_counts.Medio;
    $("batch-medium-pct").textContent = `${((data.risk_tier_counts.Medio / total) * 100).toFixed(1)}% del total`;
    $("batch-revenue-risk").textContent = fmtMoney(data.total_monthly_revenue_at_risk, 0);

    renderBatchTable();
  }

  function renderBatchTable() {
    let rows = state.batchResults.slice();
    if (state.batchTierFilter !== "Todos") {
      rows = rows.filter((r) => r.risk_tier === state.batchTierFilter);
    }
    if (state.batchSearch) {
      const q = state.batchSearch.toLowerCase();
      rows = rows.filter((r) => String(r.customerID).toLowerCase().includes(q));
    }

    const k = state.batchSortKey;
    const dir = state.batchSortDir === "asc" ? 1 : -1;
    rows.sort((a, b) => {
      const va = a[k];
      const vb = b[k];
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
      return String(va).localeCompare(String(vb)) * dir;
    });

    const displayed = rows.slice(0, 120);
    $("batch-table-body").innerHTML = displayed
      .map(
        (r, i) => `
        <tr data-idx="${i}">
          <td><strong>${esc(r.customerID)}</strong></td>
          <td>${esc(CONTRACT_ES[r.Contract] || r.Contract)}</td>
          <td>${esc(INTERNET_ES[r.InternetService] || r.InternetService)}</td>
          <td class="num">${Math.round(r.tenure)} m</td>
          <td class="num">${fmtMoney(r.MonthlyCharges, 2)}</td>
          <td class="num"><strong>${r.churn_probability_pct.toFixed(1)}%</strong></td>
          <td><span class="risk-badge risk-${esc(r.risk_tier)}">${esc(r.risk_tier)}</span></td>
          <td class="num">${fmtMoney(r.monthly_revenue_at_risk, 2)}</td>
        </tr>`
      )
      .join("");

    $("batch-table-body").querySelectorAll("tr").forEach((tr) => {
      const row = displayed[Number(tr.dataset.idx)];
      tr.addEventListener("click", () => loadCustomerObject(row));
    });
  }

  function exportBatchCsv() {
    if (!state.batchCsvContent) return;
    const blob = new Blob([state.batchCsvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "churn_predicciones_batch.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // ══════════════════════════════════════════════════════════════════════
  // VISTA 4: MODELOS E HIPÓTESIS
  // ══════════════════════════════════════════════════════════════════════
  async function loadModelsView() {
    const [metrics, hyp] = await Promise.all([
      apiGet("/api/model/metrics"),
      apiGet("/api/hypotheses"),
    ]);
    state.modelMetrics = metrics;
    state.hypotheses = hyp;

    const t050 = metrics.test_metrics.at_050;
    $("models-test-summary").textContent = `Test holdout · ROC-AUC ${t050.roc_auc.toFixed(3)} · AP ${t050.average_precision.toFixed(3)} · Brier ${t050.brier_score.toFixed(4)} · ECE ${t050.ece.toFixed(4)}`;

    $("cv-benchmark-body").innerHTML = metrics.cv_results
      .map((r) => {
        const isChamp = r.model === metrics.champion_model;
        return `
          <tr class="${isChamp ? "is-champion" : ""}">
            <td>${esc(r.model)}${isChamp ? " ★" : ""}</td>
            <td class="num">${r.ap_mean.toFixed(4)} ± ${r.ap_std.toFixed(3)}</td>
            <td class="num">${r.roc_auc_mean.toFixed(4)} ± ${r.roc_auc_std.toFixed(3)}</td>
            <td class="num">${r.f1_mean.toFixed(3)}</td>
            <td class="num">${r.precision_mean.toFixed(3)}</td>
            <td class="num">${r.recall_mean.toFixed(3)}</td>
            <td class="num">${r.brier_mean.toFixed(4)}</td>
          </tr>`;
      })
      .join("");

    renderCurveSvg("pr-curve-container", metrics.curves.pr_curve, "Recall", "Precision", "#0E5A6D", {
      baselineY: state.overview?.dataset?.baseline_churn_rate_pct / 100 || 0.265,
      baselineLabel: "Tasa base",
    });
    renderCurveSvg("roc-curve-container", metrics.curves.roc_curve, "FPR", "TPR", "#1A7555", {
      diagonal: true,
    });
    renderCalibrationSvg("cal-curve-container", metrics.curves.calibration_curve);
    renderPermutationChart(metrics.permutation_importance);
    renderHypotheses(hyp);
  }

  function renderCurveSvg(containerId, points, xLabel, yLabel, color, opts = {}) {
    const W = 360, H = 250;
    const pad = { top: 16, right: 16, bottom: 38, left: 42 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;
    const sx = (v) => pad.left + v * pw;
    const sy = (v) => pad.top + ph - v * ph;

    const d = points
      .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
      .join(" ");

    const grid = [0, 0.25, 0.5, 0.75, 1]
      .map(
        (v) => `
        <line x1="${pad.left}" y1="${sy(v)}" x2="${W - pad.right}" y2="${sy(v)}" stroke="#ECE9E1" />
        <text x="${pad.left - 6}" y="${sy(v) + 3.5}" text-anchor="end" font-size="9.5" fill="#6F7785" font-family="JetBrains Mono, monospace">${v.toFixed(2)}</text>
        <text x="${sx(v)}" y="${H - pad.bottom + 14}" text-anchor="middle" font-size="9.5" fill="#6F7785" font-family="JetBrains Mono, monospace">${v.toFixed(2)}</text>`
      )
      .join("");

    const refLine = opts.diagonal
      ? `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#9BA1AE" stroke-dasharray="4 4" />`
      : opts.baselineY
      ? `<line x1="${sx(0)}" y1="${sy(opts.baselineY)}" x2="${sx(1)}" y2="${sy(opts.baselineY)}" stroke="#9BA1AE" stroke-dasharray="4 4" />`
      : "";

    $(containerId).innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        ${grid}
        ${refLine}
        <path d="${d}" fill="none" stroke="${color}" stroke-width="2.4" stroke-linejoin="round" />
        <text x="${pad.left + pw / 2}" y="${H - 5}" text-anchor="middle" font-size="10.5" fill="#4A5262">${esc(xLabel)}</text>
        <text transform="translate(11 ${pad.top + ph / 2}) rotate(-90)" text-anchor="middle" font-size="10.5" fill="#4A5262">${esc(yLabel)}</text>
      </svg>`;
  }

  function renderCalibrationSvg(containerId, points) {
    const W = 360, H = 250;
    const pad = { top: 16, right: 16, bottom: 38, left: 42 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;
    const sx = (v) => pad.left + v * pw;
    const sy = (v) => pad.top + ph - v * ph;

    const d = points
      .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.predicted).toFixed(1)},${sy(p.observed).toFixed(1)}`)
      .join(" ");

    const grid = [0, 0.25, 0.5, 0.75, 1]
      .map(
        (v) => `
        <line x1="${pad.left}" y1="${sy(v)}" x2="${W - pad.right}" y2="${sy(v)}" stroke="#ECE9E1" />
        <text x="${pad.left - 6}" y="${sy(v) + 3.5}" text-anchor="end" font-size="9.5" fill="#6F7785" font-family="JetBrains Mono, monospace">${v.toFixed(2)}</text>
        <text x="${sx(v)}" y="${H - pad.bottom + 14}" text-anchor="middle" font-size="9.5" fill="#6F7785" font-family="JetBrains Mono, monospace">${v.toFixed(2)}</text>`
      )
      .join("");

    const dots = points
      .map(
        (p) =>
          `<circle cx="${sx(p.predicted).toFixed(1)}" cy="${sy(p.observed).toFixed(1)}" r="4" fill="#B86E14" stroke="#ffffff" stroke-width="1.3" />`
      )
      .join("");

    $(containerId).innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        ${grid}
        <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#9BA1AE" stroke-dasharray="4 4" />
        <path d="${d}" fill="none" stroke="#B86E14" stroke-width="2.2" />
        ${dots}
        <text x="${pad.left + pw / 2}" y="${H - 5}" text-anchor="middle" font-size="10.5" fill="#4A5262">Probabilidad predicha</text>
        <text transform="translate(11 ${pad.top + ph / 2}) rotate(-90)" text-anchor="middle" font-size="10.5" fill="#4A5262">Frecuencia real</text>
      </svg>`;
  }

  function renderPermutationChart(items) {
    const top = items.slice(0, 15);
    const maxVal = Math.max(...top.map((r) => r.importance_mean + r.importance_std), 0.01);

    $("perm-importance-container").innerHTML = top
      .map((r) => {
        const wPct = Math.max(0, (r.importance_mean / maxVal) * 100);
        const errLo = Math.max(0, ((r.importance_mean - r.importance_std) / maxVal) * 100);
        const errHi = Math.min(100, ((r.importance_mean + r.importance_std) / maxVal) * 100);
        return `
          <div class="perm-row">
            <span>${esc(r.label_es)}</span>
            <div class="perm-track">
              <div class="perm-bar" style="width:${wPct.toFixed(1)}%;"></div>
              <div class="perm-err" style="left:${errLo.toFixed(1)}%; width:${(errHi - errLo).toFixed(1)}%;"></div>
            </div>
            <span class="perm-val">${r.importance_mean.toFixed(4)}</span>
          </div>`;
      })
      .join("");
  }

  function renderHypotheses(hypData) {
    $("hypotheses-container").innerHTML = (hypData.hypotheses || [])
      .map(
        (h) => `
        <div class="hyp-card">
          <div class="hyp-head">
            <div>
              <span class="hyp-id">${esc(h.id)}</span>
              <h3 class="hyp-title">${esc(h.title)}</h3>
            </div>
            <span class="verdict-badge verdict-${esc(h.verdict_tone)}">${esc(h.status)}</span>
          </div>
          <p class="hyp-summary">${esc(h.summary)}</p>
          <div class="hyp-metrics">
            ${(h.key_metrics || [])
              .map(
                (m) => `
                <div class="hyp-metric-item">
                  <span class="hyp-metric-label">${esc(m.label)}</span>
                  <span class="hyp-metric-val">${esc(m.value)}</span>
                </div>`
              )
              .join("")}
          </div>
        </div>`
      )
      .join("");
    $("hypotheses-disclaimer").textContent = hypData.disclaimer || "";
  }

  // ══════════════════════════════════════════════════════════════════════
  // VISTA 5: UMBRAL Y ROI
  // ══════════════════════════════════════════════════════════════════════
  function runRoiSimulation() {
    clearTimeout(state.roiTimer);
    const thr = Number($("roi-threshold").value);
    const cost = Number($("roi-cost").value);
    const savePct = Number($("roi-save-rate").value);
    const months = Number($("roi-months").value);

    $("out-roi-threshold").textContent = thr.toFixed(3);
    $("out-roi-cost").textContent = fmtMoney(cost);
    $("out-roi-save").textContent = savePct + "%";
    $("out-roi-months").textContent = months + " m";

    state.roiTimer = setTimeout(async () => {
      try {
        const res = await apiPostJson("/api/roi-simulate", {
          threshold: thr,
          offer_cost: cost,
          save_rate: savePct / 100,
          retention_months: months,
        });
        renderRoi(res);
      } catch (err) {
        showToast("Error al simular ROI: " + err.message);
      }
    }, 60);
  }

  function renderRoi(res) {
    const c = res.current;
    const netEl = $("roi-net-benefit");
    netEl.textContent = fmtMoney(c.net_benefit, 0);
    netEl.className = `kpi-value ${c.net_benefit >= 0 ? "text-protect" : "text-high"}`;

    $("roi-best-ref").textContent = `Ref. OOF: ${res.oof_optimal_threshold.toFixed(3)} · F1 OOF: ${res.f1_optimal_threshold.toFixed(3)}`;
    $("roi-pct").textContent = fmtPct(c.roi_pct, 1);
    $("roi-saved").textContent = fmtMoney(c.saved_revenue, 0);
    $("roi-cost-total").textContent = `Coste campaña: ${fmtMoney(c.total_cost, 0)}`;
    $("roi-flagged").textContent = `${c.flagged_count} (${c.flagged_pct.toFixed(1)}%)`;
    $("roi-pr-f1").textContent = `P ${c.precision.toFixed(2)} · R ${c.recall.toFixed(2)} · F1 ${c.f1.toFixed(2)}`;
    $("roi-note").textContent = res.note;

    $("cm-tp").textContent = c.tp;
    $("cm-fp").textContent = c.fp;
    $("cm-fn").textContent = c.fn;
    $("cm-tn").textContent = c.tn;

    renderRoiCurve(res.curve, c.threshold);
  }

  function renderRoiCurve(curve, activeThr) {
    const W = 740, H = 285;
    const pad = { top: 22, right: 54, bottom: 38, left: 66 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    const minT = curve[0].threshold;
    const maxT = curve[curve.length - 1].threshold;
    const sx = (t) => pad.left + ((t - minT) / (maxT - minT)) * pw;

    const benVals = curve.map((r) => r.net_benefit);
    const minB = Math.min(0, ...benVals);
    const maxB = Math.max(1000, ...benVals);
    const syBen = (v) => pad.top + ph - ((v - minB) / (maxB - minB)) * ph;
    const syPR = (v) => pad.top + ph - v * ph;

    const benPath = curve
      .map((r, i) => `${i === 0 ? "M" : "L"}${sx(r.threshold).toFixed(1)},${syBen(r.net_benefit).toFixed(1)}`)
      .join(" ");
    const recPath = curve
      .map((r, i) => `${i === 0 ? "M" : "L"}${sx(r.threshold).toFixed(1)},${syPR(r.recall).toFixed(1)}`)
      .join(" ");
    const precPath = curve
      .map((r, i) => `${i === 0 ? "M" : "L"}${sx(r.threshold).toFixed(1)},${syPR(r.precision).toFixed(1)}`)
      .join(" ");

    const yGrid = [0, 0.25, 0.5, 0.75, 1]
      .map((frac) => {
        const benV = minB + frac * (maxB - minB);
        const y = pad.top + ph - frac * ph;
        return `
          <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#ECE9E1" />
          <text x="${pad.left - 8}" y="${y + 3.5}" text-anchor="end" font-size="10" fill="#0E5A6D" font-family="JetBrains Mono, monospace">${fmtMoney(benV, 0)}</text>
          <text x="${W - pad.right + 8}" y="${y + 3.5}" text-anchor="start" font-size="10" fill="#6F7785" font-family="JetBrains Mono, monospace">${(frac * 100).toFixed(0)}%</text>`;
      })
      .join("");

    const xTicks = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
      .map(
        (t) =>
          `<text x="${sx(t)}" y="${H - pad.bottom + 18}" text-anchor="middle" font-size="10.5" fill="#6F7785" font-family="JetBrains Mono, monospace">${t.toFixed(1)}</text>`
      )
      .join("");

    const ax = sx(activeThr);

    $("roi-curve-container").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        ${yGrid}
        <line x1="${pad.left}" y1="${syBen(0)}" x2="${W - pad.right}" y2="${syBen(0)}" stroke="#C6C0B4" stroke-dasharray="3 3" />
        <path d="${recPath}" fill="none" stroke="#1A7555" stroke-width="1.9" stroke-opacity="0.85" />
        <path d="${precPath}" fill="none" stroke="#B86E14" stroke-width="1.9" stroke-opacity="0.85" />
        <path d="${benPath}" fill="none" stroke="#0E5A6D" stroke-width="2.8" />
        <line x1="${ax.toFixed(1)}" y1="${pad.top}" x2="${ax.toFixed(1)}" y2="${pad.top + ph}" stroke="#141923" stroke-width="1.8" stroke-dasharray="4 3" />
        <text x="${ax.toFixed(1)}" y="${pad.top - 6}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#141923" font-family="JetBrains Mono, monospace">t=${activeThr.toFixed(3)}</text>
        ${xTicks}
        <text x="${pad.left + pw / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="#4A5262">Umbral de decisión</text>
      </svg>`;
  }

  // ── Listeners de inicialización ──
  function initEvents() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    $("btn-quick-sim").addEventListener("click", () => switchView("simulator"));

    // Overview filtros
    document.querySelectorAll("#scatter-contract-filter .pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#scatter-contract-filter .pill").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        state.scatterFilter = btn.dataset.contract;
        renderScatterChart();
      });
    });

    document.querySelectorAll("#segment-switcher .pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#segment-switcher .pill").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        state.activeSegment = btn.dataset.segment;
        renderSegmentBars();
      });
    });

    // Simulator presets & form
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
    });
    $("btn-random-customer").addEventListener("click", loadRandomRealCustomer);

    document.querySelectorAll(".segmented-control").forEach((group) => {
      group.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          group.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("is-active"));
          btn.classList.add("is-active");
          requestPrediction();
        });
      });
    });

    $("customer-form").addEventListener("input", requestPrediction);
    $("customer-form").addEventListener("change", requestPrediction);

    // Batch upload
    const dz = $("csv-drop-zone");
    const fi = $("csv-file-input");
    dz.addEventListener("click", (e) => {
      if (e.target.closest("button, a")) return;
      fi.click();
    });
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("is-dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("is-dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("is-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) runBatchFromFile(file);
    });
    fi.addEventListener("change", () => {
      if (fi.files?.[0]) runBatchFromFile(fi.files[0]);
    });
    $("btn-run-demo-batch").addEventListener("click", runDemoBatch);
    $("btn-export-batch").addEventListener("click", exportBatchCsv);
    $("batch-search").addEventListener("input", (e) => {
      state.batchSearch = e.target.value;
      renderBatchTable();
    });
    document.querySelectorAll("#batch-tier-filter .pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#batch-tier-filter .pill").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        state.batchTierFilter = btn.dataset.tier;
        renderBatchTable();
      });
    });
    document.querySelectorAll("#batch-table th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (state.batchSortKey === key) {
          state.batchSortDir = state.batchSortDir === "asc" ? "desc" : "asc";
        } else {
          state.batchSortKey = key;
          state.batchSortDir = "desc";
        }
        renderBatchTable();
      });
    });

    // ROI controls
    ["roi-threshold", "roi-cost", "roi-save-rate", "roi-months"].forEach((id) => {
      $(id).addEventListener("input", runRoiSimulation);
    });
    $("roi-preset-biz").addEventListener("click", () => {
      const t = state.overview?.thresholds?.business_optimal_oof ?? 0.35;
      $("roi-threshold").value = t;
      runRoiSimulation();
    });
    $("roi-preset-f1").addEventListener("click", () => {
      const t = state.overview?.thresholds?.f1_optimal_oof ?? 0.35;
      $("roi-threshold").value = t;
      runRoiSimulation();
    });
    $("roi-preset-050").addEventListener("click", () => {
      $("roi-threshold").value = 0.5;
      runRoiSimulation();
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    initEvents();
    try {
      await loadOverview();
      const bizT = state.overview?.thresholds?.business_optimal_oof;
      if (bizT) $("roi-threshold").value = bizT;
    } catch (err) {
      showToast("Error inicializando Churn Studio: " + err.message);
    }
  });
})();
