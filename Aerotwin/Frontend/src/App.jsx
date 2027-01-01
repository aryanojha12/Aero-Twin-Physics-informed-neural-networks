import { lazy, Suspense, useEffect, useMemo, useState } from "react";

const PlotImplementation = lazy(async () => {
  const [factoryModule, plotlyModule] = await Promise.all([
    import("react-plotly.js/factory"),
    import("plotly.js-cartesian-dist-min"),
  ]);
  return { default: factoryModule.default(plotlyModule.default) };
});

function Plot(props) {
  return <Suspense fallback={<div className="chart-placeholder">Loading interactive chart…</div>}><PlotImplementation {...props} /></Suspense>;
}

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const INPUT_DEFAULTS = { x: 0.05, y: 0.05, t: 5, k: 30, rho: 5000, cp: 650 };

async function getJson(path, options = {}) {
  const response = await fetch(`${API}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `API request failed (${response.status})`);
  }
  return response.json();
}

function formatNumber(value, digits = 2) {
  return Number.isFinite(Number(value))
    ? Number(value).toLocaleString(undefined, { maximumFractionDigits: digits })
    : "—";
}

function SectionTitle({ eyebrow, title, detail, action }) {
  return (
    <div className="section-title">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h2>{title}</h2>
        {detail && <p>{detail}</p>}
      </div>
      {action}
    </div>
  );
}

function Heatmap({ title, x, y, z, min, max, error = false }) {
  return (
    <div className="chart-frame">
      <Plot
        data={[{
          type: "heatmap",
          x,
          y,
          z,
          colorscale: error ? "Reds" : "Turbo",
          zmin: error ? 0 : min,
          zmax: error ? undefined : max,
          colorbar: { title: error ? "Error (K)" : "Temp (K)", thickness: 12, tickfont: { color: "#93a1b4" } },
          hovertemplate: "x: %{x:.3f} m<br>y: %{y:.3f} m<br>T: %{z:.2f} K<extra></extra>",
          zsmooth: false,
        }]}
        layout={{
          autosize: true,
          height: 300,
          margin: { l: 42, r: 12, t: 32, b: 42 },
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "rgba(0,0,0,0)",
          font: { color: "#92a0b2", family: "Inter, sans-serif", size: 10 },
          title: { text: title, x: 0.03, xanchor: "left", font: { size: 12, color: "#dce5ef" } },
          xaxis: { title: "x (m)", gridcolor: "#253142", zeroline: false, constrain: "domain" },
          yaxis: { title: "y (m)", gridcolor: "#253142", zeroline: false, scaleanchor: "x", scaleratio: 1 },
        }}
        config={{ responsive: true, displayModeBar: false }}
        useResizeHandler
        style={{ width: "100%", height: "100%" }}
      />
    </div>
  );
}

function App() {
  const [overview, setOverview] = useState(null);
  const [materials, setMaterials] = useState([]);
  const [performance, setPerformance] = useState(null);
  const [simulation, setSimulation] = useState(null);
  const [materialId, setMaterialId] = useState("");
  const [time, setTime] = useState(5);
  const [apiError, setApiError] = useState("");
  const [loadingSimulation, setLoadingSimulation] = useState(false);
  const [inputs, setInputs] = useState(INPUT_DEFAULTS);
  const [prediction, setPrediction] = useState(null);
  const [predictionError, setPredictionError] = useState("");
  const [predicting, setPredicting] = useState(false);

  useEffect(() => {
    let active = true;
    Promise.all([getJson("/api/overview"), getJson("/api/materials"), getJson("/api/performance")])
      .then(([overviewData, materialData, performanceData]) => {
        if (!active) return;
        setOverview(overviewData);
        setMaterials(materialData);
        setPerformance(performanceData);
        setMaterialId(materialData[0]?.id || "");
      })
      .catch((error) => active && setApiError(error.message));
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!materialId) return undefined;
    let active = true;
    const controller = new AbortController();
    setLoadingSimulation(true);
    getJson(`/api/simulation?material_id=${encodeURIComponent(materialId)}&time_s=${time}`, {
      signal: controller.signal,
    })
      .then((result) => active && setSimulation(result))
      .catch((error) => {
        if (active && error.name !== "AbortError") setApiError(error.message);
      })
      .finally(() => active && setLoadingSimulation(false));
    return () => {
      active = false;
      controller.abort();
    };
  }, [materialId, time]);

  const sharedTempRange = useMemo(() => ({
    min: overview?.boundary_temperature_K ?? 300,
    max: overview?.initial_interior_temperature_K ?? 600,
  }), [overview]);

  async function submitPrediction(event) {
    event.preventDefault();
    setPredicting(true);
    setPredictionError("");
    setPrediction(null);
    try {
      const result = await getJson("/api/predict", {
        method: "POST",
        body: JSON.stringify(Object.fromEntries(
          Object.entries(inputs).map(([key, value]) => [key, Number(value)]),
        )),
      });
      setPrediction(result);
    } catch (error) {
      setPredictionError(error.message);
    } finally {
      setPredicting(false);
    }
  }

  const selectedMaterial = materials.find((item) => item.id === materialId);
  const performanceMetrics = performance?.metrics;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" aria-label="AeroTwin dashboard home">
          <span className="brand-mark">A</span>
          <span><strong>AEROTWIN</strong><small>THERMAL LAB / 02D</small></span>
        </a>
        <div className="nav-caption">WORKSPACE</div>
        <nav className="side-nav">
          <a className="active" href="#overview"><span>◫</span> Overview</a>
          <a href="#simulation"><span>◉</span> Thermal simulation</a>
          <a href="#prediction"><span>⌁</span> Temperature prediction</a>
          <a href="#performance"><span>▤</span> Model performance</a>
          <a href="#roadmap"><span>↗</span> Project roadmap</a>
        </nav>
        <div className="sidebar-bottom">
          <div className="scope-card">
            <span className="scope-icon">i</span>
            <div><b>Simulation scope</b><p>Synthetic rectangular plate. Fixed conditions; no airflow.</p></div>
          </div>
          <div className="sidebar-foot">AEROTWIN · PHASE 3 DEMO</div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> Thermal digital twin</div>
          <div className="topbar-right">
            <span className={`connection ${overview ? "online" : ""}`}><i />{overview ? "API CONNECTED" : "CONNECTING"}</span>
            <span className="avatar">AT</span>
          </div>
        </header>

        {apiError && (
          <div className="error-banner" role="alert">
            <b>Dashboard API unavailable</b><span>{apiError}</span>
            <small>Start the FastAPI backend using the README instructions.</small>
          </div>
        )}

        <section id="overview" className="hero">
          <div className="hero-copy">
            <div className="hero-kicker"><span className="live-dot" /> LIVE SIMULATION WORKSPACE</div>
            <h1>Thermal Digital Twin</h1>
            <p>Explore transient heat transfer in a synthetic 2D plate — compare the numerical solver with the MLP surrogate.</p>
            <div className="hero-tags"><span>2D RECTANGULAR PLATE</span><span>BACKWARD EULER</span><span>MLP SURROGATE</span></div>
          </div>
          <div className="hero-graphic" aria-hidden="true">
            <div className="orbit orbit-one" /><div className="orbit orbit-two" />
            <div className="plate-grid">{Array.from({ length: 49 }, (_, i) => <i key={i} style={{ "--i": i }} />)}</div>
            <span className="graphic-coordinate">x 0.10 · y 0.10 m</span>
            <span className="graphic-label">THERMAL FIELD / T(x,y,t)</span>
          </div>
        </section>

        <section className="kpi-grid" aria-label="Project overview metrics">
          <article className="kpi-card"><div className="kpi-label">DATASET OBSERVATIONS <span>↗</span></div><b>{overview ? formatNumber(overview.dataset_rows, 0) : "—"}</b><small>21 × 21 grid · 21 time states</small></article>
          <article className="kpi-card"><div className="kpi-label">SIMULATION CASES <span>⌘</span></div><b>{overview ? formatNumber(overview.simulation_count, 0) : "—"}</b><small>Distinct material configurations</small></article>
          <article className="kpi-card"><div className="kpi-label">MLP TEST MAE <span>◎</span></div><b>{performanceMetrics ? `${formatNumber(performanceMetrics.MAE_K, 2)}<em> K</em>` : "—"}</b><small>Held-out material cases · {formatNumber(performanceMetrics?.test_observations, 0)} samples</small></article>
          <article className="kpi-card"><div className="kpi-label">MLP TEST R² <span>⌁</span></div><b>{performanceMetrics ? formatNumber(performanceMetrics.R2, 4) : "—"}</b><small>MLP trained and evaluated</small></article>
        </section>

        <section id="simulation" className="panel simulation-panel">
          <SectionTitle eyebrow="SIMULATION EXPLORER" title="Thermal field comparison" detail="Same case and time on both maps · solver reference vs. learned MLP output" action={<span className="live-pill"><i /> SOLVER + MLP</span>} />
          <div className="sim-toolbar">
            <label className="field-control">MATERIAL CONFIGURATION
              <select value={materialId} onChange={(event) => setMaterialId(event.target.value)} disabled={!materials.length}>
                {materials.map((material, index) => <option key={material.id} value={material.id}>
                  {material.id} · k {formatNumber(material.k, 1)} / ρ {formatNumber(material.rho, 0)} / cp {formatNumber(material.cp, 0)}
                </option>)}
              </select>
            </label>
            <div className="material-properties">
              <span><small>k</small>{formatNumber(selectedMaterial?.k, 2)} <em>W/m·K</em></span>
              <span><small>ρ</small>{formatNumber(selectedMaterial?.rho, 0)} <em>kg/m³</em></span>
              <span><small>cp</small>{formatNumber(selectedMaterial?.cp, 1)} <em>J/kg·K</em></span>
            </div>
            <div className="time-control">
              <label htmlFor="time-slider">TIME SNAPSHOT <b>{simulation ? formatNumber(simulation.resolved_time_s, 1) : formatNumber(time, 1)} s</b></label>
              <input id="time-slider" type="range" min="0" max="10" step="0.5" value={time} onChange={(event) => setTime(Number(event.target.value))} />
              <div className="range-labels"><span>0 s</span><span>10 s</span></div>
            </div>
          </div>
          {loadingSimulation && <div className="loading-line"><i /> Computing selected material case…</div>}
          <div className="heatmap-grid">
            <div className="heatmap-card">
              <div className="heatmap-heading"><span><i className="legend-dot reference" /> Numerical reference</span><small>BACKWARD EULER · FINITE DIFFERENCE</small></div>
              {simulation && <Heatmap title={`Reference · t = ${formatNumber(simulation.resolved_time_s, 1)} s`} x={simulation.x_m} y={simulation.y_m} z={simulation.reference_temperature_K} min={sharedTempRange.min} max={sharedTempRange.max} />}
              {!simulation && <div className="chart-placeholder">Waiting for simulation data</div>}
            </div>
            <div className="heatmap-card">
              <div className="heatmap-heading"><span><i className="legend-dot model" /> MLP prediction</span><small>UNCLIPPED MODEL OUTPUT</small></div>
              {simulation && <Heatmap title={`MLP surrogate · t = ${formatNumber(simulation.resolved_time_s, 1)} s`} x={simulation.x_m} y={simulation.y_m} z={simulation.predicted_temperature_K} min={sharedTempRange.min} max={sharedTempRange.max} />}
              {!simulation && <div className="chart-placeholder">Waiting for model output</div>}
            </div>
          </div>
          {simulation && <div className="heatmap-footnote">Both plots share a 300–600 K colour scale for comparison. MLP values outside this scale are not clipped in the prediction; see Model performance for test diagnostics.</div>}
        </section>

        <section id="prediction" className="panel prediction-panel">
          <SectionTitle eyebrow="INFERENCE" title="Temperature prediction" detail="Enter one point and material within the simulation's configured ranges." action={<span className="model-badge"><span /> MLP · 6 INPUTS / 1 OUTPUT</span>} />
          <form onSubmit={submitPrediction} className="prediction-form">
            {[
              ["x", "X POSITION", "m", 0, 0.1, 0.005],
              ["y", "Y POSITION", "m", 0, 0.1, 0.005],
              ["t", "TIME", "s", 0, 10, 0.5],
              ["k", "CONDUCTIVITY", "W/m·K", 10, 50, 0.1],
              ["rho", "DENSITY", "kg/m³", 2500, 8000, 1],
              ["cp", "SPECIFIC HEAT", "J/kg·K", 400, 900, 1],
            ].map(([name, label, unit, min, max, step]) => (
              <label className="input-field" key={name}>
                <span>{label}</span>
                <div><input type="number" value={inputs[name]} min={min} max={max} step={step} onChange={(event) => setInputs({ ...inputs, [name]: event.target.value })} required /><small>{unit}</small></div>
              </label>
            ))}
            <div className="predict-action"><button type="submit" disabled={predicting || !overview?.mlp?.metrics}>{predicting ? "Predicting…" : "Run prediction"} <span>↗</span></button><small>Uses saved training-only scalers</small></div>
          </form>
          {predictionError && <div className="inline-error" role="alert">{predictionError}</div>}
          {prediction && <div className="prediction-result"><div><small>PREDICTED TEMPERATURE</small><strong>{formatNumber(prediction.temperature_K, 3)} <em>K</em></strong></div><p>Unclipped MLP output. This is a synthetic fixed-condition plate estimate, not a physical measurement.</p></div>}
        </section>

        <section id="performance" className="panel performance-panel">
          <SectionTitle eyebrow="MODEL EVALUATION" title="Performance on held-out materials" detail="Test split contains material configurations not used for training or validation." action={<span className="test-tag">UNSEEN TEST CASES</span>} />
          {performance && <>
            <div className="metric-strip">
              <div><small>MAE</small><b>{formatNumber(performance.metrics.MAE_K, 3)} <em>K</em></b></div>
              <div><small>RMSE</small><b>{formatNumber(performance.metrics.RMSE_K, 3)} <em>K</em></b></div>
              <div><small>R²</small><b>{formatNumber(performance.metrics.R2, 5)}</b></div>
              <div><small>MAX ABS ERROR</small><b>{formatNumber(performance.metrics.maximum_absolute_error_K, 2)} <em>K</em></b></div>
            </div>
            <div className="performance-grid">
              <div className="chart-card">
                <h3>Reference vs. predicted</h3>
                <Plot data={[
                  { type: "scattergl", mode: "markers", x: performance.test_sample.reference_K, y: performance.test_sample.predicted_K, marker: { size: 4, color: "#50d6c6", opacity: 0.45 }, name: "Test observations", hovertemplate: "Reference %{x:.1f} K<br>MLP %{y:.1f} K<extra></extra>" },
                  { type: "scatter", mode: "lines", x: [250, 660], y: [250, 660], line: { color: "#778397", dash: "dash" }, name: "Ideal" },
                ]} layout={chartLayout("Reference (K)", "MLP prediction (K)")} config={{ responsive: true, displayModeBar: false }} useResizeHandler style={{ width: "100%", height: "100%" }} />
              </div>
              <div className="chart-card">
                <h3>Absolute error distribution</h3>
                <Plot data={[{ type: "histogram", x: performance.test_sample.absolute_error_K, nbinsx: 32, marker: { color: "#f5a45d" }, hovertemplate: "Absolute error: %{x:.2f} K<br>Count: %{y}<extra></extra>" }]} layout={chartLayout("Absolute error (K)", "Test sample count")} config={{ responsive: true, displayModeBar: false }} useResizeHandler style={{ width: "100%", height: "100%" }} />
              </div>
              <div className="chart-card wide">
                <h3>Training convergence <span>Standardized target MSE</span></h3>
                <Plot data={[
                  { type: "scatter", mode: "lines", x: performance.training.epoch, y: performance.training.train_mse_scaled, line: { color: "#58cbbb", width: 2 }, name: "Training" },
                  { type: "scatter", mode: "lines", x: performance.training.epoch, y: performance.training.validation_mse_scaled, line: { color: "#8295ff", width: 2 }, name: "Validation" },
                ]} layout={chartLayout("Epoch", "MSE (scaled)", "h")} config={{ responsive: true, displayModeBar: false }} useResizeHandler style={{ width: "100%", height: "100%" }} />
              </div>
            </div>
          </>}
          {performanceMetrics && <div className="range-warning"><span>!</span><p><b>Unbounded regression output:</b> test predictions ranged {formatNumber(performanceMetrics.predicted_min_K, 1)}–{formatNumber(performanceMetrics.predicted_max_K, 1)} K while references ranged {formatNumber(performanceMetrics.reference_min_K, 1)}–{formatNumber(performanceMetrics.reference_max_K, 1)} K. Outputs are shown without clipping.</p></div>}
        </section>

        <section id="roadmap" className="panel roadmap-panel">
          <SectionTitle eyebrow="DEVELOPMENT STATUS" title="Project roadmap" detail="Current scope and clearly labeled next steps." />
          <div className="roadmap-grid">
            <article className="roadmap-card done"><span className="roadmap-index">01</span><div><small>COMPLETE · SYNTHETIC DATA</small><h3>2D plate solver</h3><p>Fixed geometry, uniform source, fixed-temperature boundary; residual and refinement checks available.</p></div><b>READY</b></article>
            <article className="roadmap-card done"><span className="roadmap-index">02</span><div><small>COMPLETE · SURROGATE</small><h3>Temperature-only MLP</h3><p>Six inputs and one temperature output; evaluated on separate material configurations.</p></div><b>EVALUATED</b></article>
            <article className="roadmap-card pending"><span className="roadmap-index">03</span><div><small>IN PROGRESS · NOT VALIDATED</small><h3>Physics-informed model</h3><p>Initial PINN code only. Loss terms and boundary/initial enforcement need validation and tuning.</p></div><b>NOT TRAINED</b></article>
            <article className="roadmap-card future"><span className="roadmap-index">04</span><div><small>FUTURE DEVELOPMENT</small><h3>3D geometry & airflow</h3><p>Requires new geometry, boundary conditions, fluid coupling, and validated data.</p></div><b>PLANNED</b></article>
          </div>
        </section>
        <footer className="footer"><span>AEROTWIN / SYNTHETIC THERMAL DEMONSTRATOR</span><span>2D plate · fixed simulation conditions · not a real turbine simulation</span></footer>
      </main>
    </div>
  );
}

function chartLayout(xTitle, yTitle, height = "100%") {
  return {
    autosize: true,
    height: height === "h" ? 280 : 245,
    margin: { l: 48, r: 16, t: 12, b: 45 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#92a0b2", family: "Inter, sans-serif", size: 10 },
    xaxis: { title: xTitle, gridcolor: "#253142", zeroline: false },
    yaxis: { title: yTitle, gridcolor: "#253142", zeroline: false },
    showlegend: height === "h",
    legend: { orientation: "h", y: 1.12, font: { color: "#a6b1c0", size: 10 } },
    hoverlabel: { bgcolor: "#151e2b", bordercolor: "#2c394b", font: { color: "#e5edf5" } },
  };
}

export default App;
