import { useState, useEffect, useRef } from 'react';
import { runTab1Query, getCountries, getMinBudget } from './api';
import ResultsDashboard from './ResultsDashboard';
import './Tab1.css';

// Mirrors the actual LangGraph node order in pipeline.py. This strip is an
// ambient "here's what's happening" indicator, not a literal live feed —
// the backend runs as a single blocking call, it doesn't stream per-agent
// progress. The current stage just advances on a timer while waiting.
const STAGES = [
  'Parsing query',
  'Retrieving similar incidents',
  'Looking up route options',
  'Checking live intelligence',
  'Calculating FX impact',
  'Writing recommendation',
  'Building PDF report',
];

// Tab 1 covers international shipment disruptions only: Sea, Air, Air
// Charter, Express Courier, and Rail Freight. Trucking, warehouse issues,
// and vague queries with no specific route belong in Tab 2 instead.
const MODES = ['Sea Freight', 'Air Freight', 'Air Charter', 'Express Courier', 'Rail Freight'];

function Tab1() {
  const [form, setForm] = useState({
    query: '',
    user_origin: '',
    user_destination: '',
    user_mode: '',
    user_volume: '',
    user_cargo_value: '',
    user_freight_cost: '',
    user_disrupted_location: '',
  });

  const [loading, setLoading] = useState(false);
  const [stageIndex, setStageIndex] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const stageTimer = useRef(null);

  const [countries, setCountries] = useState([]);
  const [minBudget, setMinBudget] = useState(null);
  const [minBudgetLoading, setMinBudgetLoading] = useState(false);

  // load the real list of dataset countries once, so Origin/Destination
  // become dropdowns instead of free-text fields. This removes the class
  // of bug where a typo or different capitalisation matches nothing
  // downstream (every lookup in the backend is an exact string match).
  useEffect(() => {
    getCountries().then(setCountries).catch(() => setCountries([]));
  }, []);

  // fetch the cheapest available route option whenever enough of the form
  // is filled in. Informational only now, not tied to any hard budget
  // constraint, there isn't one anymore. Cheap pandas lookup, no Groq/
  // Tavily calls, safe to run on every change.
  useEffect(() => {
    const { user_origin, user_destination, user_volume } = form;
    if (!user_origin || !user_destination || !user_volume) {
      setMinBudget(null);
      return;
    }
    const timeout = setTimeout(() => {
      setMinBudgetLoading(true);
      getMinBudget(user_origin, user_destination, user_volume)
        .then(setMinBudget)
        .catch(() => setMinBudget(null))
        .finally(() => setMinBudgetLoading(false));
    }, 500); // small debounce so it doesn't fire on every keystroke
    return () => clearTimeout(timeout);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [form.user_origin, form.user_destination, form.user_volume]);

  useEffect(() => {
    if (loading) {
      setStageIndex(0);
      stageTimer.current = setInterval(() => {
        setStageIndex((i) => (i + 1) % STAGES.length);
      }, 6000);
    } else {
      clearInterval(stageTimer.current);
    }
    return () => clearInterval(stageTimer.current);
  }, [loading]);

  const updateField = (field) => (e) => {
    setForm({ ...form, [field]: e.target.value });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const payload = {
        query: form.query,
        user_origin: form.user_origin || null,
        user_destination: form.user_destination || null,
        user_mode: form.user_mode || null,
        user_volume: form.user_volume ? parseInt(form.user_volume, 10) : null,
        user_cargo_value: form.user_cargo_value ? parseFloat(form.user_cargo_value) : null,
        user_freight_cost: form.user_freight_cost ? parseFloat(form.user_freight_cost) : null,
        user_disrupted_location: form.user_disrupted_location || null,
      };
      const data = await runTab1Query(payload);
      setResult(data);
    } catch (err) {
      setError(err.message);
    }
    setLoading(false);
  };

  return (
    <div className="tab1">
      <section className="panel">
        <span className="eyebrow">Disruption Query</span>
        <p className="scope-note">
          For sea, air, or express shipment disruptions tied to a specific origin, destination,
          region, port, or airport. For trucking, warehouse, documentation, or other issues without
          a specific international route, use the <strong>Incident Knowledge Base</strong> tab instead.
        </p>
        <form onSubmit={handleSubmit} className="query-form">
          <label className="field field-full">
            <span>Describe the disruption</span>
            <textarea
              value={form.query}
              onChange={updateField('query')}
              placeholder="e.g. shipment delays in the Middle East via Sea Freight"
              rows={2}
              required
            />
          </label>

          <label className="field">
            <span>Origin country</span>
            <select value={form.user_origin} onChange={updateField('user_origin')}>
              <option value="">Select origin</option>
              {countries.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </label>

          <label className="field">
            <span>Destination country</span>
            <select value={form.user_destination} onChange={updateField('user_destination')}>
              <option value="">Select destination</option>
              {countries.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </label>

          <label className="field">
            <span>Affected mode</span>
            <select value={form.user_mode} onChange={updateField('user_mode')}>
              <option value="">Select mode</option>
              {MODES.map((m) => <option key={m} value={m}>{m}</option>)}
            </select>
          </label>

          <label className="field">
            <span>Shipment volume (units)</span>
            <input type="number" value={form.user_volume} onChange={updateField('user_volume')} placeholder="e.g. 5000" />
            {minBudgetLoading && <span className="budget-hint">Checking cheapest available option…</span>}
            {!minBudgetLoading && minBudget && minBudget.minimum_cost_usd != null && (
              <span className="budget-hint">
                Cheapest available option: <strong>${minBudget.minimum_cost_usd.toLocaleString()}</strong>{' '}
                ({minBudget.mode}, {minBudget.route_variant})
              </span>
            )}
            {!minBudgetLoading && minBudget && minBudget.minimum_cost_usd == null && (
              <span className="budget-hint budget-hint-warning">{minBudget.note}</span>
            )}
          </label>

          <label className="field">
            <span>Cargo value (USD)</span>
            <input type="number" value={form.user_cargo_value} onChange={updateField('user_cargo_value')} placeholder="e.g. 250000" />
          </label>

          <label className="field">
            <span>Current freight cost (USD)</span>
            <input type="number" value={form.user_freight_cost} onChange={updateField('user_freight_cost')} placeholder="e.g. 18000" />
          </label>

          <label className="field field-full">
            <span>Disrupted region, country, or port/airport (optional)</span>
            <input
              value={form.user_disrupted_location}
              onChange={updateField('user_disrupted_location')}
              placeholder="e.g. United Arab Emirates, Suez Canal, Jebel Ali Port"
            />
          </label>

          <button type="submit" className="submit-btn" disabled={loading}>
            {loading ? 'Running pipeline…' : 'Run disruption analysis'}
          </button>
        </form>
      </section>

      {loading && (
        <section className="panel stage-strip-panel">
          <div className="stage-strip">
            {STAGES.map((stage, i) => (
              <div key={stage} className={i === stageIndex ? 'stage current' : i < stageIndex ? 'stage done' : 'stage'}>
                <span className="stage-mark" />
                {stage}
              </div>
            ))}
          </div>
          <p className="stage-note">A full run typically takes 30–60 seconds, depending on Groq and Tavily response times.</p>
        </section>
      )}

      {error && (
        <section className="panel error-panel">
          <span className="eyebrow">Request Failed</span>
          <p>{error}</p>
          <p className="stage-note">Check that <code className="mono">uvicorn main:app --reload --port 8000</code> is still running.</p>
        </section>
      )}

      {result && <ResultsDashboard result={result} />}
    </div>
  );
}

export default Tab1;
