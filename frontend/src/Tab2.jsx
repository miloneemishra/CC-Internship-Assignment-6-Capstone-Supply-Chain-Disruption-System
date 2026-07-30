import { useState } from 'react';
import { runTab2Query } from './api';
import './Tab2.css';

function Tab2() {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const data = await runTab2Query({ query });
      setResult(data);
    } catch (err) {
      setError(err.message);
    }
    setLoading(false);
  };

  return (
    <div className="tab2">
      <section className="panel">
        <span className="eyebrow">Knowledge Base Lookup</span>
        <p className="stage-note" style={{ marginTop: 0, marginBottom: 16 }}>
          For incidents outside the five logistics disruption categories — Packaging Issue,
          Documentation Error, Quality Issue, Warehouse Issue, System Outage, Inventory Shortage,
          Demand Spike, Forecasting Error, Procurement Issue, Supplier Delay. Returns historical
          patterns only, no live intelligence or cost optimisation.
        </p>
        <form onSubmit={handleSubmit} className="kb-form">
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="e.g. warehouse system outage causing delayed dispatch"
            rows={2}
            required
          />
          <button type="submit" className="submit-btn" disabled={loading}>
            {loading ? 'Searching…' : 'Search knowledge base'}
          </button>
        </form>
      </section>

      {error && (
        <section className="panel error-panel">
          <span className="eyebrow">Request Failed</span>
          <p>{error}</p>
        </section>
      )}

      {result && (
        <section className="panel">
          <span className="eyebrow">Result</span>
          <p className="prose">{result.final_response}</p>
        </section>
      )}
    </div>
  );
}

export default Tab2;
