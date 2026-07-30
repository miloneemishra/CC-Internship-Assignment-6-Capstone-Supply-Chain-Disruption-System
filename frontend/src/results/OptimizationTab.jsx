import { useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

function OptimizationTab({ routeOptions }) {
  const [sortBy, setSortBy] = useState('cost');

  if (!routeOptions) {
    return (
      <p className="stage-note">
        Route options not available. Provide origin, destination, and shipment volume in the form to look up routes.
      </p>
    );
  }

  if (routeOptions.error) {
    return <p className="prose">{routeOptions.error}</p>;
  }

  const sorted = [...routeOptions].sort((a, b) =>
    sortBy === 'cost' ? a.total_cost_usd - b.total_cost_usd : a.transit_days - b.transit_days
  );

  const chartData = sorted.map((o) => ({
    label: `${o.mode} (${o.route_variant})`,
    cost: o.total_cost_usd,
    transit: o.transit_days,
  }));

  return (
    <div>
      <p className="stage-note" style={{ marginTop: 0 }}>
        Every real route option for this origin and destination, Sea, Air, Air Charter, Express
        Courier, and Rail Freight only. This list is not a recommendation, whether any option is
        currently affected by live conditions is judged in the AI Recommendations tab, not here.
      </p>

      <div className="chart-block">
        <h3>Cost Comparison (USD)</h3>
        <ResponsiveContainer width="100%" height={Math.max(160, chartData.length * 36)}>
          <BarChart data={chartData} layout="vertical" margin={{ left: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
            <XAxis type="number" tick={{ fontFamily: 'IBM Plex Mono', fontSize: 11 }} />
            <YAxis type="category" dataKey="label" width={190} tick={{ fontFamily: 'IBM Plex Mono', fontSize: 10 }} />
            <Tooltip formatter={(v) => `$${Number(v).toLocaleString()}`} />
            <Bar dataKey="cost" fill="#3E5C76" />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-block">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h3 style={{ marginBottom: 0 }}>All Route Options ({sorted.length})</h3>
          <div className="sort-toggle">
            <button className={sortBy === 'cost' ? 'sort-btn active' : 'sort-btn'} onClick={() => setSortBy('cost')}>Sort by cost</button>
            <button className={sortBy === 'transit' ? 'sort-btn active' : 'sort-btn'} onClick={() => setSortBy('transit')}>Sort by transit time</button>
          </div>
        </div>
        <table className="data-table" style={{ marginTop: 10 }}>
          <thead>
            <tr>
              <th>Mode</th>
              <th>Variant</th>
              <th>Cost (USD)</th>
              <th>Transit</th>
              <th>Passes Through</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((opt, i) => (
              <tr key={i}>
                <td>{opt.mode}</td>
                <td>{opt.route_variant}</td>
                <td className="mono">${Number(opt.total_cost_usd).toLocaleString()}</td>
                <td className="mono">{opt.transit_days}d</td>
                <td>{opt.transit_countries.length > 0 ? opt.transit_countries.join(', ') : '—'}</td>
                <td className="mono">{opt.data_source}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default OptimizationTab;
