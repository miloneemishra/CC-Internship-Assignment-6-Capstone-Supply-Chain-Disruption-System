import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

const SEVERITY_ORDER = ['Critical', 'High', 'Medium', 'Low'];
const TIER_ORDER = ['Tier 1 - Minor', 'Tier 2 - Low', 'Tier 3 - Moderate', 'Tier 4 - Severe'];

function IncidentsTab({ incidents }) {
  if (!incidents || incidents.length === 0) {
    return <p className="stage-note">No retrieved incidents to show for this query.</p>;
  }

  const severityData = SEVERITY_ORDER
    .map((sev) => ({ severity: sev, count: incidents.filter((i) => i.severity === sev).length }))
    .filter((d) => d.count > 0);

  const effectivenessData = ['High', 'Medium', 'Low']
    .map((eff) => ({ effectiveness: eff, count: incidents.filter((i) => i.resolution_effectiveness === eff).length }))
    .filter((d) => d.count > 0);

  // severity x disruption tier heatmap: counts how many retrieved
  // incidents fall into each combination, so patterns like "High severity
  // clusters in Tier 3" are visible at a glance rather than buried in a table
  const tiersPresent = TIER_ORDER.filter((t) => incidents.some((i) => i.disruption_tier === t));
  const heatmapRows = SEVERITY_ORDER.filter((s) => incidents.some((i) => i.severity === s)).map((sev) => ({
    severity: sev,
    cells: tiersPresent.map((tier) => incidents.filter((i) => i.severity === sev && i.disruption_tier === tier).length),
  }));
  const maxCount = Math.max(1, ...heatmapRows.flatMap((r) => r.cells));

  const cellColor = (count) => {
    if (count === 0) return '#EFEDE7';
    const intensity = count / maxCount; // 0..1
    // interpolate between steel-dim and steel (avoids introducing a new
    // accent color just for the heatmap)
    const r = Math.round(232 - intensity * (232 - 62));
    const g = Math.round(237 - intensity * (237 - 92));
    const b = Math.round(241 - intensity * (241 - 118));
    return `rgb(${r},${g},${b})`;
  };

  return (
    <div>
      <div className="chart-block">
        <h3>Severity Distribution</h3>
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={severityData}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
            <XAxis dataKey="severity" tick={{ fontFamily: 'IBM Plex Mono', fontSize: 12 }} />
            <YAxis allowDecimals={false} tick={{ fontFamily: 'IBM Plex Mono', fontSize: 12 }} />
            <Tooltip />
            <Bar dataKey="count" fill="#3E5C76" />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-block">
        <h3>Resolution Effectiveness</h3>
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={effectivenessData}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
            <XAxis dataKey="effectiveness" tick={{ fontFamily: 'IBM Plex Mono', fontSize: 12 }} />
            <YAxis allowDecimals={false} tick={{ fontFamily: 'IBM Plex Mono', fontSize: 12 }} />
            <Tooltip />
            <Bar dataKey="count" fill="#3F6B52" />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-block">
        <h3>Severity × Disruption Tier Heatmap</h3>
        <div className="heatmap">
          <div className="heatmap-col-labels">
            <div />
            {tiersPresent.map((t) => <div key={t}>{t.replace(' - ', '\n')}</div>)}
          </div>
          {heatmapRows.map((row) => (
            <div className="heatmap-row" key={row.severity}>
              <div className="heatmap-label">{row.severity}</div>
              {row.cells.map((count, i) => (
                <div key={i} className="heatmap-cell" style={{ background: cellColor(count) }}>
                  {count > 0 ? count : ''}
                </div>
              ))}
            </div>
          ))}
        </div>
      </div>

      <div className="chart-block">
        <h3>Retrieved Incidents ({incidents.length})</h3>
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Category</th>
              <th>Severity</th>
              <th>Root Cause</th>
              <th>Effectiveness</th>
              <th>Days</th>
              <th>Similarity</th>
            </tr>
          </thead>
          <tbody>
            {incidents.map((inc) => (
              <tr key={inc.incident_id}>
                <td className="mono">{inc.incident_id}</td>
                <td>{inc.incident_category}</td>
                <td>{inc.severity}</td>
                <td>{inc.root_cause}</td>
                <td>{inc.resolution_effectiveness}</td>
                <td className="mono">{inc.resolution_days}</td>
                <td className="mono">{inc.similarity_score}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default IncidentsTab;
