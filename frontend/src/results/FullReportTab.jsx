import { reportDownloadUrl } from '../api';

const KPI_LABELS = {
  benchmark_resolution_days: 'Benchmark resolution time (days)',
  benchmark_severity: 'Benchmark severity level',
  avg_severity_score: 'Average severity score (1-4)',
  dominant_disruption_tier: 'Dominant disruption tier',
  normal_transit_days: 'Normal transit time (days)',
  delay_ratio: 'Delay ratio vs normal transit',
  resolution_effectiveness: 'Resolution effectiveness split',
  total_incidents_analysed: 'Similar incidents analysed',
  cargo_value_usd: 'Cargo value',
  current_freight_cost_usd: 'Current freight cost',
  shipment_volume_units: 'Shipment volume',
  estimated_delay_cost_usd: 'Est. delay cost (benchmark rate)',
};

function FullReportTab({ result }) {
  return (
    <div>
      <div className="chart-block">
        <h3>Disruption Overview</h3>
        <div className="overview-grid">
          <div><span className="label">Category</span><span>{result.incident_category || '—'}</span></div>
          <div><span className="label">Region</span><span>{result.extracted_region || '—'}</span></div>
          <div><span className="label">Countries</span><span>{(result.extracted_countries || []).join(', ') || '—'}</span></div>
          <div><span className="label">Key ports</span><span>{(result.extracted_ports || []).join(', ') || '—'}</span></div>
          <div><span className="label">Alternative ports</span><span>{(result.alternative_ports || []).join(', ') || '—'}</span></div>
        </div>
      </div>

      {result.kpis && (
        <div className="chart-block">
          <h3>KPI Dashboard</h3>
          <table className="data-table">
            <tbody>
              {Object.entries(KPI_LABELS).map(([key, label]) => {
                if (!(key in result.kpis)) return null;
                let value = result.kpis[key];
                if (typeof value === 'object' && value !== null) {
                  value = Object.entries(value).map(([k, v]) => `${k}: ${v}`).join(', ');
                }
                return (
                  <tr key={key}>
                    <td>{label}</td>
                    <td className="mono">{String(value)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {result.pdf_filename && (
        <div className="chart-block">
          <a className="download-link" href={reportDownloadUrl(result.pdf_filename)} target="_blank" rel="noreferrer">
            Download full PDF report
          </a>
        </div>
      )}

      {result.errors && Object.keys(result.errors).length > 0 && (
        <div className="chart-block">
          <h3>Data Notes</h3>
          {Object.entries(result.errors).map(([agent, msg]) => (
            <p key={agent} className="prose"><span className="mono">{agent}</span>: {msg}</p>
          ))}
        </div>
      )}
    </div>
  );
}

export default FullReportTab;
