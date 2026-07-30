import { useState } from 'react';
import IncidentsTab from './results/IncidentsTab';
import ContextTab from './results/ContextTab';
import NetworkGraphTab from './results/NetworkGraphTab';
import OptimizationTab from './results/OptimizationTab';
import RecommendationsTab from './results/RecommendationsTab';
import FullReportTab from './results/FullReportTab';
import './ResultsDashboard.css';

const SUBTABS = [
  { key: 'incidents',       label: 'Retrieved Incidents' },
  { key: 'context',         label: 'Real-time Context' },
  { key: 'graph',           label: 'Route Map' },
  { key: 'optimization',    label: 'Route Options' },
  { key: 'recommendations', label: 'AI Recommendations' },
  { key: 'report',          label: 'Full Report' },
];

function ResultsDashboard({ result }) {
  const [active, setActive] = useState('incidents');

  return (
    <div className="results-dashboard">
      <nav className="subtab-switcher">
        {SUBTABS.map((t) => (
          <button
            key={t.key}
            className={active === t.key ? 'subtab-btn active' : 'subtab-btn'}
            onClick={() => setActive(t.key)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      <div className="subtab-content">
        {active === 'incidents' && <IncidentsTab incidents={result.retrieved_incidents} />}
        {active === 'context' && <ContextTab result={result} />}
        {active === 'graph' && <NetworkGraphTab mapRoutes={result.map_routes} />}
        {active === 'optimization' && <OptimizationTab routeOptions={result.route_options} />}
        {active === 'recommendations' && <RecommendationsTab result={result} />}
        {active === 'report' && <FullReportTab result={result} />}
      </div>
    </div>
  );
}

export default ResultsDashboard;
