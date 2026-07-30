import { useState, useMemo } from 'react';
import { ComposableMap, Geographies, Geography, Marker, Line } from 'react-simple-maps';

// Public, commonly-used world boundaries topojson, fetched by the browser
// at render time, not bundled into the app.
const GEO_URL = 'https://cdn.jsdelivr.net/npm/world-atlas@2/countries-110m.json';

const MODE_COLORS = {
  'Sea Freight':     '#3E5C76',
  'Air Freight':     '#3F6B52',
  'Air Charter':     '#6B8E4E',
  'Express Courier': '#A13D3D',
  'Rail Freight':    '#8B6F3E',
};

// backend coordinates are [lat, lon] (standard geographic convention);
// react-simple-maps expects [longitude, latitude] for every coordinate
// prop, so every point gets flipped once here, in one place.
function toLonLat([lat, lon]) {
  return [lon, lat];
}

function NetworkGraphTab({ mapRoutes }) {
  const [activeIndex, setActiveIndex] = useState(null);

  const routes = useMemo(() => {
    if (!mapRoutes) return [];
    return mapRoutes
      .filter((r) => r.coordinates[r.origin_country] && r.coordinates[r.destination_country])
      .map((r, i) => ({
        ...r,
        id: i,
        originLonLat: toLonLat(r.coordinates[r.origin_country]),
        destLonLat: toLonLat(r.coordinates[r.destination_country]),
        transitPoints: r.transit_countries
          .filter((c) => r.coordinates[c])
          .map((c) => ({ name: c, lonLat: toLonLat(r.coordinates[c]) })),
      }));
  }, [mapRoutes]);

  if (!mapRoutes || routes.length === 0) {
    return <p className="stage-note">No route data to plot. Provide an origin, destination, and volume in the form.</p>;
  }

  // pick a reasonable centre point so the map doesn't default to a
  // 0,0-centred view when the actual shipment is somewhere else entirely
  const centre = routes[0].originLonLat;

  return (
    <div>
      <div className="graph-legend">
        {Object.entries(MODE_COLORS)
          .filter(([mode]) => routes.some((r) => r.mode === mode))
          .map(([mode, color]) => (
            <span key={mode}><span className="legend-dot" style={{ background: color }} /> {mode}</span>
          ))}
      </div>

      <div style={{ border: '1px solid var(--line)', background: '#EFEDE7', overflow: 'hidden' }}>
        <ComposableMap
          projection="geoEqualEarth"
          projectionConfig={{ scale: 160, center: centre }}
          width={800}
          height={420}
          style={{ width: '100%', height: 'auto' }}
        >
          <Geographies geography={GEO_URL}>
            {({ geographies }) =>
              geographies.map((geo) => (
                <Geography
                  key={geo.rsmKey}
                  geography={geo}
                  fill="#E3E0D8"
                  stroke="#D9D4C8"
                  strokeWidth={0.5}
                  style={{
                    default: { outline: 'none' },
                    hover: { outline: 'none' },
                    pressed: { outline: 'none' },
                  }}
                />
              ))
            }
          </Geographies>

          {routes.map((r) => {
            const isActive = activeIndex === r.id;
            const isDimmed = activeIndex !== null && !isActive;
            const color = MODE_COLORS[r.mode] || '#6B7280';
            return (
              <g key={r.id} opacity={isDimmed ? 0.25 : 1}>
                <Line
                  from={r.originLonLat}
                  to={r.destLonLat}
                  stroke={color}
                  strokeWidth={isActive ? 2.5 : 1.2}
                  strokeLinecap="round"
                  strokeDasharray={r.mode === 'Rail Freight' ? '4 2' : undefined}
                />
                {r.transitPoints.map((t) => (
                  <Marker key={t.name} coordinates={t.lonLat}>
                    <circle r={2.5} fill={color} stroke="white" strokeWidth={0.5} />
                  </Marker>
                ))}
              </g>
            );
          })}

          {/* origin/destination markers drawn once, on top of every route line */}
          <Marker coordinates={routes[0].originLonLat}>
            <circle r={4} fill="#16202E" stroke="white" strokeWidth={1} />
          </Marker>
          <Marker coordinates={routes[0].destLonLat}>
            <circle r={4} fill="#16202E" stroke="white" strokeWidth={1} />
          </Marker>
        </ComposableMap>
      </div>

      <p className="stage-note">
        Straight lines between origin and destination, not precise flight paths or shipping
        lanes. Small dots mark countries each route passes through; their exact sequence along
        the journey isn't implied. Click a row below to highlight that route.
      </p>

      <div className="chart-block">
        <h3>Routes ({routes.length})</h3>
        <table className="data-table">
          <thead>
            <tr>
              <th>Mode</th>
              <th>Variant</th>
              <th>Cost (USD)</th>
              <th>Transit</th>
              <th>Passes Through</th>
            </tr>
          </thead>
          <tbody>
            {routes.map((r) => (
              <tr
                key={r.id}
                onClick={() => setActiveIndex(activeIndex === r.id ? null : r.id)}
                style={{ cursor: 'pointer', background: activeIndex === r.id ? 'var(--steel-dim)' : undefined }}
              >
                <td>
                  <span className="legend-dot" style={{ background: MODE_COLORS[r.mode] || '#6B7280' }} />
                  {r.mode}
                </td>
                <td>{r.route_variant}</td>
                <td className="mono">${Number(r.total_cost_usd).toLocaleString()}</td>
                <td className="mono">{r.transit_days}d</td>
                <td>{r.transit_countries.length > 0 ? r.transit_countries.join(', ') : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default NetworkGraphTab;
