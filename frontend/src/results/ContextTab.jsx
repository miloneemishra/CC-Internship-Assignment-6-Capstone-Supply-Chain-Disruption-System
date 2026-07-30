function ContextTab({ result }) {
  const hasIntel = result.weather_data || result.port_status_data || result.fx_data || result.web_search_results;
  if (!hasIntel) {
    return <p className="stage-note">No live intelligence available for this category.</p>;
  }

  return (
    <div>
      {result.weather_data && (
        <div className="intel-block">
          <h3>Weather Conditions</h3>
          <p className="prose mono">{result.weather_data}</p>
        </div>
      )}

      {result.port_status_data && (
        <div className="intel-block">
          <h3>Port Status</h3>
          <p className="prose">{result.port_status_data}</p>
        </div>
      )}

      {result.fx_data && (
        <div className="intel-block">
          <h3>FX Impact</h3>
          <p className="prose mono">{result.fx_data}</p>
        </div>
      )}

      {result.web_search_results && (
        <div className="intel-block">
          <h3>Recent News</h3>
          <p className="prose">{result.web_search_results}</p>
        </div>
      )}
    </div>
  );
}

export default ContextTab;
