function RecommendationsTab({ result }) {
  if (!result.prescriptive_analysis) {
    return <p className="stage-note">No recommendation generated for this query.</p>;
  }

  return <p className="prose">{result.prescriptive_analysis}</p>;
}

export default RecommendationsTab;
