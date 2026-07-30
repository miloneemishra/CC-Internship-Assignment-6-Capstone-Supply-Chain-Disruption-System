"""
main.py

FastAPI backend for the Supply Chain Disruption Response System.
Wraps the LangGraph pipeline defined in pipeline.py and exposes it
over HTTP for the React frontend.

Tab 1 covers Sea Freight, Air Freight, Air Charter, Express Courier, and
Rail Freight only, tied to a specific origin/destination. Anything else
(trucking, warehouse issues, vague queries with no route) is redirected
to Tab 2's knowledge base lookup by the pipeline itself.

Folder layout expected (all in the same folder):
    main.py
    pipeline.py
    routing.py
    utils.py
    supply_chain_incidents_enriched.csv
    synthetic_routes.csv
    embeddings.npy
    faiss_index.bin
    node_coords.json
    .env   (GROQ_API_KEY, TAVILY_API_KEY)

Run locally with:
    uvicorn main:app --reload --port 8000

Endpoints:
    GET  /api/health               simple check that the server and data loaded
    GET  /api/countries             real dataset countries, for the Origin/Destination dropdowns
    GET  /api/tab1/min-budget       cheapest real route option for a given origin/destination/volume
    POST /api/tab1/query            full Tab 1 pipeline (Sea/Air/Air Charter/Express/Rail only)
    GET  /api/tab1/report/{filename} download a generated PDF report
    POST /api/tab2/query             knowledge base lookup, no live intel (Tab 2)
"""

import os
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import pipeline
import routing


def _sanitize(obj):
    """
    retrieved_incidents comes straight from the pandas-backed metadata
    store, so individual values can be numpy.int64/float64, which the
    standard json module can't always serialize. This recursively
    converts any numpy scalars/arrays to plain Python types before a
    response goes out.
    """
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

app = FastAPI(
    title="Supply Chain Disruption Response System API",
    version="2.0.0",
)

# Allow the React dev server to call this API. Add your deployed
# frontend's URL here too once it's hosted (e.g. on Vercel).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",   # Create React App default
        "http://localhost:5173",   # Vite default
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REQUEST / RESPONSE MODELS ─────────────────────────────────────────────────

class Tab1Request(BaseModel):
    query: str = Field(..., description="Free-text description of the shipment disruption, ideally naming a region, port, or airport")
    user_origin: Optional[str] = None
    user_destination: Optional[str] = None
    user_mode: Optional[str] = Field(None, description="Sea Freight, Air Freight, Air Charter, Express Courier, or Rail Freight")
    user_volume: Optional[int] = None
    user_cargo_value: Optional[float] = None
    user_freight_cost: Optional[float] = None
    # optional: a specific region/country/port/airport the user believes
    # is disrupted. Passed to Groq as context only, never used to filter
    # or exclude any route option upstream.
    user_disrupted_location: Optional[str] = None
    filter_region: Optional[str] = None
    filter_category: Optional[str] = None
    filter_severity: Optional[str] = None


class Tab2Request(BaseModel):
    query: str = Field(..., description="Free-text incident knowledge base query")


# ── ENDPOINTS ──────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health_check():
    """Confirms the server is up and utils.py's data loaded correctly."""
    return {
        "status": "ok",
        "dataset_rows": len(pipeline.df),
        "faiss_vectors": pipeline.index.ntotal,
    }


@app.get("/api/countries")
def list_countries():
    """
    Every country that actually appears in the dataset, for populating the
    Origin/Destination dropdowns in the frontend. Constraining the form to
    these exact values removes the class of bug where a typo or different
    capitalisation silently matches nothing downstream.
    """
    return {"countries": sorted(pipeline.ALL_COUNTRIES)}


@app.get("/api/tab1/min-budget")
def min_budget_estimate(origin: str, destination: str, volume: int):
    """
    The cheapest real route option currently available for this origin,
    destination, and volume, across Sea, Air, Air Charter, Express
    Courier, and Rail Freight. Shown to the user before they commit to
    a budget figure, purely informational, not a feasibility gate,
    since there's no hard optimiser here anymore to be infeasible against.
    """
    try:
        result = routing.get_minimum_budget(origin, destination, volume)
        if result is None:
            return _sanitize({
                "minimum_cost_usd": None,
                "mode": None,
                "note": f"No route data available from {origin} to {destination}.",
            })
        return _sanitize(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/tab1/query")
def run_tab1_endpoint(payload: Tab1Request):
    """
    Runs the full Tab 1 (Logistics Disruption Hub) pipeline: query parsing,
    RAG retrieval, real route lookup (Sea/Air/Air Charter/Express/Rail
    only), live web/weather/port/FX intelligence, prescriptive analysis
    (Groq judges route risk itself from the live data), and PDF generation.

    Only for: Shipment Delay, Route Disruption, Transportation Failure,
    Delivery Failure, Damaged Goods. Anything else gets redirected to
    Tab 2 by the pipeline itself.
    """
    try:
        result = pipeline.run_tab1(
            query=payload.query,
            user_origin=payload.user_origin,
            user_destination=payload.user_destination,
            user_mode=payload.user_mode,
            user_volume=payload.user_volume,
            user_cargo_value=payload.user_cargo_value,
            user_freight_cost=payload.user_freight_cost,
            user_disrupted_location=payload.user_disrupted_location,
            filter_region=payload.filter_region,
            filter_category=payload.filter_category,
            filter_severity=payload.filter_severity,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {str(e)}")

    # real map data: for every route option, the actual lat/lon of its
    # origin, destination, and transit countries, so the frontend can
    # draw real lines on a real world map, not an abstract node graph
    route_options = result.get("route_options")
    map_routes = []
    if route_options and not isinstance(route_options, dict):
        for opt in route_options:
            coords = routing.get_route_coordinates(
                payload.user_origin, payload.user_destination, opt["transit_countries"]
            )
            if payload.user_origin in coords and payload.user_destination in coords:
                map_routes.append({
                    "mode":               opt["mode"],
                    "route_variant":      opt["route_variant"],
                    "total_cost_usd":     opt["total_cost_usd"],
                    "transit_days":       opt["transit_days"],
                    "origin_country":     payload.user_origin,
                    "destination_country": payload.user_destination,
                    "transit_countries":  opt["transit_countries"],
                    "coordinates":        coords,  # {country_name: [lat, lon]}
                })

    return _sanitize({
        "incident_category":     result.get("incident_category"),
        "extracted_region":      result.get("extracted_region"),
        "extracted_countries":   result.get("extracted_countries"),
        "extracted_ports":       result.get("extracted_ports"),
        "alternative_ports":     result.get("alternative_ports"),
        "retrieved_incidents":   result.get("retrieved_incidents"),
        "map_routes":            map_routes,
        "kpis":                  result.get("kpis"),
        "route_options":         result.get("route_options"),
        "weather_data":          result.get("weather_data"),
        "port_status_data":      result.get("port_status_data"),
        "fx_data":               result.get("fx_data"),
        "web_search_results":    result.get("web_search_results"),
        "prescriptive_analysis": result.get("prescriptive_analysis"),
        "pdf_filename":          result.get("pdf_content"),
        "errors":                result.get("errors"),
    })


@app.get("/api/tab1/report/{filename}")
def download_report(filename: str):
    """Downloads a previously generated PDF report by filename."""
    # only allow the exact filename pattern the pipeline generates,
    # to avoid any path traversal via the URL
    if not filename.startswith("disruption_report_") or not filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid report filename.")

    if not os.path.exists(filename):
        raise HTTPException(status_code=404, detail="Report not found. It may have already been generated in a different session.")

    return FileResponse(
        path=filename,
        media_type="application/pdf",
        filename=filename,
    )


@app.post("/api/tab2/query")
def run_tab2_endpoint(payload: Tab2Request):
    """
    Runs the Tab 2 (Incident Knowledge Base) pipeline: RAG lookup only,
    no live intelligence, no route lookup, no PDF. For every category
    outside the five logistics disruption types Tab 1 handles, and for
    anything Tab 1 redirects here (trucking, warehouse issues, vague
    queries with no specific region/port/airport).
    """
    try:
        initial_state = {
            "query":               payload.query,
            "retrieved_incidents": None,
            "kpis":                None,
            "final_response":      None,
            "errors":              None,
        }
        final_state = pipeline.tab2_app.invoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {str(e)}")

    return {
        "kpis":             final_state.get("kpis"),
        "final_response":   final_state.get("final_response"),
        "errors":            final_state.get("errors"),
    }