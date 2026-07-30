"""
routing.py

Replaces the PuLP-based optimisation model entirely for Tab 1. No hard
constraints, no infeasibility. Given an origin, destination, and volume,
this returns EVERY real route option (every mode, every named corridor
variant) as a plain list, each with its cost, transit time, and which
countries it actually passes through. Nothing here decides what's risky,
that judgement belongs to the prescriptive analyzer, reading this list
alongside live weather/port/news data.

Loads synthetic_routes.csv, generated separately by build_routes.py from
the real supply_chain_incidents_enriched.csv, kept entirely apart from
the incident dataset and the RAG/FAISS pipeline.
"""

import pandas as pd

TAB1_MODES = ['Sea Freight', 'Air Freight', 'Air Charter', 'Express Courier', 'Rail Freight']

# real, public capital-city coordinates: the 20 dataset countries plus the
# transit-only countries these routes can pass through but never ship
# to/from directly. Used by the frontend map to actually plot routes.
COUNTRY_COORDS = {
    'Australia':             (-35.28, 149.13),
    'Brazil':                (-15.79, -47.88),
    'Canada':                (45.42, -75.70),
    'China':                 (39.90, 116.41),
    'France':                (48.86, 2.35),
    'Germany':               (52.52, 13.41),
    'India':                 (28.61, 77.21),
    'Italy':                 (41.90, 12.50),
    'Japan':                 (35.68, 139.65),
    'Kenya':                 (-1.29, 36.82),
    'Mexico':                (19.43, -99.13),
    'Netherlands':           (52.37, 4.90),
    'Poland':                (52.23, 21.01),
    'Saudi Arabia':          (24.71, 46.68),
    'Singapore':             (1.35, 103.82),
    'South Africa':          (-25.75, 28.19),
    'Spain':                 (40.42, -3.70),
    'United Arab Emirates':  (24.47, 54.37),
    'United Kingdom':        (51.51, -0.13),
    'United States':         (38.91, -77.04),
    # transit-only, never a shipment origin/destination
    'Russia':                (55.75, 37.62),
    'Belarus':               (53.90, 27.57),
    'Kazakhstan':            (51.17, 71.45),
    'Georgia':               (41.72, 44.79),
    'Azerbaijan':            (40.41, 49.87),
    'Uzbekistan':            (41.30, 69.24),
    'Turkey':                (39.93, 32.86),
    'Qatar':                 (25.29, 51.53),
    'Iran':                  (35.69, 51.39),
    'Egypt':                 (30.04, 31.24),
    'Yemen':                 (15.37, 44.19),
    'Panama':                (8.98, -79.52),
    'Chile':                 (-33.45, -70.67),
    'Indonesia':             (-6.21, 106.85),
    'Malaysia':              (3.14, 101.69),
}

_routes_df = None

def _load_routes():
    global _routes_df
    if _routes_df is None:
        _routes_df = pd.read_csv('synthetic_routes.csv')
    return _routes_df


def get_route_options(origin, destination, volume, modes=None):
    """
    Returns every real route option for this origin/destination, each
    with its total cost for this volume and its transit time. No
    filtering by budget or urgency here, no exclusions, every mode and
    every named corridor variant is returned. The caller (prescriptive
    analyzer) decides what to do with them.

    Returns a list of dicts, or an empty list if this exact country
    pair has no routes in synthetic_routes.csv at all.
    """
    df = _load_routes()
    allowed_modes = modes or TAB1_MODES

    matches = df[
        (df['origin_country'] == origin) &
        (df['destination_country'] == destination) &
        (df['shipment_mode'].isin(allowed_modes))
    ]

    if matches.empty:
        return []

    options = []
    for row in matches.itertuples():
        transit_list = [] if pd.isna(row.transit_countries_regions) or row.transit_countries_regions == '' \
            else [c.strip() for c in row.transit_countries_regions.split(',')]
        options.append({
            'mode':                 row.shipment_mode,
            'route_variant':        row.route_variant,
            'distance_km':          row.distance_km,
            'cost_per_unit_usd':    row.cost_per_unit_usd,
            'total_cost_usd':       round(row.cost_per_unit_usd * volume, 2),
            'transit_days':         row.transit_days,
            'data_source':          row.data_source,
            'transit_countries':    transit_list,
        })

    # sorted by cost ascending as a default display order only, this is
    # NOT a recommendation, the prescriptive analyzer makes that call
    options.sort(key=lambda o: o['total_cost_usd'])
    return options


def get_minimum_budget(origin, destination, volume, modes=None):
    """
    The cheapest real option available for this route, shown to the user
    before they commit to a budget. Unlike the old PuLP version, this
    isn't a hard feasibility floor for a solver, it's just the lowest
    number in the list, useful context, nothing more.
    """
    options = get_route_options(origin, destination, volume, modes)
    if not options:
        return None
    cheapest = options[0]
    return {
        'minimum_cost_usd': cheapest['total_cost_usd'],
        'mode':             cheapest['mode'],
        'route_variant':    cheapest['route_variant'],
    }


def get_route_coordinates(origin, destination, transit_countries):
    """
    Real lat/lon for the origin, destination, and any transit countries
    on this route, for the frontend map to actually draw the line.
    Skips any country this module doesn't have coordinates for rather
    than guessing.
    """
    coords = {}
    for country in [origin, destination] + list(transit_countries):
        if country in COUNTRY_COORDS:
            coords[country] = COUNTRY_COORDS[country]
    return coords