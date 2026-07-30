import pandas as pd
import numpy as np
import faiss
import networkx as nx
import json
import requests
import os
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
GROQ_API_URL = 'https://api.groq.com/openai/v1/chat/completions'

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print('Loading data...')
df         = pd.read_csv('supply_chain_incidents_enriched.csv')
embeddings = np.load('embeddings.npy')
index      = faiss.read_index('faiss_index.bin')
model      = SentenceTransformer('all-MiniLM-L6-v2')

with open('node_coords.json', 'r') as f:
    coords_data = json.load(f)
warehouse_coords = coords_data['warehouses']
country_coords   = coords_data['countries']

# ── LOOKUP DICTIONARIES ───────────────────────────────────────────────────────
warehouses = df['warehouse'].unique()
countries  = df['country'].unique()

dominant_mode = (
    df.groupby(['country', 'shipment_mode'])
    .size()
    .reset_index(name='count')
    .sort_values('count', ascending=False)
    .drop_duplicates(subset='country')
    .set_index('country')['shipment_mode']
    .to_dict()
)

all_modes = (
    df.groupby('country')['shipment_mode']
    .apply(lambda x: list(x.unique()))
    .to_dict()
)

incident_count = df['country'].value_counts().to_dict()

warehouse_country = (
    df.groupby('warehouse')['country']
    .agg(lambda x: x.value_counts().index[0])
    .to_dict()
)

# ── ROUTE DATA (used by get_avg_transit_time for the KPI dashboard) ────────────
print('Building route data...')
route_data = (
    df.groupby(['country', 'destination_country', 'shipment_mode'])
    .agg(
        avg_freight_cost = ('freight_cost_usd', 'mean'),
        avg_transit_days = ('transit_time_days', 'mean'),
        avg_delay_cost   = ('delay_cost_usd', 'mean'),
        avg_cargo_value  = ('cargo_value_usd', 'mean'),
        incident_count   = ('incident_id', 'count'),
        avg_volume       = ('shipment_volume_units', 'mean'),
    )
    .reset_index()
    .round(2)
)

# ── GEOGRAPHIC HELPERS ────────────────────────────────────────────────────────
COUNTRY_REGION = {
    'India':                'South Asia',
    'China':                'East Asia',
    'Japan':                'East Asia',
    'Singapore':            'Southeast Asia',
    'Germany':              'Western Europe',
    'France':               'Western Europe',
    'Italy':                'Western Europe',
    'Spain':                'Western Europe',
    'Netherlands':          'Western Europe',
    'Poland':               'Eastern Europe',
    'United Kingdom':       'United Kingdom',
    'United States':        'North America',
    'Canada':               'North America',
    'Mexico':               'Latin America',
    'Brazil':               'Latin America',
    'South Africa':         'Africa',
    'Kenya':                'Africa',
    'Saudi Arabia':         'Middle East',
    'United Arab Emirates': 'Middle East',
    'Australia':            'Australia Pacific',
}

# realistic modes per origin-destination region pair
# rail freight only exists where real rail corridors exist
# express courier is for parcels only, never bulk freight
def get_avg_transit_time(origin, destination, mode):
    """Get average transit time from route_data for a specific route and mode."""
    match = route_data[
        (route_data['country'] == origin) &
        (route_data['destination_country'] == destination) &
        (route_data['shipment_mode'] == mode)
    ]
    if not match.empty:
        return round(match['avg_transit_days'].values[0], 1)
    # fall back to mode average if no exact route match
    mode_match = route_data[route_data['shipment_mode'] == mode]
    if not mode_match.empty:
        return round(mode_match['avg_transit_days'].mean(), 1)
    return None

# ── QUERY PARSER LOOKUPS ──────────────────────────────────────────────────────
REGION_COUNTRIES = {
    'Middle East':        ['Saudi Arabia', 'United Arab Emirates'],
    'Africa':             ['South Africa', 'Kenya', 'Nigeria'],
    'Eastern Europe':     ['Poland'],
    'Western Europe':     ['Germany', 'France', 'Italy', 'Spain', 'Netherlands'],
    'North America':      ['United States', 'Canada', 'Mexico'],
    'South Asia':         ['India'],
    'East Asia':          ['China', 'Japan'],
    'Southeast Asia':     ['Singapore'],
    'Latin America':      ['Brazil', 'Mexico'],
    'Australia Pacific':  ['Australia'],
    'United Kingdom':     ['United Kingdom'],
}

PORT_BY_REGION = {
    'Middle East':        ['Jebel Ali Port', 'King Abdul Aziz Port', 'Abu Dhabi Port'],
    'Africa':             ['Durban Port', 'Mombasa Port', 'Cape Town Port'],
    'Eastern Europe':     ['Gdansk Port', 'Gdynia Port'],
    'Western Europe':     ['Rotterdam Port', 'Hamburg Port', 'Antwerp Port'],
    'North America':      ['Los Angeles Port', 'New York Port', 'Savannah Port'],
    'South Asia':         ['Nhava Sheva (Mumbai)', 'Mundra Port', 'Chennai Port'],
    'East Asia':          ['Shanghai Port', 'Shenzhen Port', 'Yokohama Port'],
    'Southeast Asia':     ['Singapore Port', 'Port Klang', 'Laem Chabang Port'],
    'Latin America':      ['Santos Port', 'Manzanillo Port', 'Veracruz Port'],
    'Australia Pacific':  ['Sydney Port', 'Melbourne Port'],
    'United Kingdom':     ['Felixstowe Port', 'Southampton Port'],
}

PORT_ALTERNATIVES = {
    'Jebel Ali Port':          ['Sohar Port', 'Saqr Port', 'Khor Fakkan Port'],
    'King Abdul Aziz Port':    ['Jeddah Islamic Port', 'Dammam Port'],
    'Abu Dhabi Port':          ['Sohar Port', 'Saqr Port'],
    'Shanghai Port':           ['Ningbo Port', 'Tianjin Port', 'Qingdao Port'],
    'Nhava Sheva (Mumbai)':    ['Mundra Port', 'Chennai Port', 'Cochin Port'],
    'Rotterdam Port':          ['Antwerp Port', 'Hamburg Port', 'Felixstowe Port'],
    'Singapore Port':          ['Port Klang', 'Tanjung Pelepas', 'Laem Chabang Port'],
    'Los Angeles Port':        ['Long Beach Port', 'Oakland Port', 'Seattle Port'],
    'Durban Port':             ['Cape Town Port', 'Port Elizabeth'],
    'Mombasa Port':            ['Dar es Salaam Port', 'Djibouti Port'],
    'Gdansk Port':             ['Gdynia Port', 'Hamburg Port'],
    'Felixstowe Port':         ['Southampton Port', 'London Gateway'],
}

SHIPMENT_MODE_KEYWORDS = {
    'Sea Freight':     ['sea freight', 'sea', 'ocean freight', 'ocean', 'container', 'vessel', 'maritime'],
    'Air Freight':     ['air freight', 'air', 'airfreight', 'cargo plane', 'air cargo'],
    'Air Charter':     ['air charter', 'charter flight', 'charter'],
    'Road Transport':  ['road', 'truck', 'road transport', 'trucking', 'lorry'],
    'FTL':             ['ftl', 'full truck', 'full truckload'],
    'LTL':             ['ltl', 'less than truck', 'partial load'],
    'Rail Freight':    ['rail', 'train', 'rail freight', 'railway'],
    'Express Courier': ['express', 'courier', 'dhl', 'fedex', 'ups', 'parcel'],
    'Multimodal':      ['multimodal', 'multi-modal', 'combined transport'],
}

CATEGORY_KEYWORDS = {
    'Shipment Delay':         ['shipment delay', 'delayed shipment', 'late delivery', 'shipment late',
                                'delay in shipment', 'delayed', 'delays', 'held up', 'backlog'],
    'Route Disruption':       ['route disruption', 'route blocked', 'route closure', 'reroute', 'corridor blocked',
                                'congestion', 'port congestion', 'blocked', 'closure', 'closed', 'disrupted route'],
    'Transportation Failure': ['transportation failure', 'transport failure', 'vehicle breakdown', 'carrier failure',
                                'typhoon', 'storm', 'hurricane', 'cyclone', 'severe weather', 'weather disruption'],
    'Delivery Failure':       ['delivery failure', 'failed delivery', 'non-delivery', 'missed delivery'],
    'Damaged Goods':          ['damaged goods', 'cargo damage', 'goods damaged', 'damaged cargo', 'goods lost'],
    'Customs Issue':          ['customs', 'clearance', 'import duty', 'customs delay', 'customs hold'],
    'Compliance Issue':       ['compliance', 'regulatory', 'violation', 'audit', 'non-compliance'],
    'Inventory Shortage':     ['inventory shortage', 'stock shortage', 'out of stock', 'stockout'],
    'Supplier Delay':         ['supplier delay', 'supplier late', 'vendor delay', 'supplier issue'],
    'Quality Issue':          ['quality', 'defect', 'quality control', 'inspection failure', 'product quality'],
    'Warehouse Issue':        ['warehouse', 'storage issue', 'warehouse problem', 'facility issue'],
    'System Outage':          ['system outage', 'system down', 'it failure', 'wms', 'system failure'],
    'Documentation Error':    ['documentation', 'paperwork', 'wrong documents', 'missing docs', 'document error'],
    'Packaging Issue':        ['packaging', 'packing issue', 'damaged packaging', 'improper packaging'],
    'Procurement Issue':      ['procurement', 'purchasing', 'sourcing issue', 'procurement delay'],
    'Demand Spike':           ['demand spike', 'surge in demand', 'demand surge', 'unexpected demand'],
    'Forecasting Error':      ['forecast', 'forecasting error', 'demand forecast', 'planning error'],
}

ALL_REGIONS   = list(REGION_COUNTRIES.keys())
ALL_COUNTRIES = list(set(c for cs in REGION_COUNTRIES.values() for c in cs))

def parse_query(query: str) -> dict:
    query_lower = query.lower()

    # extract region and countries
    matched_countries = []
    matched_region    = None
    for region in ALL_REGIONS:
        if region.lower() in query_lower:
            matched_countries.extend(REGION_COUNTRIES[region])
            matched_region = region
    for country in ALL_COUNTRIES:
        if country.lower() in query_lower:
            if country not in matched_countries:
                matched_countries.append(country)
    matched_countries = list(set(matched_countries))

    # extract ports from region lookup
    matched_ports = []
    if matched_region and matched_region in PORT_BY_REGION:
        matched_ports = PORT_BY_REGION[matched_region].copy()
    for country in matched_countries:
        for region, cs in REGION_COUNTRIES.items():
            if country in cs and region in PORT_BY_REGION:
                for port in PORT_BY_REGION[region]:
                    if port not in matched_ports:
                        matched_ports.append(port)

    # extract shipment mode
    matched_mode = None
    for mode, keywords in SHIPMENT_MODE_KEYWORDS.items():
        if any(kw in query_lower for kw in keywords):
            matched_mode = mode
            break

    # get alternative ports, excluding already-listed ports
    key_ports_set = set(matched_ports[:3])
    alt_ports = []
    for port in matched_ports[:2]:
        if port in PORT_ALTERNATIVES:
            for ap in PORT_ALTERNATIVES[port]:
                if ap not in key_ports_set and ap not in alt_ports:
                    alt_ports.append(ap)

    # classify incident category from query
    # checks every category and keeps whichever matched keyword is the
    # LONGEST (most specific), rather than stopping at the first category
    # with any match at all. This matters because some categories
    # deliberately include short, generic trigger words (e.g. "delayed")
    # to catch real-world phrasing, and a generic word matching early
    # must not beat a more specific word (e.g. "warehouse", "system
    # outage") matching a later category for the same query. Dict
    # iteration order used to decide this by accident, which is what
    # caused "warehouse system outage causing delayed dispatch" to get
    # misclassified as Shipment Delay purely because that category
    # happens to be listed first and contains the generic word "delayed".
    matched_category  = None
    best_match_length = 0
    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in query_lower and len(kw) > best_match_length:
                matched_category  = category
                best_match_length = len(kw)

    return {
        'countries':         matched_countries if matched_countries else None,
        'ports':             matched_ports[:3] if matched_ports else None,
        'alternative_ports': alt_ports[:4] if alt_ports else None,
        'mode':              matched_mode,
        'region':            matched_region,
        'category':          matched_category,
    }

# ── SEVERITY PENALTY RATES (industry benchmark) ───────────────────────────────
# source: standard supply chain penalty clause benchmarks
# used for delay cost estimation only, clearly labelled as estimate in report
SEVERITY_PENALTY_RATE = {
    'Critical': 0.020,
    'High':     0.012,
    'Medium':   0.007,
    'Low':      0.003,
}

# ── METADATA STORE ────────────────────────────────────────────────────────────
print('Building metadata store...')
metadata = []
for idx, row in df.iterrows():
    metadata.append({
        'idx':                      idx,
        'incident_id':              row['incident_id'],
        'incident_category':        row['incident_category'],
        'severity':                 row['severity'],
        'severity_score':           row['severity_score'],
        'region':                   row['region'],
        'country':                  row['country'],
        'destination_country':      row['destination_country'],
        'origin_port':              row['origin_port'],
        'destination_port':         row['destination_port'],
        'warehouse':                row['warehouse'],
        'shipment_mode':            row['shipment_mode'],
        'supplier_name':            row['supplier_name'],
        'supplier_country':         row['supplier_country'],
        'policy_reference':         row['policy_reference'],
        'resolution_days':          row['resolution_days'],
        'resolution_effectiveness': row['resolution_effectiveness'],
        'incident_description':     row['incident_description'],
        'root_cause':               row['root_cause'],
        'resolution_summary':       row['resolution_summary'],
        'corrective_action':        row['corrective_action'],
        'created_date':             row['created_date'],
        'resolved_date':            row['resolved_date'],
        'shipment_volume_units':    row['shipment_volume_units'],
        'cargo_value_usd':          row['cargo_value_usd'],
        'freight_cost_usd':         row['freight_cost_usd'],
        'delay_cost_usd':           row['delay_cost_usd'],
        'transit_time_days':        row['transit_time_days'],
        'disruption_tier':          row['disruption_tier'],
    })

# ── NETWORKX GRAPH ────────────────────────────────────────────────────────────
print('Building graph...')
G = nx.DiGraph()

for w in warehouses:
    coords = warehouse_coords.get(w)
    if coords:
        G.add_node(w, node_type='warehouse', lat=coords[0], lon=coords[1])

for c in countries:
    coords = country_coords.get(c)
    if coords:
        G.add_node(c, node_type='country', lat=coords[0], lon=coords[1])

dest_countries = df['destination_country'].unique()
for c in dest_countries:
    if c not in G:
        coords = country_coords.get(c)
        if coords:
            G.add_node(c, node_type='country', lat=coords[0], lon=coords[1])

warehouse_country_edges = (
    df.groupby(['warehouse', 'country', 'shipment_mode'])
    .size()
    .reset_index(name='count')
)
for _, row in warehouse_country_edges.iterrows():
    if row['warehouse'] in G and row['country'] in G:
        G.add_edge(row['warehouse'], row['country'],
                   shipment_mode=row['shipment_mode'],
                   weight=row['count'],
                   edge_type='warehouse_to_origin')

trade_lane_edges = (
    df.groupby(['country', 'destination_country', 'shipment_mode'])
    .agg(
        incident_count   = ('incident_id', 'count'),
        avg_freight_cost = ('freight_cost_usd', 'mean'),
        avg_transit_days = ('transit_time_days', 'mean'),
        avg_cargo_value  = ('cargo_value_usd', 'mean'),
        avg_delay_cost   = ('delay_cost_usd', 'mean'),
    )
    .reset_index()
)
for _, row in trade_lane_edges.iterrows():
    if row['country'] in G and row['destination_country'] in G:
        G.add_edge(row['country'], row['destination_country'],
                   shipment_mode=row['shipment_mode'],
                   weight=row['incident_count'],
                   avg_freight_cost=round(row['avg_freight_cost'], 2),
                   avg_transit_days=round(row['avg_transit_days'], 1),
                   avg_cargo_value=round(row['avg_cargo_value'], 2),
                   avg_delay_cost=round(row['avg_delay_cost'], 2),
                   edge_type='trade_lane')

# ── RETRIEVAL FUNCTION ────────────────────────────────────────────────────────
def retrieve_incidents(query, top_k=10, filter_region=None,
                       filter_category=None, filter_severity=None):
    query_embedding = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_embedding)
    search_k = top_k * 10
    scores, indices = index.search(query_embedding.astype(np.float32), search_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        item = metadata[idx].copy()
        item['similarity_score'] = round(float(score), 4)
        if filter_region and item['region'] != filter_region:
            continue
        if filter_category and item['incident_category'] != filter_category:
            continue
        if filter_severity and item['severity'] != filter_severity:
            continue
        results.append(item)
        if len(results) == top_k:
            break
    return results

# ── KPI CALCULATOR ────────────────────────────────────────────────────────────
# KPIs are calculated from a mix of:
# - RAG results (resolution days, severity patterns, effectiveness)
# - User inputs (cargo value, freight cost, shipment volume)
# - Route data (transit time for specific route and mode)
# Financial figures from user inputs are clearly labelled as user-provided in the report

def calculate_kpis(results, user_cargo_value=None, user_freight_cost=None,
                   user_volume=None, origin=None, destination=None, mode=None):
    if not results:
        return {}

    # from RAG: resolution time benchmark
    avg_resolution = sum(r['resolution_days'] for r in results) / len(results)

    # from RAG: severity benchmark
    avg_severity    = sum(r['severity_score'] for r in results) / len(results)
    severity_counts = {}
    for r in results:
        severity_counts[r['severity']] = severity_counts.get(r['severity'], 0) + 1
    dominant_severity = max(severity_counts, key=severity_counts.get)

    # from RAG: effectiveness breakdown
    eff_counts = {}
    for r in results:
        eff_counts[r['resolution_effectiveness']] = eff_counts.get(
            r['resolution_effectiveness'], 0) + 1

    # from route_data: normal transit time for this specific route and mode
    avg_transit_time = None
    if origin and destination and mode:
        avg_transit_time = get_avg_transit_time(origin, destination, mode)

    # delay ratio: only meaningful if we have transit time
    delay_ratio = None
    if avg_transit_time and avg_transit_time > 0:
        delay_ratio = round(avg_resolution / avg_transit_time, 2)

    # from RAG: disruption tier benchmark
    tier_counts = {}
    for r in results:
        t = r.get('disruption_tier', 'Unknown')
        tier_counts[t] = tier_counts.get(t, 0) + 1
    dominant_tier = max(tier_counts, key=tier_counts.get) if tier_counts else 'Unknown'

    # total delay cost: only calculate if user provided cargo value
    # formula: cargo_value * penalty_rate * avg_resolution_days
    # clearly labelled as estimate based on industry standard penalty rates
    total_delay_cost = None
    if user_cargo_value:
        penalty_rate     = SEVERITY_PENALTY_RATE.get(dominant_severity, 0.007)
        total_delay_cost = round(user_cargo_value * penalty_rate * avg_resolution, 2)

    kpis = {
        # from RAG
        'benchmark_resolution_days':  round(avg_resolution, 1),
        'benchmark_severity':         dominant_severity,
        'avg_severity_score':         round(avg_severity, 2),
        'dominant_disruption_tier':   dominant_tier,
        'resolution_effectiveness':   eff_counts,
        'total_incidents_analysed':   len(results),
    }

    # from route_data (only if route is known)
    if avg_transit_time is not None:
        kpis['normal_transit_days'] = avg_transit_time
    if delay_ratio is not None:
        kpis['delay_ratio'] = f'{delay_ratio}x normal transit'

    # from user inputs (only if provided)
    if user_cargo_value:
        kpis['cargo_value_usd'] = f'${user_cargo_value:,.0f}'
    if user_freight_cost:
        kpis['current_freight_cost_usd'] = f'${user_freight_cost:,.0f}'
    if user_volume:
        kpis['shipment_volume_units'] = f'{user_volume:,} units'
    if total_delay_cost:
        kpis['estimated_delay_cost_usd'] = f'${total_delay_cost:,.0f} (estimate: {dominant_severity} severity penalty rate x {round(avg_resolution,1)} days benchmark)'

    return kpis

# ── GRAPH CONTEXT ─────────────────────────────────────────────────────────────
def get_graph_context(results):
    affected_origins      = list(set(r['country'] for r in results))
    affected_destinations = list(set(r['destination_country'] for r in results))

    lines = []
    lines.append('NOTE: The following context is derived from historically similar incidents.')
    lines.append('These are pattern-based benchmarks, not the specific affected routes for this query.')
    lines.append(f'Historical incident origins: {", ".join(affected_origins)}')
    lines.append(f'Historical incident destinations: {", ".join(affected_destinations)}')

    for origin in affected_origins[:2]:
        if origin not in G:
            continue
        trade_partners = list(set(
            v for u, v, d in G.edges(origin, data=True)
            if d.get('edge_type') == 'trade_lane'
        ))
        if trade_partners:
            lines.append(f'{origin} trade lanes connect to: {", ".join(trade_partners[:5])}')

    return '\n'.join(lines)

# ── GROQ CALL ─────────────────────────────────────────────────────────────────
def call_groq(context, system_prompt, max_tokens=1500):
    payload = {
        'model': 'llama-3.3-70b-versatile',
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user',   'content': context}
        ],
        'temperature': 0.3,
        'max_tokens':  max_tokens,
    }
    headers = {
        'Authorization': f'Bearer {GROQ_API_KEY}',
        'Content-Type':  'application/json',
    }
    response = requests.post(GROQ_API_URL, json=payload, headers=headers)
    if response.status_code == 200:
        return response.json()['choices'][0]['message']['content']
    else:
        return f'API error: {response.status_code} - {response.text}'