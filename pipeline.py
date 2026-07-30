"""
pipeline.py

All LangGraph agents, the compiled Tab 1 (tab1_app) and Tab 2 (tab2_app)
graphs, and the run_tab1() helper for the Supply Chain Disruption
Response System.

This file must sit in the same folder as utils.py, the dataset,
embeddings.npy, faiss_index.bin, and node_coords.json
(CC Internship Capstone Project folder), since utils.py loads those
on import.

Ported from phase2_langgraph.ipynb so it can be imported as a normal
Python module by main.py (FastAPI can't import a .ipynb directly).
Behaviour is identical to the notebook version, this file has no
logic changes, only the notebook's own test call at the bottom was
removed so importing this module doesn't trigger a live Groq/Tavily
run on every server startup.
"""

from typing import TypedDict, Optional, List, Dict, Any, Union
from langgraph.graph import StateGraph, END, START
import requests
import os
import json
import time
import utils
import routing
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY   = os.getenv('GROQ_API_KEY')
TAVILY_API_KEY = os.getenv('TAVILY_API_KEY')

from utils import (
    df, index, metadata, model, G, route_data,
    warehouse_country, dominant_mode, all_modes, incident_count,
    country_coords, PORT_BY_REGION, PORT_ALTERNATIVES,
    REGION_COUNTRIES, ALL_REGIONS, ALL_COUNTRIES,
    SEVERITY_PENALTY_RATE, COUNTRY_REGION,
    retrieve_incidents, calculate_kpis, get_graph_context, call_groq,
    parse_query,
)

print('All imports done')

class AgentState(TypedDict):
    # user query (text, drives RAG and all intel agents)
    query:                  str
    filter_region:          Optional[str]
    filter_category:        Optional[str]
    filter_severity:        Optional[str]

    # user form inputs
    # these are None if the user did not provide them
    user_origin:            Optional[str]
    user_destination:       Optional[str]
    user_mode:              Optional[str]
    user_volume:            Optional[int]
    user_cargo_value:       Optional[float]
    user_freight_cost:      Optional[float]
    # optional: a specific region/country/port/airport the user says is
    # disrupted, passed straight to the prescriptive analyzer as context,
    # not used to filter or exclude anything upstream
    user_disrupted_location: Optional[str]

    # query parser output
    extracted_countries:    Optional[List[str]]
    extracted_ports:        Optional[List[str]]
    extracted_mode:         Optional[str]
    extracted_region:       Optional[str]
    alternative_ports:      Optional[List[str]]

    # retrieval agent output (historical patterns only)
    retrieved_incidents:    Optional[List[Dict[str, Any]]]
    kpis:                   Optional[Dict[str, Any]]
    graph_context:          Optional[str]
    incident_category:      Optional[str]
    incident_summary:       Optional[str]

    # routing agent output: every real route option for this origin/
    # destination (sea, air, air charter, express, rail only), or a dict
    # with an 'error' key if none could be found. No option is ever
    # pre-excluded here, that judgement belongs to the prescriptive
    # analyzer, reading this alongside live weather/port/news data.
    route_options:          Optional[Union[List[Dict[str, Any]], Dict[str, str]]]

    # specialist agent outputs
    web_search_results:     Optional[str]
    weather_data:           Optional[str]
    port_status_data:       Optional[str]
    fx_data:                Optional[str]

    # prescriptive analyzer output
    prescriptive_analysis:  Optional[str]

    # final outputs
    final_response:         Optional[str]
    pdf_content:            Optional[str]

    # routing and errors
    agents_to_call:         Optional[List[str]]
    errors:                 Optional[Dict[str, str]]

print('AgentState defined')

def query_parser_node(state: AgentState) -> AgentState:
    print('Running query parser...')
    try:
        parsed = parse_query(state['query'])
        state['extracted_countries'] = parsed['countries']
        state['extracted_ports']     = parsed['ports']
        state['extracted_mode']      = parsed['mode']
        state['extracted_region']    = parsed['region']
        state['alternative_ports']   = parsed['alternative_ports']

        # set category from query text
        # this takes priority over FAISS retrieval category
        if parsed.get('category'):
            state['incident_category'] = parsed['category']
            print(f'Category from query text: {parsed["category"]}')

        # if user provided origin/destination/mode in form but not extracted from query,
        # use those as fallback for extracted fields
        if not state.get('extracted_mode') and state.get('user_mode'):
            state['extracted_mode'] = state['user_mode']

        print(f'Region: {parsed["region"]} | Countries: {parsed["countries"]} | '
              f'Ports: {parsed["ports"]} | Mode: {parsed["mode"]} | '
              f'Category: {parsed.get("category")}')

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['query_parser'] = str(e)
    return state

print('Query parser node defined')

def retrieval_agent(state: AgentState) -> AgentState:
    print('Running retrieval agent...')
    try:
        # filter by category if already set by query parser
        filter_cat = state.get('incident_category') if state.get('incident_category') else state.get('filter_category')

        results = retrieve_incidents(
            query           = state['query'],
            top_k           = 10,
            filter_region   = state.get('filter_region'),
            filter_category = filter_cat,
            filter_severity = state.get('filter_severity'),
        )

        if not results:
            # try without category filter if category-filtered returns nothing
            results = retrieve_incidents(query=state['query'], top_k=10)

        if not results:
            state['errors']              = state.get('errors') or {}
            state['errors']['retrieval'] = 'No results found'
            state['retrieved_incidents'] = []
            return state

        # only set category from retrieval if query parser did not already set it
        if not state.get('incident_category'):
            cat_counts = {}
            for r in results:
                cat_counts[r['incident_category']] = cat_counts.get(r['incident_category'], 0) + 1
            state['incident_category'] = max(cat_counts, key=cat_counts.get)
            print(f'Category from retrieval: {state["incident_category"]}')
        else:
            print(f'Category already set by query parser: {state["incident_category"]}')

        # calculate KPIs using user inputs where available
        # and route data for transit time
        origin      = state.get('user_origin') or (state.get('extracted_countries') or [None])[0]
        destination = state.get('user_destination')
        mode        = state.get('user_mode') or state.get('extracted_mode')

        kpis = calculate_kpis(
            results          = results,
            user_cargo_value = state.get('user_cargo_value'),
            user_freight_cost= state.get('user_freight_cost'),
            user_volume      = state.get('user_volume'),
            origin           = origin,
            destination      = destination,
            mode             = mode,
        )

        graph_context = get_graph_context(results)

        # build incident summary using pattern data only
        # no ports or suppliers mentioned as operational facts
        policies    = list(set(r['policy_reference'] for r in results))[:5]
        root_causes = list(set(r['root_cause'] for r in results))[:3]
        high_eff    = [r for r in results if r['resolution_effectiveness'] == 'High']
        tiers       = list(set(r['disruption_tier'] for r in results))

        incident_summary = (
            f'Benchmark from {len(results)} similar historical incidents | '
            f'Category: {state["incident_category"]} | '
            f'Disruption tiers seen: {", ".join(tiers)} | '
            f'Common policies: {", ".join(policies)} | '
            f'High effectiveness resolutions: {len(high_eff)} of {len(results)}'
        )

        state['retrieved_incidents'] = results
        state['kpis']                = kpis
        state['graph_context']       = graph_context
        state['incident_summary']    = incident_summary

        print(f'Retrieved {len(results)} incidents | KPIs: {list(kpis.keys())}')

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['retrieval_agent'] = str(e)
        state['retrieved_incidents'] = []

    return state

print('Retrieval agent defined')

def routing_agent(state: AgentState) -> AgentState:
    print('Running routing agent...')
    try:
        category = state.get('incident_category', 'Unknown')

        # only run for logistics disruption categories; anything else
        # (warehouse, documentation, system outage, etc.) belongs in
        # Tab 2's knowledge base lookup instead
        logistics_categories = [
            'Shipment Delay', 'Route Disruption', 'Transportation Failure',
            'Delivery Failure', 'Damaged Goods'
        ]

        if category not in logistics_categories:
            print(f'Routing not applicable for {category}')
            state['route_options'] = {
                'error': (
                    f'Route lookup only runs for shipment disruptions (Shipment Delay, Route '
                    f'Disruption, Transportation Failure, Delivery Failure, Damaged Goods). This '
                    f'query was classified as "{category}", which is handled by the Incident '
                    f'Knowledge Base (Tab 2) instead.'
                )
            }
            return state

        origin      = state.get('user_origin')
        destination = state.get('user_destination')
        volume      = state.get('user_volume')

        if not origin or not destination:
            print('No origin/destination provided by user.')
            state['route_options'] = {
                'error': 'Origin and destination required to look up route options. Please provide these in the form.'
            }
            return state

        if not volume:
            print('No volume provided by user.')
            state['route_options'] = {
                'error': 'Shipment volume required to calculate route costs. Please provide this in the form.'
            }
            return state

        print(f'Looking up routes: {origin} -> {destination} | volume: {volume:,}')

        options = routing.get_route_options(origin, destination, volume)

        if not options:
            print('No route options found for this origin-destination pair.')
            state['route_options'] = {
                'error': (
                    f'No route data available from {origin} to {destination} for Sea, Air, Air '
                    f'Charter, Express Courier, or Rail Freight. This exact country pair may not '
                    f'be covered in the route dataset.'
                )
            }
            return state

        state['route_options'] = options
        print(f'Found {len(options)} route options across '
              f'{len(set(o["mode"] for o in options))} modes')

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['routing_agent'] = str(e)
        state['route_options'] = None

    return state

print('Routing agent defined')

TAB1_CATEGORIES = [
    'Shipment Delay', 'Route Disruption', 'Transportation Failure',
    'Delivery Failure', 'Damaged Goods'
]

ROUTING_MAP = {
    'Shipment Delay':         ['web_search_agent', 'weather_agent', 'port_status_agent'],
    'Route Disruption':       ['web_search_agent', 'weather_agent', 'port_status_agent'],
    'Damaged Goods':          ['web_search_agent', 'weather_agent', 'port_status_agent'],
    'Transportation Failure': ['web_search_agent', 'weather_agent', 'port_status_agent'],
    'Delivery Failure':       ['web_search_agent', 'weather_agent'],
}

def supervisor(state: AgentState) -> AgentState:
    print('Running supervisor...')
    category       = state.get('incident_category', 'Unknown')
    agents_to_call = ROUTING_MAP.get(category, ['web_search_agent'])
    print(f'Category: {category} | Agents: {agents_to_call}')
    state['agents_to_call'] = agents_to_call
    return state

def supervisor_router(state: AgentState) -> str:
    agents = state.get('agents_to_call', [])
    if not agents:
        return 'fx_agent'
    return agents[0]

print('Supervisor defined')

def web_search_agent(state: AgentState) -> AgentState:
    print('Running web search agent...')
    try:
        from tavily import TavilyClient
        client   = TavilyClient(api_key=TAVILY_API_KEY)
        query    = state.get('query', '')
        category = state.get('incident_category', '')
        region   = state.get('extracted_region', '')
        mode     = state.get('extracted_mode', '')

        # targeted search using actual query text plus category
        search_query = f'{query} {category} 2025 2026'

        response = client.search(
            query          = search_query,
            max_results    = 8,
            search_depth   = 'advanced',
            time_range     = 'week',
            include_domains = [
    'bbc.com',
    'bbc.co.uk',
    'apnews.com',
    'theguardian.com',
    'reuters.com',
    'supplychaindive.com',
    'hellenicshippingnews.com',
    'gcaptain.com',
    'porttechnology.org',
    'seatrade-maritime.com',
    'logisticsmgmt.com',
    'supplychainbrain.com',
    'freightwaves.com',
    'joc.com',
    'splash247.com',
    'maritime-executive.com',
    'theloadstar.com',
    'ajot.com',
]
        )

        # also get a synthesised answer from Tavily for additional context
        # uses the same free-source domain list as the main search above
        answer_response = client.search(
            query        = search_query,
            max_results  = 3,
            search_depth = 'advanced',
            topic          = 'news',
            days           = 7,
            include_answer = True,
            include_domains = [
                'bbc.com', 'bbc.co.uk', 'apnews.com', 'theguardian.com', 'reuters.com',
                'supplychaindive.com', 'hellenicshippingnews.com', 'gcaptain.com',
                'porttechnology.org', 'seatrade-maritime.com', 'logisticsmgmt.com',
                'supplychainbrain.com', 'freightwaves.com', 'joc.com', 'splash247.com',
                'maritime-executive.com', 'theloadstar.com', 'ajot.com',
            ],
        )

        results_text = []

        # add synthesised answer first if available
        if answer_response.get('answer'):
            results_text.append(f'INTELLIGENCE SUMMARY:\n{answer_response["answer"]}\n')

        # add individual articles with longer extracts
        for r in response.get('results', []):
            pub_date = r.get('published_date', 'Unknown date')
            content  = r.get('content', '')
            results_text.append(
                f'Source: {r["url"]}\n'
                f'Title: {r["title"]}\n'
                f'Published: {pub_date}\n'
                f'Content: {content[:1500]}\n'
            )

        state['web_search_results'] = '\n---\n'.join(results_text) if results_text else 'No results found.'
        print(f'Web search: {len(response.get("results", []))} articles for: {search_query}')

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['web_search_agent'] = str(e)
        state['web_search_results'] = 'Web search unavailable.'

    return state

def web_search_router(state: AgentState) -> str:
    agents = state.get('agents_to_call', [])
    if 'weather_agent' in agents:
        return 'weather_agent'
    elif 'port_status_agent' in agents:
        return 'port_status_agent'
    return 'fx_agent'

print('Web search agent defined')

def weather_agent(state: AgentState) -> AgentState:
    print('Running weather agent...')
    try:
        # use ONLY query-extracted countries, not retrieved incident countries
        countries_to_check = state.get('extracted_countries') or []
        if not countries_to_check:
            state['weather_data'] = 'No countries identified from query.'
            return state

        print(f'Checking weather for: {countries_to_check}')
        weather_lines = []

        for country in countries_to_check[:3]:
            coords = country_coords.get(country)
            if not coords:
                continue

            lat, lon = coords[0], coords[1]
            response = requests.get(
                'https://api.open-meteo.com/v1/forecast',
                params={
                    'latitude':      lat,
                    'longitude':     lon,
                    'current':       'temperature_2m,wind_speed_10m,precipitation,weather_code',
                    'forecast_days': 3,
                }
            )

            if response.status_code == 200:
                data    = response.json()
                current = data.get('current', {})
                temp    = current.get('temperature_2m', 'N/A')
                wind    = current.get('wind_speed_10m', 'N/A')
                precip  = current.get('precipitation', 'N/A')
                code    = current.get('weather_code', 0)

                if code >= 80:
                    condition, risk = 'Storms', 'HIGH RISK'
                elif code >= 70:
                    condition, risk = 'Snow', 'HIGH RISK'
                elif code >= 60:
                    condition, risk = 'Rain', 'MODERATE RISK'
                elif code >= 45:
                    condition, risk = 'Fog', 'MODERATE RISK'
                else:
                    condition, risk = 'Clear', 'LOW RISK'

                weather_lines.append(
                    f'{country}: {condition} | {risk} | '
                    f'Temp: {temp}C | Wind: {wind} km/h | Precipitation: {precip}mm'
                )
            else:
                weather_lines.append(f'{country}: weather data unavailable')

        state['weather_data'] = '\n'.join(weather_lines) if weather_lines else 'No weather data retrieved.'
        print(f'Weather data for {len(weather_lines)} countries')

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['weather_agent'] = str(e)
        state['weather_data'] = 'Weather data unavailable.'

    return state

def weather_router(state: AgentState) -> str:
    agents = state.get('agents_to_call', [])
    if 'port_status_agent' in agents:
        return 'port_status_agent'
    return 'fx_agent'

print('Weather agent defined')

def port_status_agent(state: AgentState) -> AgentState:
    print('Running port status agent...')
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=TAVILY_API_KEY)

        ports_to_check = state.get('extracted_ports') or []
        alt_ports      = state.get('alternative_ports') or []

        if not ports_to_check:
            state['port_status_data'] = 'No ports identified from query.'
            return state

        print(f'Searching port status for: {ports_to_check}')
        port_lines = []

        for port in ports_to_check[:3]:
            search_query = f'{port} congestion vessel delay operations 2025 2026'
            try:
                response = client.search(
                    query          = search_query,
                    max_results    = 3,
                    search_depth   = 'basic',
                    topic          = 'news',
                    days           = 7,
                    include_domains = [
                        'hellenicshippingnews.com',
                        'gcaptain.com',
                        'seatrade-maritime.com',
                        'porttechnology.org',
                        'maritime-executive.com',
                        'splash247.com',
                        'theloadstar.com',
                        'ajot.com',
                        'joc.com',
                    ],
                )

                results = response.get('results', [])
                if results:
                    port_lines.append(f'\n{port}:')
                    for r in results[:2]:
                        pub_date = r.get('published_date', '')
                        # show date if available, otherwise label as Recent
                        date_label = pub_date[:10] if pub_date and pub_date != 'Unknown date' else 'Recent'
                        content    = r.get('content', '')[:700]
                        port_lines.append(
                            f'  [{date_label}] {r["title"]}\n'
                            f'  {content}'
                        )
                else:
                    port_lines.append(f'{port}: No recent news found from maritime sources.')

            except Exception as e:
                port_lines.append(f'{port}: Search failed - {str(e)}')

        # list alternative ports, excluding any already listed as key ports
        if alt_ports:
            key_ports_set = set(ports_to_check)
            filtered_alts = [p for p in alt_ports if p not in key_ports_set]
            if filtered_alts:
                port_lines.append(
                    f'\nAlternative ports to consider if primary ports are congested: '
                    f'{", ".join(filtered_alts)}'
                )

        state['port_status_data'] = '\n'.join(port_lines) if port_lines else 'No port status data retrieved.'
        print(f'Port status retrieved for {len(ports_to_check)} ports')

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['port_status_agent'] = str(e)
        state['port_status_data'] = 'Port status data unavailable.'

    return state

def port_status_router(state: AgentState) -> str:
    return 'fx_agent'

print('Port status agent defined')

def fx_agent(state: AgentState) -> AgentState:
    print('Running FX agent...')
    try:
        route_options = state.get('route_options')

        # FX only meaningful when the routing agent found real options
        if not route_options or isinstance(route_options, dict):
            print('No valid route options. Skipping FX agent.')
            state['fx_data'] = None
            return state

        user_cargo_value = state.get('user_cargo_value')
        destination      = state.get('user_destination')
        if not destination:
            state['fx_data'] = None
            return state

        COUNTRY_CURRENCY = {
            'India':                'INR',
            'China':                'CNY',
            'Germany':              'EUR',
            'France':               'EUR',
            'Italy':                'EUR',
            'Spain':                'EUR',
            'Netherlands':          'EUR',
            'Poland':               'PLN',
            'United Kingdom':       'GBP',
            'United States':        'USD',
            'Canada':               'CAD',
            'Brazil':               'BRL',
            'Mexico':               'MXN',
            'South Africa':         'ZAR',
            'Kenya':                'KES',
            'Saudi Arabia':         'SAR',
            'United Arab Emirates': 'AED',
            'Singapore':            'SGD',
            'Japan':                'JPY',
            'Australia':            'AUD',
        }

        dest_currency = COUNTRY_CURRENCY.get(destination)
        if not dest_currency or dest_currency == 'USD':
            state['fx_data'] = f'Destination {destination} uses USD or has no currency mapping.'
            return state

        resp = requests.get('https://open.er-api.com/v6/latest/USD', timeout=10)
        if resp.status_code != 200:
            state['fx_data'] = 'FX API unavailable.'
            return state

        rates = resp.json().get('rates', {})
        rate  = rates.get(dest_currency)
        if not rate:
            state['fx_data'] = f'No rate found for {dest_currency}.'
            return state

        # route_options is already sorted cheapest-first by the routing
        # agent; use that as the representative figure for FX context,
        # NOT a recommendation, just the most useful single number to
        # convert since there's no single "the" option anymore
        cheapest = route_options[0]
        primary_cost = cheapest['total_cost_usd']

        fx_lines = []
        fx_lines.append(f'Exchange rate: 1 USD = {rate:.4f} {dest_currency}')
        fx_lines.append('Source: open.er-api.com (real-time)')
        fx_lines.append('')
        fx_lines.append(
            f'Cheapest available option ({cheapest["mode"]}, {cheapest["route_variant"]}) '
            f'cost in {dest_currency}: {primary_cost * rate:,.0f} {dest_currency} '
            f'(${primary_cost:,.2f} USD)'
        )

        if user_cargo_value:
            local_cargo = user_cargo_value * rate
            fx_lines.append(
                f'Cargo value in {dest_currency}: '
                f'{local_cargo:,.0f} {dest_currency} (${user_cargo_value:,.0f} USD)'
            )

        if primary_cost > 5000:
            sensitivity_usd = primary_cost * 0.05
            fx_lines.append('')
            fx_lines.append(
                f'FX sensitivity: a 5% {dest_currency} weakening increases this cost '
                f'by approximately ${sensitivity_usd:,.0f} USD'
            )
        else:
            fx_lines.append('')
            fx_lines.append(
                f'Note: FX sensitivity not shown as this cost (${primary_cost:,.2f}) '
                f'is below the $5,000 threshold where currency movement becomes material.'
            )

        state['fx_data'] = '\n'.join(fx_lines)
        print(f'FX calculated for {destination} ({dest_currency})')

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['fx_agent'] = str(e)
        state['fx_data'] = None

    return state

print('FX agent defined')

def prescriptive_analyzer(state: AgentState) -> AgentState:
    print('Running prescriptive analyzer...')
    try:
        results              = state.get('retrieved_incidents', [])
        category             = state.get('incident_category', 'Unknown')
        kpis                 = state.get('kpis', {})
        route_options        = state.get('route_options')
        web_results          = state.get('web_search_results', '')
        weather              = state.get('weather_data', '')
        port_status          = state.get('port_status_data', '')
        fx                   = state.get('fx_data', '')
        extracted_ports      = state.get('extracted_ports') or []
        alt_ports            = state.get('alternative_ports') or []
        extracted_countries  = state.get('extracted_countries') or []
        extracted_mode       = state.get('extracted_mode') or state.get('user_mode', '')
        origin               = state.get('user_origin', '')
        destination          = state.get('user_destination', '')
        cargo_value          = state.get('user_cargo_value')
        volume               = state.get('user_volume')
        disrupted_location   = state.get('user_disrupted_location', '')

        if not results:
            state['prescriptive_analysis'] = 'Insufficient data for prescriptive analysis.'
            return state

        # few-shot examples: highest effectiveness incidents matching the query category
        category_matched = [r for r in results if r['incident_category'] == category]
        high_eff = [r for r in category_matched if r['resolution_effectiveness'] == 'High']
        if len(high_eff) < 2:
            high_eff = [r for r in category_matched if r['resolution_effectiveness'] in ['High', 'Medium']]
        if len(high_eff) < 2:
            high_eff = [r for r in results if r['resolution_effectiveness'] == 'High']
        examples = high_eff[:3]

        few_shot_block = ''
        for i, ex in enumerate(examples, 1):
            few_shot_block += f"""
Example {i} (Effectiveness: {ex['resolution_effectiveness']} | Days to resolve: {ex['resolution_days']}):
Category: {ex['incident_category']} | Severity: {ex['severity']} | Tier: {ex['disruption_tier']}
Root cause: {ex['root_cause']}
Resolution taken: {ex['resolution_summary']}
Corrective action: {ex['corrective_action']}
Policy invoked: {ex['policy_reference']}
"""

        # build the route options block: EVERY real option, unfiltered.
        # Nothing here is pre-excluded or pre-labelled risky, that
        # judgement is entirely Groq's to make in the prompt below,
        # reading each option's transit countries against whatever the
        # live weather/port/news agents actually report.
        route_context = ''
        if route_options and isinstance(route_options, dict):
            route_context = f"\nRoute options not available: {route_options['error']}\n"
        elif route_options:
            route_context = f"\n{len(route_options)} real route options found:\n"
            for i, opt in enumerate(route_options, 1):
                transit_str = ', '.join(opt['transit_countries']) if opt['transit_countries'] else 'none (direct, no intermediate transit)'
                route_context += (
                    f"\nOption {i}: {opt['mode']} ({opt['route_variant']})\n"
                    f"  Total cost: ${opt['total_cost_usd']:,.2f} | Transit time: {opt['transit_days']} days\n"
                    f"  Distance: {opt['distance_km']:,.0f} km\n"
                    f"  Passes through: {transit_str}\n"
                    f"  Cost data source: {opt['data_source']}\n"
                )
        else:
            route_context = '\nNo route data available (user inputs not provided).\n'

        cargo_value_str = f'${cargo_value:,.0f} (user provided)' if cargo_value else 'Not provided'
        volume_str      = f'{volume:,} units' if volume else 'Not provided'

        # current situation block
        kpi_block = '\n'.join(f'{k}: {v}' for k, v in kpis.items())
        current_situation = f"""
QUERY: {state.get('query')}
INCIDENT CATEGORY: {category}
AFFECTED REGION: {state.get('extracted_region', 'Unknown')}
AFFECTED COUNTRIES (from query): {', '.join(extracted_countries)}
USER-FLAGGED DISRUPTED LOCATION: {disrupted_location or 'Not specified by user'}
KEY PORTS (from query): {', '.join(extracted_ports)}
ALTERNATIVE PORTS (from maritime data): {', '.join(alt_ports)}
DISRUPTED MODE (if known): {extracted_mode or 'Not specified'}
ORIGIN: {origin or 'Not specified'}
DESTINATION: {destination or 'Not specified'}
CARGO VALUE: {cargo_value_str}
SHIPMENT VOLUME: {volume_str}

KPIS (RAG benchmarks from {kpis.get('total_incidents_analysed', 0)} similar historical incidents):
{kpi_block}

REAL ROUTE OPTIONS (every available route for this origin/destination, Sea/Air/Air Charter/
Express Courier/Rail Freight only, sorted cheapest first — this ordering is NOT a recommendation):
{route_context}

CURRENT INTELLIGENCE:
Weather at affected countries: {weather or 'Not available'}
Port status: {port_status or 'Not available'}
FX impact: {fx or 'Not available'}

RECENT NEWS (last 7 days from verified sources):
{web_results or 'Not available'}
"""

        system_prompt = """You are a senior supply chain analyst with 20 years of experience.

You will receive:
1. Examples of past incidents that were resolved successfully (use these for pattern recognition only)
2. A list of REAL route options for this shipment: every available mode and named corridor
   variant (e.g. Suez Canal vs Cape of Good Hope, or Northern vs Central vs Southern air
   corridor), each with its real cost, transit time, and the countries it actually passes
   through
3. Live weather, port status, and news intelligence

YOUR TASK: Decide, yourself, which of the listed route options are currently sound and which
should be avoided or flagged, based ONLY on the live intelligence provided. Then generate a
prioritised recommendation.

CRITICAL RULES:
- NONE of the route options are pre-filtered or pre-labelled as risky. You must make that
  judgement yourself, by checking each option's "Passes through" list of countries against
  the weather, port status, and news sections. If a country a route passes through is
  reported as having a closure, conflict, attack, or severe disruption in the news or weather
  data, flag that specific option as affected and explain why, quoting the relevant headline
  or weather reading.
- If a route's transit countries are not mentioned anywhere in the current intelligence, do
  not invent a risk for it, treat it as unaffected by anything currently known.
- Present the real cost and transit time for every option you discuss. NEVER invent or
  round figures that weren't given to you.
- If the user flagged a specific disrupted location, pay particular attention to any option
  passing through it or near it, and state plainly whether that option is impacted.
- Reference specific policy numbers from the historical examples where relevant.
- Reference the FX data if provided, state the actual currency impact.
- KPI figures are historical benchmarks from similar incidents, not the current shipment,
  label them as benchmarks.
- Write for a senior supply chain manager. Be specific, financially grounded, and actionable."""

        user_prompt = f"""HISTORICAL RESOLUTION EXAMPLES:
{few_shot_block}

CURRENT DISRUPTION:
{current_situation}

Generate your prioritised recommendation now. Go through the route options, flag any that
your own reading of the live intelligence suggests are currently affected (explain why,
citing the specific news/weather/port detail), and then recommend the option you consider
best overall, stating its real cost and transit time and why you chose it over the others."""

        analysis = call_groq(user_prompt, system_prompt, max_tokens=2500)
        state['prescriptive_analysis'] = analysis
        print('Prescriptive analysis complete')

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['prescriptive_analyzer'] = str(e)
        state['prescriptive_analysis'] = f'Prescriptive analysis failed: {str(e)}'

    return state

print('Prescriptive analyzer defined')

def pdf_report_generator(state: AgentState) -> AgentState:
    print('Generating PDF report...')
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, HRFlowable)
        import io

        buffer = io.BytesIO()
        doc    = SimpleDocTemplate(buffer, pagesize=A4,
                                   rightMargin=2*cm, leftMargin=2*cm,
                                   topMargin=2*cm, bottomMargin=2*cm)

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle('Title', parent=styles['Title'],
                                     fontSize=16, spaceAfter=6,
                                     textColor=colors.HexColor('#1a1a2e'))
        heading_style = ParagraphStyle('Heading', parent=styles['Heading2'],
                                       fontSize=11, spaceAfter=4,
                                       textColor=colors.HexColor('#16213e'),
                                       spaceBefore=12)
        body_style = ParagraphStyle('Body', parent=styles['Normal'],
                                    fontSize=9, spaceAfter=4, leading=14)
        label_style = ParagraphStyle('Label', parent=styles['Normal'],
                                     fontSize=8, textColor=colors.grey)
        note_style = ParagraphStyle('Note', parent=styles['Normal'],
                                    fontSize=8, textColor=colors.HexColor('#666666'),
                                    fontName='Helvetica-Oblique')

        kpis                 = state.get('kpis', {})
        route_options        = state.get('route_options')
        prescriptive         = state.get('prescriptive_analysis', 'Not available')
        web_results          = state.get('web_search_results', 'Not available')
        weather              = state.get('weather_data', 'Not available')
        port_status          = state.get('port_status_data', 'Not available')
        fx                   = state.get('fx_data')
        incidents            = state.get('retrieved_incidents', [])
        errors               = state.get('errors', {})
        category             = state.get('incident_category', 'Unknown')

        story = []

        # ── HEADER ────────────────────────────────────────────────────────────
        story.append(Paragraph('SUPPLY CHAIN DISRUPTION RESPONSE REPORT', title_style))
        story.append(HRFlowable(width='100%', thickness=2,
                                color=colors.HexColor('#1a1a2e')))
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph(
            f'Generated: {datetime.now().strftime("%d %B %Y, %H:%M UTC")}', label_style))
        story.append(Paragraph(f'Query: {state.get("query", "")}', label_style))
        story.append(Paragraph(f'Incident Category: {category}', label_style))
        story.append(Paragraph(
            f'Affected Region: {state.get("extracted_region", "Unknown")}', label_style))
        story.append(Paragraph(
            f'Affected Countries: {", ".join(state.get("extracted_countries") or [])}',
            label_style))
        story.append(Paragraph(
            f'Key Ports (from query): {", ".join(state.get("extracted_ports") or [])}',
            label_style))
        story.append(Paragraph(
            f'Alternative Ports: {", ".join(state.get("alternative_ports") or [])}',
            label_style))

        if state.get('user_origin') or state.get('user_cargo_value'):
            story.append(Spacer(1, 0.2*cm))
            story.append(Paragraph('USER-PROVIDED SHIPMENT DETAILS:', label_style))
            if state.get('user_origin'):
                story.append(Paragraph(
                    f'Origin: {state["user_origin"]} | '
                    f'Destination: {state.get("user_destination") or "Not specified"}',
                    label_style))
            if state.get('user_mode'):
                story.append(Paragraph(f'Affected mode: {state["user_mode"]}', label_style))
            if state.get('user_cargo_value'):
                volume_display = f'{state["user_volume"]:,} units' if state.get('user_volume') else 'Not specified'
                story.append(Paragraph(
                    f'Cargo value: ${state["user_cargo_value"]:,.0f} | '
                    f'Volume: {volume_display}',
                    label_style))
            if state.get('user_freight_cost'):
                story.append(Paragraph(
                    f'Current freight cost: ${state["user_freight_cost"]:,.0f}',
                    label_style))

        story.append(Spacer(1, 0.5*cm))

        # ── KPI DASHBOARD ─────────────────────────────────────────────────────
        story.append(Paragraph('KPI DASHBOARD', heading_style))
        story.append(HRFlowable(width='100%', thickness=0.5, color=colors.grey))
        story.append(Paragraph(
            'Benchmark figures are from historically similar incidents via semantic search. '
            'Financial figures marked (User input) are provided by the user. '
            'Estimated delay cost uses industry-standard penalty rates applied to benchmark resolution time.',
            note_style))
        story.append(Spacer(1, 0.2*cm))

        kpi_source_map = {
            'benchmark_resolution_days':  ('Benchmark resolution time',         'RAG benchmark'),
            'benchmark_severity':         ('Benchmark severity level',           'RAG benchmark'),
            'avg_severity_score':         ('Average severity score (1-4)',        'RAG benchmark'),
            'dominant_disruption_tier':   ('Dominant disruption tier',            'RAG benchmark'),
            'normal_transit_days':        ('Normal transit time (days)',           'Route data'),
            'delay_ratio':                ('Delay ratio vs normal transit',       'RAG + route data'),
            'resolution_effectiveness':   ('Resolution effectiveness split',      'RAG benchmark'),
            'total_incidents_analysed':   ('Similar incidents analysed',          'RAG'),
            'cargo_value_usd':            ('Cargo value',                         'User input'),
            'current_freight_cost_usd':   ('Current freight cost',                'User input'),
            'shipment_volume_units':      ('Shipment volume',                     'User input'),
            'estimated_delay_cost_usd':   ('Est. delay cost (benchmark rate)',     'Calculated'),
        }

        kpi_header_style = ParagraphStyle('KPIHeader', parent=styles['Normal'],
                                          fontSize=8, leading=10,
                                          textColor=colors.white, fontName='Helvetica-Bold')
        kpi_cell_style = ParagraphStyle('KPICell', parent=styles['Normal'],
                                        fontSize=8, leading=10)

        kpi_rows = [[Paragraph('KPI', kpi_header_style),
                     Paragraph('Value', kpi_header_style),
                     Paragraph('Source', kpi_header_style)]]
        for key, (label, source) in kpi_source_map.items():
            if key in kpis:
                val = kpis[key]
                if isinstance(val, dict):
                    val = ', '.join(f'{k}: {v}' for k, v in val.items())
                kpi_rows.append([
                    Paragraph(label, kpi_cell_style),
                    Paragraph(str(val), kpi_cell_style),
                    Paragraph(source, kpi_cell_style),
                ])

        # value column widened since KPI values (e.g. delay cost estimate string)
        # are the longest content in this table; cells wrap via Paragraph now
        # instead of overflowing into the next column
        kpi_table = Table(kpi_rows, colWidths=[5*cm, 7.5*cm, 3.5*cm])
        kpi_table.setStyle(TableStyle([
            ('BACKGROUND',     (0,0), (-1,0), colors.HexColor('#1a1a2e')),
            ('TEXTCOLOR',      (0,0), (-1,0), colors.white),
            ('FONTSIZE',       (0,0), (-1,-1), 8),
            ('ROWBACKGROUNDS', (0,1), (-1,-1),
             [colors.white, colors.HexColor('#f5f5f5')]),
            ('GRID',           (0,0), (-1,-1), 0.5, colors.lightgrey),
            ('PADDING',        (0,0), (-1,-1), 5),
            ('VALIGN',         (0,0), (-1,-1), 'TOP'),
        ]))
        story.append(kpi_table)
        story.append(Spacer(1, 0.5*cm))

        # ── ROUTE OPTIONS ──────────────────────────────────────────────────────
        story.append(Paragraph('ROUTE OPTIONS', heading_style))
        story.append(HRFlowable(width='100%', thickness=0.5, color=colors.grey))
        story.append(Paragraph(
            'Every available route for this origin and destination (Sea, Air, Air Charter, '
            'Express Courier, Rail Freight only). Sorted by cost, this ordering is not a '
            'recommendation. Whether any option is currently affected by live conditions is '
            'assessed in the Prescriptive Analysis section below, not pre-filtered here.',
            note_style))
        story.append(Spacer(1, 0.2*cm))

        if not route_options:
            story.append(Paragraph(
                'Route options not available. Provide origin, destination, and shipment '
                'volume in the form to look up routes.',
                body_style))
        elif isinstance(route_options, dict):
            story.append(Paragraph(
                f'Route options not available: {route_options["error"]}',
                body_style))
        else:
            route_header_style = ParagraphStyle('RouteHeader', parent=styles['Normal'],
                                                fontSize=8, leading=10,
                                                textColor=colors.white, fontName='Helvetica-Bold')
            route_cell_style = ParagraphStyle('RouteCell', parent=styles['Normal'],
                                              fontSize=8, leading=10)

            route_rows = [[
                Paragraph('Mode', route_header_style),
                Paragraph('Variant', route_header_style),
                Paragraph('Cost (USD)', route_header_style),
                Paragraph('Transit', route_header_style),
                Paragraph('Passes Through', route_header_style),
                Paragraph('Source', route_header_style),
            ]]
            for opt in route_options:
                transit_str = ', '.join(opt['transit_countries']) if opt['transit_countries'] else '—'
                route_rows.append([
                    Paragraph(opt['mode'], route_cell_style),
                    Paragraph(opt['route_variant'], route_cell_style),
                    Paragraph(f"${opt['total_cost_usd']:,.2f}", route_cell_style),
                    Paragraph(f"{opt['transit_days']}d", route_cell_style),
                    Paragraph(transit_str, route_cell_style),
                    Paragraph(opt['data_source'], route_cell_style),
                ])

            route_table = Table(route_rows, colWidths=[2.3*cm, 3.5*cm, 2.5*cm, 1.5*cm, 4.7*cm, 1.8*cm])
            route_table.setStyle(TableStyle([
                ('BACKGROUND',     (0,0), (-1,0), colors.HexColor('#16213e')),
                ('TEXTCOLOR',      (0,0), (-1,0), colors.white),
                ('FONTSIZE',       (0,0), (-1,-1), 8),
                ('ROWBACKGROUNDS', (0,1), (-1,-1),
                 [colors.white, colors.HexColor('#f5f5f5')]),
                ('GRID',           (0,0), (-1,-1), 0.5, colors.lightgrey),
                ('PADDING',        (0,0), (-1,-1), 5),
                ('VALIGN',         (0,0), (-1,-1), 'TOP'),
            ]))
            story.append(route_table)

        story.append(Spacer(1, 0.5*cm))

        # ── CURRENT INTELLIGENCE ──────────────────────────────────────────────
        story.append(Paragraph('CURRENT INTELLIGENCE', heading_style))
        story.append(HRFlowable(width='100%', thickness=0.5, color=colors.grey))
        story.append(Spacer(1, 0.2*cm))

        for section_title, data in [
            ('Weather Conditions', weather),
            ('Port Status', port_status),
        ]:
            if data and data not in ('Not available', None):
                story.append(Paragraph(f'<b>{section_title}</b>', body_style))
                story.append(Paragraph(
                    data.replace('\n', '<br/>'), body_style))
                story.append(Spacer(1, 0.2*cm))

        if fx:
            story.append(Paragraph(
                '<b>FX Impact on Rerouting Costs</b>', body_style))
            story.append(Paragraph(fx.replace('\n', '<br/>'), body_style))
            story.append(Spacer(1, 0.2*cm))

        if web_results and web_results != 'Not available':
            story.append(Paragraph(
                '<b>Recent News (verified sources only)</b>', body_style))
            story.append(Paragraph(
                web_results[:6000].replace('\n', '<br/>'), body_style))
            story.append(Spacer(1, 0.2*cm))

        # ── PRESCRIPTIVE ANALYSIS ─────────────────────────────────────────────
        story.append(Paragraph(
            'PRESCRIPTIVE ANALYSIS AND RECOMMENDATION', heading_style))
        story.append(HRFlowable(width='100%', thickness=0.5, color=colors.grey))
        story.append(Spacer(1, 0.2*cm))
        story.append(Paragraph(
            prescriptive.replace('\n', '<br/>'), body_style))
        story.append(Spacer(1, 0.5*cm))

        # ── HISTORICAL PRECEDENT ──────────────────────────────────────────────
        story.append(Paragraph('HISTORICAL PRECEDENT', heading_style))
        story.append(HRFlowable(width='100%', thickness=0.5, color=colors.grey))
        story.append(Paragraph(
            f'Incidents matching category "{category}" with highest resolution effectiveness. '
            f'These are benchmarks from historically similar situations.',
            note_style))
        story.append(Spacer(1, 0.2*cm))

        category_matched = [r for r in incidents
                            if r['incident_category'] == category
                            and r['resolution_effectiveness'] == 'High']
        if not category_matched:
            category_matched = [r for r in incidents
                                if r['incident_category'] == category]
        if not category_matched:
            category_matched = [r for r in incidents
                                if r['resolution_effectiveness'] == 'High']
        if not category_matched:
            category_matched = incidents
        show_incidents = category_matched[:3]

        for i, inc in enumerate(show_incidents, 1):
            story.append(Paragraph(
                f'<b>Incident {i}: {inc["incident_id"]}</b> | '
                f'{inc["incident_category"]} | {inc["severity"]} | '
                f'{inc["disruption_tier"]}',
                body_style))
            story.append(Paragraph(
                f'Root cause: {inc["root_cause"]}', body_style))
            story.append(Paragraph(
                f'Resolution: {inc["resolution_summary"]}', body_style))
            story.append(Paragraph(
                f'Policy: {inc["policy_reference"]} | '
                f'Days to resolve: {inc["resolution_days"]} | '
                f'Effectiveness: {inc["resolution_effectiveness"]}',
                body_style))
            story.append(Spacer(1, 0.2*cm))

        # ── ERRORS ────────────────────────────────────────────────────────────
        if errors:
            story.append(Paragraph('DATA NOTES', heading_style))
            for agent, error in errors.items():
                story.append(Paragraph(f'{agent}: {error}', label_style))

        # ── FOOTER ────────────────────────────────────────────────────────────
        story.append(Spacer(1, 1*cm))
        story.append(HRFlowable(width='100%', thickness=0.5, color=colors.grey))
        story.append(Paragraph(
            'This report was generated by the Supply Chain Disruption Response System. '
            'KPI benchmarks are derived from a synthetic training dataset of 520,386 '
            'historical incidents. Optimisation costs are based on aggregated dataset '
            'route averages and should be verified with actual carrier quotes before '
            'making procurement decisions. Delay cost estimates use industry-standard '
            'penalty rates (0.3%-2.0% per day based on severity).',
            label_style))

        doc.build(story)
        buffer.seek(0)

        pdf_filename = (
            f'disruption_report_'
            f'{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
        )
        with open(pdf_filename, 'wb') as f:
            f.write(buffer.read())

        state['pdf_content'] = pdf_filename
        print(f'PDF saved: {pdf_filename}')

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['pdf_generator'] = str(e)
        state['pdf_content'] = None
        print(f'PDF generation failed: {e}')

    return state

print('PDF report generator defined')

from langgraph.graph import StateGraph, END, START

workflow = StateGraph(AgentState)

workflow.add_node('query_parser',          query_parser_node)
workflow.add_node('retrieval_agent',       retrieval_agent)
workflow.add_node('routing_agent',         routing_agent)
workflow.add_node('supervisor',            supervisor)
workflow.add_node('web_search_agent',      web_search_agent)
workflow.add_node('weather_agent',         weather_agent)
workflow.add_node('port_status_agent',     port_status_agent)
workflow.add_node('fx_agent',              fx_agent)
workflow.add_node('prescriptive_analyzer', prescriptive_analyzer)
workflow.add_node('pdf_report_generator',  pdf_report_generator)

workflow.add_edge(START, 'query_parser')
workflow.add_edge('query_parser',      'retrieval_agent')
workflow.add_edge('retrieval_agent',   'routing_agent')
workflow.add_edge('routing_agent',     'supervisor')

workflow.add_conditional_edges(
    'supervisor',
    supervisor_router,
    {
        'web_search_agent':  'web_search_agent',
        'weather_agent':     'weather_agent',
        'port_status_agent': 'port_status_agent',
        'fx_agent':          'fx_agent',
    }
)

workflow.add_conditional_edges(
    'web_search_agent',
    web_search_router,
    {
        'weather_agent':     'weather_agent',
        'port_status_agent': 'port_status_agent',
        'fx_agent':          'fx_agent',
    }
)

workflow.add_conditional_edges(
    'weather_agent',
    weather_router,
    {
        'port_status_agent': 'port_status_agent',
        'fx_agent':          'fx_agent',
    }
)

workflow.add_edge('port_status_agent',    'fx_agent')
workflow.add_edge('fx_agent',             'prescriptive_analyzer')
workflow.add_edge('prescriptive_analyzer','pdf_report_generator')
workflow.add_edge('pdf_report_generator', END)

tab1_app = workflow.compile()
print('Tab 1 graph compiled successfully')

class KnowledgeBaseState(TypedDict):
    query:               str
    retrieved_incidents: Optional[List[Dict[str, Any]]]
    kpis:                Optional[Dict[str, Any]]
    final_response:      Optional[str]
    errors:              Optional[Dict[str, str]]

def kb_retrieval_agent(state: KnowledgeBaseState) -> KnowledgeBaseState:
    print('Running knowledge base retrieval...')
    try:
        results = retrieve_incidents(state['query'], top_k=5)
        kpis    = calculate_kpis(results) if results else {}
        state['retrieved_incidents'] = results
        state['kpis']                = kpis
        print(f'Retrieved {len(results)} incidents')
    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['kb_retrieval'] = str(e)
        state['retrieved_incidents'] = []
    return state

def kb_response_generator(state: KnowledgeBaseState) -> KnowledgeBaseState:
    print('Generating knowledge base response...')
    try:
        results = state.get('retrieved_incidents', [])
        kpis    = state.get('kpis', {})

        if not results:
            state['final_response'] = 'No similar incidents found in the knowledge base.'
            return state

        lines = []
        lines.append(f'QUERY: {state["query"]}')
        lines.append('')
        lines.append(f'KPIs from similar incidents:')
        lines.append(f'Average resolution time: {kpis.get("expected_delay_days")} days')
        lines.append(f'Dominant severity: {kpis.get("dominant_severity")}')
        lines.append(f'Resolution effectiveness: {kpis.get("resolution_effectiveness")}')
        lines.append('')
        lines.append('SIMILAR HISTORICAL INCIDENTS:')

        for i, r in enumerate(results, 1):
            lines.append(f'\nIncident {i} (similarity: {r["similarity_score"]}):')
            lines.append(f'  Category: {r["incident_category"]} | Severity: {r["severity"]}')
            lines.append(f'  Root cause: {r["root_cause"]}')
            lines.append(f'  Resolution: {r["resolution_summary"]}')
            lines.append(f'  Corrective action: {r["corrective_action"]}')
            lines.append(f'  Policy: {r["policy_reference"]}')
            lines.append(f'  Resolution days: {r["resolution_days"]} | Effectiveness: {r["resolution_effectiveness"]}')

        context = '\n'.join(lines)

        system_prompt = """You are a supply chain knowledge base assistant.
You will be given a query and similar historical incidents.
Summarise what these incidents reveal about:
1. Common root causes for this type of issue
2. What corrective actions worked (reference policy numbers)
3. Typical resolution time
4. What to watch out for

Be concise and practical. Do not recommend specific suppliers.
This is a knowledge base lookup, not a full disruption response."""

        response = call_groq(context, system_prompt, max_tokens=800)
        state['final_response'] = response

    except Exception as e:
        state['errors'] = state.get('errors') or {}
        state['errors']['kb_response'] = str(e)
        state['final_response'] = f'Response generation failed: {str(e)}'

    return state

# build Tab 2 graph
kb_workflow = StateGraph(KnowledgeBaseState)
kb_workflow.add_node('kb_retrieval',  kb_retrieval_agent)
kb_workflow.add_node('kb_response',   kb_response_generator)
kb_workflow.add_edge(START, 'kb_retrieval')
kb_workflow.add_edge('kb_retrieval',  'kb_response')
kb_workflow.add_edge('kb_response',   END)
tab2_app = kb_workflow.compile()

print('Tab 2 graph compiled successfully')

def run_tab1(
    query,
    user_origin=None,
    user_destination=None,
    user_mode=None,
    user_volume=None,
    user_cargo_value=None,
    user_freight_cost=None,
    user_disrupted_location=None,
    filter_region=None,
    filter_category=None,
    filter_severity=None,
):
    initial_state = {
        'query':                query,
        'filter_region':        filter_region,
        'filter_category':      filter_category,
        'filter_severity':      filter_severity,
        'user_origin':          user_origin,
        'user_destination':     user_destination,
        'user_mode':            user_mode,
        'user_volume':          user_volume,
        'user_cargo_value':     user_cargo_value,
        'user_freight_cost':    user_freight_cost,
        'user_disrupted_location': user_disrupted_location,
        'extracted_countries':  None,
        'extracted_ports':      None,
        'extracted_mode':       None,
        'extracted_region':     None,
        'alternative_ports':    None,
        'retrieved_incidents':  None,
        'kpis':                 None,
        'graph_context':        None,
        'incident_category':    None,
        'incident_summary':     None,
        'route_options':        None,
        'web_search_results':   None,
        'weather_data':         None,
        'port_status_data':     None,
        'fx_data':              None,
        'prescriptive_analysis': None,
        'final_response':       None,
        'pdf_content':          None,
        'agents_to_call':       None,
        'errors':               None,
    }

    print(f'\n{"="*60}')
    print(f'TAB 1 QUERY: {query}')
    if user_origin:
        print(f'Route: {user_origin} -> {user_destination}')
        print(f'Volume: {user_volume:,} units' if user_volume else 'Volume: not provided')
    print(f'{"="*60}')

    final_state = tab1_app.invoke(initial_state)

    print(f'\nKPIs:')
    for k, v in (final_state.get('kpis') or {}).items():
        print(f'  {k}: {v}')

    route_options = final_state.get('route_options')
    if route_options and not isinstance(route_options, dict):
        print(f'\nRoute options found: {len(route_options)}')

    if final_state.get('prescriptive_analysis'):
        print(f'\nPRESCRIPTIVE ANALYSIS:\n{final_state["prescriptive_analysis"]}')

    if final_state.get('pdf_content'):
        print(f'\nPDF saved: {final_state["pdf_content"]}')

    if final_state.get('errors'):
        print(f'\nErrors: {final_state["errors"]}')

    print(f'\n{"="*60}')
    return final_state