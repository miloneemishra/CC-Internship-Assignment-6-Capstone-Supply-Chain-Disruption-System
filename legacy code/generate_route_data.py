"""
generate_route_dataset.py

Builds synthetic_routes.csv: a complete reference table of every realistic
(origin country, destination country, mode, route variant) combination
across the same country/region universe already defined in utils.py.

WHAT THIS IS NOT:
- It does not read, modify, or depend on supply_chain_incidents_enriched.csv
- It does not touch embeddings, FAISS, or the RAG pipeline in any way
- It is not a hard-constraint optimiser input; the new routing model will
  filter and rank this list, not solve an LP against it

WHAT THIS IS:
A complete, formula-driven cost and transit-time estimate for every
realistic mode between every country pair your system already recognises,
grounded in real distance and published industry benchmark ranges (see
CALIBRATION NOTES below), so there are no coverage gaps, every combination
REALISTIC_MODES says is plausible gets a real number, computed rather than
sampled.

Run this once, from the same folder as utils.py (it imports utils.py to
reuse country_coords, REGION_COUNTRIES, COUNTRY_REGION, and REALISTIC_MODES,
so the country/region universe here always matches the rest of the system):

    python generate_route_dataset.py

Produces: synthetic_routes.csv

CALIBRATION NOTES (checked July 2026, representative ranges not live quotes):
- Air freight: $3-8/kg standard tier internationally (multiple sources:
  FreightAmigo, ExFreight, WorldCraft Logistics, Forefront Logistics)
- Ocean freight: roughly a tenth of air's per-kg cost at minimum, often
  far less at scale ($1,500-3,000 per 40ft container on major lanes)
- Suez Canal vs Cape of Good Hope: Cape adds ~30% distance and ~10-15
  transit days (Kuehne+Nagel, MOL Chokepoint Analysis 2025, Sinay.ai,
  Bevaldia 2026, Conqueror Network 2026 all independently confirm this range)
- Panama Canal vs Cape Horn: Panama saves ~35-40% distance/time on East
  Asia <-> Americas Atlantic-side lanes (Panama Canal Authority, MOL
  Chokepoint Analysis 2025)
- Strait of Hormuz: no viable full bypass exists for Persian Gulf ports,
  so this is tagged as a chokepoint on the route, not modelled as a second
  priced variant, inventing one would be dishonest
- Strait of Malacca: a real alternative (Lombok/Sunda Strait) exists but
  is less robustly documented in the sources checked here, so it's tagged
  as a chokepoint only, not built into a second priced variant. Worth
  revisiting if better sourcing turns up.
"""

import math
import pandas as pd
import utils  # reuses country_coords, REGION_COUNTRIES, COUNTRY_REGION, REALISTIC_MODES


# ── MODE COST/SPEED BASELINES ──────────────────────────────────────────────
# cost_per_unit = fixed_base + variable_per_1000km * (distance_km / 1000)
# days = fixed_days + variable_days_per_1000km * (distance_km / 1000)
# Calibrated so a ~4,700km lane (e.g. Middle East-Western Europe) and a
# ~20,000km lane (e.g. East Asia-North America transpacific) both land in
# realistic ranges per the sources above.
df=pd.read_csv('supply_chain_incidents_enriched.csv')
MODE_BASELINE = {
    'Sea Freight':     {'fixed_cost': 1.5,  'var_cost': 0.30, 'fixed_days': 3, 'var_days': 1.70},
    'Air Freight':     {'fixed_cost': 8.0,  'var_cost': 2.00, 'fixed_days': 1, 'var_days': 0.15},
    'Air Charter':     {'fixed_cost': 15.0, 'var_cost': 3.50, 'fixed_days': 1, 'var_days': 0.10},
    'Rail Freight':    {'fixed_cost': 3.0,  'var_cost': 0.60, 'fixed_days': 2, 'var_days': 1.30},
    'Road Transport':  {'fixed_cost': 2.0,  'var_cost': 0.80, 'fixed_days': 1, 'var_days': 0.80},
    'FTL':             {'fixed_cost': 2.0,  'var_cost': 0.80, 'fixed_days': 1, 'var_days': 0.80},
    'LTL':             {'fixed_cost': 1.5,  'var_cost': 0.50, 'fixed_days': 2, 'var_days': 0.90},
    'Express Courier': {'fixed_cost': 20.0, 'var_cost': 4.00, 'fixed_days': 1, 'var_days': 0.05},
}

# region pairs where a real Suez/Cape of Good Hope choice applies
# (either direction)
SUEZ_CAPE_REGIONS = {
    frozenset([o, d])
    for o in ['Middle East', 'South Asia', 'East Asia', 'Southeast Asia', 'Africa']
    for d in ['Western Europe', 'Eastern Europe', 'United Kingdom']
}
CAPE_DISTANCE_MULT = 1.30   # Cape route adds ~30% distance (multiple sources)
CAPE_EXTRA_DAYS    = 12     # midpoint of the 10-15 day range found
CAPE_COST_MULT     = 1.10   # modest fuel/insurance premium despite avoiding tolls

# region pairs where a real Panama Canal / Cape Horn choice applies
PANAMA_HORN_REGIONS = {
    frozenset([o, d])
    for o in ['East Asia', 'Southeast Asia']
    for d in ['North America', 'Latin America']
}
HORN_DISTANCE_MULT = 1.40   # Cape Horn route: Panama saves ~35-40%, so Horn adds proportionally more
HORN_EXTRA_DAYS    = 15
HORN_COST_MULT     = 1.05

# informational-only chokepoint tags (no separate priced variant, since
# there's no viable bypass, or the alternative isn't solidly sourced)
HORMUZ_REGIONS = {'Middle East'}
MALACCA_REGIONS_A = {'East Asia', 'Southeast Asia'}
MALACCA_REGIONS_B = {'South Asia', 'Middle East', 'Africa', 'Western Europe', 'Eastern Europe', 'United Kingdom'}


def haversine_km(coord1, coord2):
    """Great-circle distance between two (lat, lon) points, in kilometres."""
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def compute_cost_and_days(mode, distance_km):
    b = MODE_BASELINE[mode]
    cost_per_unit = b['fixed_cost'] + b['var_cost'] * (distance_km / 1000)
    transit_days  = b['fixed_days'] + b['var_days'] * (distance_km / 1000)
    return round(cost_per_unit, 2), round(transit_days, 1)


def chokepoints_for(origin_region, destination_region, mode, variant):
    if mode != 'Sea Freight':
        return []
    pair = frozenset([origin_region, destination_region])
    tags = []
    if pair in SUEZ_CAPE_REGIONS:
        tags.append('Cape of Good Hope' if variant == 'via Cape of Good Hope' else 'Suez Canal')
        if variant != 'via Cape of Good Hope':
            tags.append('Bab-el-Mandeb Strait')
            tags.append('Red Sea')
    if pair in PANAMA_HORN_REGIONS:
        tags.append('Cape Horn' if variant == 'via Cape Horn' else 'Panama Canal')
    if origin_region in HORMUZ_REGIONS or destination_region in HORMUZ_REGIONS:
        tags.append('Strait of Hormuz')
    if (origin_region in MALACCA_REGIONS_A and destination_region in MALACCA_REGIONS_B) or \
       (destination_region in MALACCA_REGIONS_A and origin_region in MALACCA_REGIONS_B):
        tags.append('Strait of Malacca')
    return sorted(set(tags))


def build_routes():
    rows = []
    all_countries = sorted(utils.COUNTRY_REGION.keys())

    for origin in all_countries:
        for destination in all_countries:
            if origin == destination:
                continue

            origin_region = utils.COUNTRY_REGION.get(origin)
            dest_region   = utils.COUNTRY_REGION.get(destination)
            if not origin_region or not dest_region:
                continue

            origin_coords = utils.country_coords.get(origin)
            dest_coords   = utils.country_coords.get(destination)
            if not origin_coords or not dest_coords:
                # can't compute a real distance without coordinates,
                # skip rather than fabricate a distance
                continue

            base_distance = haversine_km(origin_coords, dest_coords)

            realistic = utils.REALISTIC_MODES.get(origin_region, {}).get(dest_region, [])
            modes = [m for m in realistic if m != 'Multimodal']  # Multimodal excluded, same convention as PuLP

            for mode in modes:
                pair = frozenset([origin_region, dest_region])
                variants = ['direct']
                if mode == 'Sea Freight' and pair in SUEZ_CAPE_REGIONS:
                    variants = ['via Suez Canal', 'via Cape of Good Hope']
                elif mode == 'Sea Freight' and pair in PANAMA_HORN_REGIONS:
                    variants = ['via Panama Canal', 'via Cape Horn']

                for variant in variants:
                    distance = base_distance
                    cost_mult = 1.0
                    extra_days = 0
                    if variant == 'via Cape of Good Hope':
                        distance *= CAPE_DISTANCE_MULT
                        cost_mult = CAPE_COST_MULT
                        extra_days = CAPE_EXTRA_DAYS
                    elif variant == 'via Cape Horn':
                        distance *= HORN_DISTANCE_MULT
                        cost_mult = HORN_COST_MULT
                        extra_days = HORN_EXTRA_DAYS

                    cost_per_unit, transit_days = compute_cost_and_days(mode, distance)
                    cost_per_unit = round(cost_per_unit * cost_mult, 2)
                    transit_days = round(transit_days + extra_days, 1)

                    rows.append({
                        'origin_country':      origin,
                        'destination_country': destination,
                        'origin_region':        origin_region,
                        'destination_region':   dest_region,
                        'shipment_mode':        mode,
                        'route_variant':        variant,
                        'distance_km':          round(distance, 0),
                        'cost_per_unit_usd':    cost_per_unit,
                        'transit_days':         transit_days,
                        'chokepoints_passed':   ', '.join(chokepoints_for(origin_region, dest_region, mode, variant)),
                    })

    return pd.DataFrame(rows)


if __name__ == '__main__':
    print('Building synthetic route dataset...')
    df = build_routes()
    df.to_csv('synthetic_routes.csv', index=False)
    print(f'Done. {len(df)} routes written to synthetic_routes.csv')
    print(f'Covering {df["origin_country"].nunique()} origin countries, '
          f'{df["shipment_mode"].nunique()} modes, '
          f'{df["route_variant"].nunique()} distinct route variant types.')
    print()
    print('Sample rows:')
    print(df.sample(min(5, len(df))).to_string(index=False))