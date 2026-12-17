"""Road network from OpenStreetMap (ODbL) via OSMnx."""
import numpy as np
import pandas as pd

from .geo import to_local_xy

# Coarse road class used as a static edge feature.
HW_CLASS = {
    "motorway": 0, "trunk": 0, "primary": 1, "secondary": 2, "tertiary": 3,
    "unclassified": 4, "residential": 5, "living_street": 5, "service": 6,
}


def _hw(h):
    if isinstance(h, list):
        h = h[0]
    h = str(h).replace("_link", "")
    return HW_CLASS.get(h, 6)


# Default congested speeds (km/h) by road class. Dhaka's peak-hour average traffic speed is low, and OSM has almost
# no maxspeed tags there, so these drive the travel times. Override them in the config (area.speeds_kph).
DHAKA_SPEEDS = {"motorway": 40, "trunk": 30, "primary": 22, "secondary": 18, "tertiary": 15,
                "unclassified": 12, "residential": 10, "living_street": 8, "service": 8}


def download_roads(bbox, network_type="drive", speeds_kph=None):
    """Return (nodes, segments, arcs) DataFrames for bbox = (west, south, east, north)."""
    import osmnx as ox

    west, south, east, north = bbox
    try:  # osmnx >= 2.0
        G = ox.graph_from_bbox((west, south, east, north), network_type=network_type, simplify=True)
    except TypeError:  # osmnx 1.x
        G = ox.graph_from_bbox(north, south, east, west, network_type=network_type, simplify=True)
    G = ox.add_edge_speeds(G, hwy_speeds=speeds_kph or DHAKA_SPEEDS, fallback=12)
    G = ox.add_edge_travel_times(G)
    # keep the largest strongly connected component so every node can reach a hospital
    try:
        G = ox.truncate.largest_component(G, strongly=True)
    except AttributeError:
        G = ox.utils_graph.get_largest_component(G, strongly=True)
    return graph_to_tables(G)


def graph_to_tables(G):
    osm_ids = list(G.nodes)
    idx = {n: i for i, n in enumerate(osm_ids)}
    lon = np.array([G.nodes[n]["x"] for n in osm_ids])
    lat = np.array([G.nodes[n]["y"] for n in osm_ids])
    lon0, lat0 = lon.mean(), lat.mean()
    x, y = to_local_xy(lon, lat, lon0, lat0)
    nodes = pd.DataFrame({"nid": np.arange(len(osm_ids)), "osmid": osm_ids, "lon": lon, "lat": lat, "x": x, "y": y})

    seg_index, seg_rows, arc_rows = {}, [], []
    for u, v, d in G.edges(data=True):
        a, b = idx[u], idx[v]
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        if key not in seg_index:
            seg_index[key] = len(seg_rows)
            seg_rows.append({"u": key[0], "v": key[1], "length_m": float(d.get("length", 0.0)),
                             "hw_class": _hw(d.get("highway", "")),
                             "speed_kph": float(d.get("speed_kph", 20.0))})
        arc_rows.append({"u": a, "v": b, "eid": seg_index[key], "travel_time_s": float(d.get("travel_time", 1.0))})
    segments = pd.DataFrame(seg_rows)
    segments.insert(0, "eid", np.arange(len(segments)))
    arcs = pd.DataFrame(arc_rows)
    # keep the fastest arc for each (u, v) pair
    arcs = arcs.sort_values("travel_time_s").drop_duplicates(["u", "v"]).reset_index(drop=True)
    nodes.attrs["origin"] = (lon0, lat0)
    return nodes, segments, arcs
