"""Hospitals from OpenStreetMap and/or an official DGHS list, snapped to the road graph."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .geo import to_local_xy


def osm_hospitals(bbox):
    import osmnx as ox

    west, south, east, north = bbox
    tags = {"amenity": "hospital", "healthcare": "hospital"}
    try:
        gdf = ox.features_from_bbox((west, south, east, north), tags=tags)
    except TypeError:
        gdf = ox.features_from_bbox(north, south, east, west, tags=tags)
    cent = gdf.geometry.representative_point()
    name = gdf["name"] if "name" in gdf else pd.Series([""] * len(gdf), index=gdf.index)
    beds = pd.to_numeric(gdf["beds"], errors="coerce") if "beds" in gdf else np.nan
    return pd.DataFrame({"name": name.fillna("").values, "lon": cent.x.values, "lat": cent.y.values,
                         "beds": beds if np.isscalar(beds) else beds.values, "source": "OSM"})


def dghs_hospitals(path):
    """CSV exported from the DGHS facility registry / DGHS hospital list.
    Required columns: name, lat, lon. Optional: beds, type."""
    df = pd.read_csv(path)
    df["source"] = "DGHS"
    return df


def merge_and_snap(nodes, hosp, dedup_m=80.0, max_snap_m=500.0):
    lon0, lat0 = nodes.attrs.get("origin", (nodes.lon.mean(), nodes.lat.mean()))
    hx, hy = to_local_xy(hosp.lon.values, hosp.lat.values, lon0, lat0)
    hosp = hosp.assign(x=hx, y=hy).reset_index(drop=True)
    # prefer DGHS rows over OSM rows when two records are within dedup_m
    hosp = hosp.sort_values("source").reset_index(drop=True)  # "DGHS" < "OSM"
    keep, tree = [], cKDTree(hosp[["x", "y"]].values)
    dropped = set()
    for i in range(len(hosp)):
        if i in dropped:
            continue
        keep.append(i)
        for j in tree.query_ball_point(hosp.loc[i, ["x", "y"]].values, dedup_m):
            if j != i:
                dropped.add(j)
    hosp = hosp.loc[keep].reset_index(drop=True)
    d, nid = cKDTree(nodes[["x", "y"]].values).query(hosp[["x", "y"]].values)
    hosp["nid"], hosp["snap_m"] = nid, d
    hosp = hosp[hosp.snap_m <= max_snap_m].reset_index(drop=True)
    hosp.insert(0, "hid", np.arange(len(hosp)))
    return hosp
