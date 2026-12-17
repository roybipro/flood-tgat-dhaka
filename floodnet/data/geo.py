import numpy as np

R_EARTH = 6_371_000.0


def to_local_xy(lon, lat, lon0, lat0):
    """Equirectangular projection to metres around (lon0, lat0). Accurate to <0.5% over a city."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    x = np.radians(lon - lon0) * R_EARTH * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * R_EARTH
    return x, y


def idw_weights(px, py, gx, gy, power=2.0):
    """Inverse-distance weights from points (px,py) to grid points (gx,gy). Returns [N, G]."""
    d = np.hypot(px[:, None] - gx[None, :], py[:, None] - gy[None, :]) + 1.0
    w = d ** (-power)
    return (w / w.sum(1, keepdims=True)).astype(np.float32)
