"""Non-learned baselines."""
import numpy as np


def persistence(hist, q, bundle):
    """Tomorrow looks like today: predicted state at t+h = observed state at t."""
    state, _, _ = hist.query(q["eid"], q["t"])
    return state + 1e-3 * bundle.rain_features(q["eid"], q["t"])[:, 1]  # rain only breaks ties


def edgebank(hist, q, bundle):
    """EdgeBank (Poursafaei et al. 2022) adapted to segments: 'has this segment flooded before?'."""
    _, _, n = hist.query(q["eid"], q["t"])
    return (n > 0).astype(np.float32)


def edgebank_rain(hist, q, bundle):
    """'It flooded here before and it is raining now': past flood count x recent rain, plus current state."""
    state, _, n = hist.query(q["eid"], q["t"])
    rain6 = np.expm1(bundle.rain_features(q["eid"], q["t"])[:, 2])
    return state + np.log1p(n) * np.log1p(rain6)


HEURISTICS = {"persistence": persistence, "edgebank": edgebank, "edgebank_rain": edgebank_rain}
