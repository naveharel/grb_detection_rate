"""Evaluate extra UI markers on the same model as the displayed surface."""
import math

import standalone_bridge as bridge


def reference_points(params, coordinates):
    """Only (pointings, cadence in seconds) may vary between markers."""
    state = bridge._build_models(params)
    kwargs = bridge._cr_kwargs_from_state(state)
    del kwargs["color_on"]
    max_fields = math.floor(state["N_exp_max"])
    points = {}
    for key, (pointings, cadence) in coordinates.items():
        fields = min(pointings, max_fields)
        values = bridge._eval_point(
            fields, cadence, state["i_det"], model_day=state["model_day"],
            f_night=state["f_night"], **kwargs)
        rate, exposure, q, distance = map(bridge._nan_to_none, values)
        if rate is None or rate <= 0 or math.log10(rate) < bridge.ZMIN_DISPLAY_LOG10:
            rate = exposure = q = distance = None
        points[key] = dict(n=fields, cadence=cadence, rate=rate,
                           exposure=exposure, q=q, distance=distance)
    return points
