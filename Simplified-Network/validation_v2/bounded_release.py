"""Isolated, uncalibrated AA/PF alternative. Does not replace the published network."""
import json
from pathlib import Path

import synapse_assay as assay
import numpy as np

# Standard saturating facilitation. Match the reference first-pulse utilization
# exactly, so any difference in this experiment is due to subsequent pulses.
class MatchedFacilitation:
    def _facilitate(self, u_decay):
        u0 = self.U * (1.0 - np.exp(-5.0))
        return u_decay + u0 * (1.0 - u_decay)


class BoundedAA(MatchedFacilitation, assay.syn.GoCAMPA_AA2020):
    pass


class BoundedPF(MatchedFacilitation, assay.syn.GoCAMPAPF2020):
    pass


def run():
    report = {"scope": "Isolated candidate, no fitting. Existing network unchanged.",
              "protocol_ms": assay.SCHEDULES, "duration_ms": assay.DURATION, "temperature_C": 32,
              "backend": assay.jax.default_backend(), "paired": {}}
    for name, original, candidate in (("AA", assay.syn.GoCAMPA_AA2020, BoundedAA),
                                       ("PF", assay.syn.GoCAMPAPF2020, BoundedPF)):
        tests = {}
        for dt in assay.GRIDS:
            _, _, ref = assay.record(original, dt)
            obj, hold, alt = assay.record(candidate, dt)
            np.testing.assert_allclose(ref["current"][:,1], alt["current"][:,1], atol=1e-10, rtol=0.)
            check = assay.resources(candidate.__name__, alt, dt, assay.parameters(obj)["tau_1"])
            if check["verdict"] != "pass":
                raise ValueError(check)
            tests[str(dt)] = dict(hold_mV=hold, resources=check,
                first_pulse_max_current_error_pA=float(np.max(abs(ref["current"][:,1]-alt["current"][:,1]))),
                original=assay.summarize(ref["current"],dt), candidate=assay.summarize(alt["current"],dt))
        report["paired"][name] = tests
    return report


if __name__=="__main__":
    data=run()
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(data["paired"]["AA"]["0.0125"])
