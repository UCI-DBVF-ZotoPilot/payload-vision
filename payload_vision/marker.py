"""Physical ring-edge geometry of the payload marker, for ring labelling (payload_vision.rings).

Heights are metres above the payload's bottom face (the payload frame of sim2real/assets/payload). The
painted bands sit on the funnel cone (~24 deg), so each edge has its own height: off nadir, each edge's
ellipse centre lies on the image of the payload axis at that height (up to 2 px apart). Radii are the
paint plan radii (sim2real renders: "0.055:0.075,0.095:0.125,0.130:0.148@kN", floor "0.010:0.025");
heights are the top surface of payload_funnel_part2.ply at those radii (measured 2026-12-14, +/- 1 mm).
On the renders, with the twin's 0.3 % optics magnification removed (sim2real 62205bc), the band edges'
fitted heights agree with these to 0.6 mm (tracking_tests accuracy_pass_2, fit_edge_heights.py).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RingEdge:
    name: str
    r_m: float                  # plan radius
    z_m: float                  # height above the payload's bottom face
    polarity: int               # +1: image brighter going outward (inner edge of a white band), -1: darker, 0: either


@dataclass(frozen=True)
class RingGeometry:
    edges: tuple[RingEdge, ...]
    bands: tuple[tuple[str, str], ...]   # (inner edge, outer edge) of each white band used for midlines
    inner: tuple[str, ...]               # edges used when no band pair is found
    z_ref_m: float                       # plane the labelled centre is reported in

    def edge(self, name: str) -> RingEdge:
        return next(e for e in self.edges if e.name == name)


DBVF_RINGS_V1 = RingGeometry(
    edges=(
        RingEdge("floor_in", 0.010, 0.3103, +1), RingEdge("floor_out", 0.025, 0.3103, -1),
        RingEdge("hole", 0.044, 0.385, 0),
        RingEdge("b1_in", 0.055, 0.3905, +1), RingEdge("b1_out", 0.075, 0.4000, -1),
        RingEdge("b2_in", 0.095, 0.4093, +1), RingEdge("b2_out", 0.125, 0.4234, -1),
        RingEdge("code_in", 0.130, 0.4260, 0),       # sectored code band: polarity varies around the ring
        RingEdge("code_out", 0.148, 0.4283, -1),
    ),
    bands=(("b1_in", "b1_out"), ("b2_in", "b2_out")),
    inner=("hole", "b1_in", "b2_in"),
    z_ref_m=0.405,                                    # sim2real geometry.json ring_z_m (truth plane)
)
