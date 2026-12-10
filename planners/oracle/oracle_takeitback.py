"""TakeItBack grasp checks: the shared cup grasp ladder for the TakeIt and TakeItBack planners."""

import numpy as np
import sapien

from robots.fetch.utils import compute_box_grasp_thin_side_info

FINGER_LENGTH = 0.025






def _tcp_to(agent, point):
    """Distance from TCP to point in metres."""
    tcp = agent.tcp.pose.p[0].cpu().numpy()
    return float(np.linalg.norm(tcp - np.asarray(point, dtype=float)))
