"""
Graph-Flow Exploration Package

Modular exploration system using graph-based high-level planning
and flow matching for local trajectory planning.

Modules:
- exploration_config: Constants and configuration loading
- flow_planner: Local trajectory planning with flow matching
- high_level_planner: Graph-based waypoint management
- graph_utils: Cell graph data structures (CellNode, CellManager)
- flow_viz_utils: Trajectory sampling and visualization
- frontier_utils: Frontier detection and selection
- lama_utils: LAMA model utilities
- visualization: Plotting functions

Note: Import modules directly to avoid circular dependencies:
    from scripts.graph_flow.exploration_config import DELTA_SCALE
    from scripts.graph_flow.graph_utils import CellManager
"""

# Only expose config constants at package level (minimal dependencies)
from .exploration_config import (
    DELTA_SCALE,
    CELL_SIZE,
    WAYPOINT_REACHED_TOLERANCE,
    WAYPOINT_STALE_STEPS,
    MAX_TARGET_DISTANCE,
    MAX_GHOST_DISTANCE,
    MAX_VAR_THRESHOLD,
    FLOW_CROP_RADIUS,
    FLOW_NUM_STEPS,
    TRAJECTORY_NUM_SAMPLES,
    GOAL_PERTURB_STD,
)
