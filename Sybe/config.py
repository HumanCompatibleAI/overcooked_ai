"""Central place for constants and paths."""
from pathlib import Path

# Environment settings
LAYOUT_NAME = "cramped_room"
HORIZON = 400

# Viewer and GIF settings
VIEWER_FPS = 30
GIF_FPS = 10
HUD_HEIGHT = 60
BG_COLOR = (153, 102, 0)
    
# Experiment name -> (agent type of player 0, agent type of player 1).
# Mixed pairs are added as new entries, e.g. "random_ddqn": ("random", "ddqn").
EXPERIMENTS = {
    "random": ("random", "random"),
    "ddqn_baseline": ("ddqn_baseline", "ddqn_baseline"),
    "independent_curiosity": ("independent_curiosity", "independent_curiosity"),
    "shared_curiosity": ("shared_curiosity", "shared_curiosity"),
}

# Paths are relative to this file, so scripts work from any working directory
BASE_DIR = Path(__file__).resolve().parent