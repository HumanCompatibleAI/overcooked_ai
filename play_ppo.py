"""Run the existing Overcooked browser demo locally with the class checkpoint."""
import argparse
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / "src/overcooked_demo/server"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["main", "human-v2"], default="human-v2")
    version = parser.parse_args().model
    checkpoint = ROOT / "results/ppo" / version / "policy.pt"
    if not checkpoint.is_file():
        sys.exit(f"Missing trained model: {checkpoint}")
    os.environ.update(FLASK_ENV="local", HOST="127.0.0.1", PORT="5050",
                      CLASS_PPO_CHECKPOINT=str(checkpoint),
                      OVERCOOKED_DATA_DIR=str(ROOT / "results/human-play" / version))
    sys.path[:0] = list(map(str, (SERVER, ROOT / "src", ROOT / ".demo-deps", ROOT / ".ppo-deps")))
    os.chdir(SERVER)
    print(f"Loaded demo configuration for {version}. Open http://127.0.0.1:5050 and click Create Game.", flush=True)
    runpy.run_path(str(SERVER / "app.py"), run_name="__main__")
