"""Entry point: simulate a game.

Run from anywhere:
    python Sybe/main.py                             # simulate a game
    python Sybe/main.py --save_frames               # save frames
    python Sybe/main.py --save_gif                  # save frames and a gif
    python Sybe/main.py --view_game                 # show pygame viewer
"""
import argparse

from overcooked_irl.agent_factory import create_agent_pair
import config
from overcooked_irl.export import save_frames, save_gif
from overcooked_irl.simulation import run_games
from overcooked_irl.viewer import run_viewer
from overcooked_irl.paths import next_episode_dir, next_run_dir

def parse_args(): 
    p = argparse.ArgumentParser(description="Overcooked simulation + visualization")
    p.add_argument("--layout", default=config.LAYOUT_NAME)
    p.add_argument("--horizon", type=int, default=config.HORIZON)
    p.add_argument("--num_games", type=int, default=1) # check
    p.add_argument(
        "--experiment",
        choices=config.EXPERIMENTS,
        default="random",
        help="Experiment configuration",
    )
    # p.add_argument("--save_frames", action="store_true", help="saves images of every timestep")
    p.add_argument("--save_frames", type=int, nargs="?", const=0, default=None, metavar="IDX", 
                       help="saves images of every timestep. Optionally specify the game index to save (default: 0)")
    p.add_argument("--save_gif", type=int, nargs="?", const=0, default=None, metavar="IDX", 
                       help="save images AND a gif. Optionally specify the game index to save (default: 0)") 
    p.add_argument("--view_game", type=int, nargs="?", const=0, default=None, metavar="IDX", 
                   help="show the pygame viewer, optionally for game IDX (default: 0)")
    return p.parse_args()


def main():
    args = parse_args()
    
    agent_pair = create_agent_pair(args.experiment, args.experiment)
    trajectories = run_games(agent_pair, args.layout, args.horizon, args.num_games)
    
    print(list(trajectories.keys()))
    print(trajectories["ep_states"][0])

    returns = trajectories["ep_returns"]
    print(f"Returns: {returns}  (mean: {returns.mean():.1f})")
    
    run_dir = config.BASE_DIR / "experiments" / args.experiment / "run_0001" # Testing run which overwrites previous run
    # run_dir = next_run_dir(args.experiment)
    
    episode_dir = run_dir / "episodes" / "episode_000001" # Testing episode which overwrites previous episode
    # episode_dir = next_episode_dir(run_dir)

    frames_dir = episode_dir / "frames"

    if args.save_gif is not None:
        save_gif(trajectories, frames_dir, fps=config.GIF_FPS, game_idx=args.save_gif)
        print(f"GIF and frames of game {args.save_gif} saved to: {frames_dir / '_trajectory.gif'}")
    elif args.save_frames is not None:
        save_frames(trajectories, frames_dir, game_idx=args.save_frames)
        print(f"Frames of game {args.save_frames} saved to: {frames_dir}")
    if args.view_game is not None: 
        print(f"Launching viewer for game {args.view_game}...")
        run_viewer(trajectories, game_idx=args.view_game)


if __name__ == "__main__":
    main()