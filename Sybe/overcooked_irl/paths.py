import config

def next_run_dir(experiment, name=None):
    """Create and return experiments/<experiment>/run_XXXX, or run_XXXX_<name> if a name is given"""
    if experiment not in config.EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}. Must be one of {list(config.EXPERIMENTS)}")
    exp_dir = config.BASE_DIR / "experiments" / experiment
    # The number is the part after "run_", so named runs (run_0004_lr_test) are counted too
    ids = [p.name.split("_")[1] for p in exp_dir.glob("run_*")]
    numbers = [int(i) for i in ids if i.isdigit()]
    run_id = f"{max(numbers, default=0) + 1:04d}"
    run_dir = exp_dir / (f"run_{run_id}_{name}" if name else f"run_{run_id}")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir

def episode_dir(run_dir, game_idx):
    """Create and return run_dir/episodes/episode_XXXXXX, numbered by the game's index in the run"""
    path = run_dir / "episodes" / f"episode_{game_idx:06d}"
    path.mkdir(parents=True, exist_ok=True)
    return path