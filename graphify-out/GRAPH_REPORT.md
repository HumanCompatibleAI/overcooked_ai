# Graph Report - overcooked_ai  (2026-12-08)

## Corpus Check
- Large corpus: 134 files · ~1,531,573 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 2290 nodes · 4996 edges · 135 communities (55 shown, 80 thin omitted)
- Extraction: 87% EXTRACTED · 13% INFERRED · 0% AMBIGUOUS · INFERRED: 668 edges (avg confidence: 0.87)
- Token cost: 96,667 input · 0 output

## Community Hubs (Navigation)
- D3 Library (minified) A
- OvercookedState Core
- OvercookedEnv Rollouts
- Behavior Cloning TF2
- Benchmarking Utils & Stats
- D3/jQuery Minified B
- jQuery Minified
- Babel Minified A
- ObjectState & SoupState
- Actions & Visualization Deps
- Agent Groups & Pairs
- Demo Flask Server
- Plotting & Git Utils
- Human Data Processing
- AgentEvaluator
- State Visualizer
- Motion Planner
- PPO RLlib Model
- Demo Game Base
- MDP Schedule Tests
- RLlib Evaluation
- Joint Motion Planner
- Medium-Level Action Manager
- D3 Minified C
- Demo Game Config
- RLlib Dependencies
- BC Model Loading & Eval
- Sybe Export & Paths
- Pygame Rendering Utils
- Babel Minified B
- Overcooked Multi-Agent RLlib Env
- Human Data Tests
- OvercookedGridworld MDP
- D3 Minified D
- Dummy Demo Game
- State Featurization
- JS Graphics v2.2
- D3 Minified E
- Greedy Human Model
- Recipe Model
- JS Graphics v2.1
- D3 Minified F
- Planner Module Deps
- Human Trial Processing
- Search Priority Queue
- D3 Minified G
- Layout Grid
- Layout Generator
- Demo Server Utils
- Search Graph
- Docker Compose Config
- Joint Planner Tests
- BC RLlib Policy
- Joint Actions & Layout Loading
- Pot State Queries
- Overcooked Demo Game
- Overcooked Tutorial Game
- JS Graphics v1
- JS Graphics v2
- Trajectory JSON Loading
- Agent Base Class
- PlayerState
- D3 Minified H
- Codecov Config
- CI Test Workflow
- Recipe Tests
- Thesis Research Design
- D3 Minified I
- RLlib Env Tests
- Random Agent
- PPO RLlib Tests
- Gym Overcooked Wrapper
- Sybe OvercookedInterface
- Overcooked Core Docs
- Disjoint Sets
- RLlib Training Callbacks
- Human-Aware RL Docs
- Benchmark Papers & Docs
- AgentFromPolicy
- D3 Minified J
- Soup State Tests
- NN Policy
- D3 Minified K
- D3 Minified L
- MDP Params Generator
- Start State Functions
- Demo Deployment Docs
- Intrinsic Motivation Concepts
- Sybe Simulation
- Recipe Configuration
- Sybe Pygame Viewer
- PPO Training Docs
- Sample Agent
- Direction Actions
- Layout Fringe
- PPO From-Params Client
- Multi-Frame Sprites
- Dummy JS Graphics
- Bootstrap Minified
- Test Runner Script
- Overcooked Exception
- Agent Module Docs
- Demo Down Script
- Demo Up Script
- PR Checklist
- PR Template
- Pyproject Config

## God Nodes (most connected - your core abstractions)
1. `OvercookedGridworld` - 107 edges
2. `OvercookedState` - 66 edges
3. `n()` - 62 edges
4. `AgentEvaluator` - 60 edges
5. `OvercookedEnv` - 56 edges
6. `t()` - 55 edges
7. `Action` - 48 edges
8. `Recipe` - 48 edges
9. `i()` - 43 edges
10. `StateVisualizer` - 42 edges

## Surprising Connections (you probably didn't know these)
- `State potential / delta potential reward shaping` --semantically_similar_to--> `Intrinsic Motivation / Intrinsic Reward`  [INFERRED] [semantically similar]
  src/overcooked_ai_py/data/testing/test_display_phi/expected.txt → CLAUDE.md
- `create_agent()` --uses--> `RandomAgent`  [INFERRED]
  Sybe/overcooked_irl/agent_factory.py → src/overcooked_ai_py/agents/agent.py
- `create_agent_pair()` --uses--> `AgentPair`  [INFERRED]
  Sybe/overcooked_irl/agent_factory.py → src/overcooked_ai_py/agents/agent.py
- `OvercookedInterface` --uses--> `Action`  [INFERRED]
  Sybe/overcooked_irl/environment.py → src/overcooked_ai_py/mdp/actions.py
- `OvercookedInterface` --uses--> `OvercookedEnv`  [INFERRED]
  Sybe/overcooked_irl/environment.py → src/overcooked_ai_py/mdp/overcooked_env.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Thesis research design: DDQN with independent Q-nets under DTDE plus intrinsic rewards** — claude_ddqn_baseline, claude_independent_q_networks, claude_dtde, claude_count_based_exploration, claude_prediction_based_curiosity [EXTRACTED 1.00]
- **Overcooked Demo Flask template pages** — src_overcooked_demo_server_static_templates_index_index_page, src_overcooked_demo_server_static_templates_instructions_instructions_page, src_overcooked_demo_server_static_templates_predefined_predefined_page, src_overcooked_demo_server_static_templates_tutorial_tutorial_page [INFERRED 0.95]
- **Human data to BC/PPO training pipeline** — src_human_aware_rl_static_human_data_readme_raw_schema, src_human_aware_rl_static_human_data_readme_process_dataframes, src_human_aware_rl_readme_behavior_cloning, src_human_aware_rl_readme_ppo_rllib [INFERRED 0.85]

## Communities (135 total, 80 thin omitted)

### Community 0 - "D3 Library (minified) A"
Cohesion: 0.03
Nodes (26): at(), br(), cr(), ct(), et(), fr(), ft(), ht() (+18 more)

### Community 1 - "OvercookedState Core"
Cohesion: 0.08
Nodes (7): OvercookedState, cooking_soup_obj(), done_soup_obj(), idle_soup_obj(), soup_obj(), TestMediumLevelActionManagerSimple, TestMotionPlanner

### Community 2 - "OvercookedEnv Rollouts"
Cohesion: 0.05
Nodes (4): OvercookedEnv, append_dictionaries(), random_joint_action(), TestOvercookedEnvironment

### Community 3 - "Behavior Cloning TF2"
Cohesion: 0.07
Nodes (20): build_bc_model(), _build_lstm_model(), _build_model(), evaluate_bc_model(), get_bc_params(), _get_observation_shape(), load_data(), LstmStateResetCallback (+12 more)

### Community 4 - "Benchmarking Utils & Stats"
Cohesion: 0.05
Nodes (19): add_means_and_stds_from_df(), mdp_fn_random_choice(), dict_mean_and_std_err(), fix_filetype(), load_dict_from_file(), load_dict_from_txt(), load_pickle(), mean_and_std_err() (+11 more)

### Community 5 - "D3/jQuery Minified B"
Cohesion: 0.10
Nodes (49): b(), be(), c(), i(), r(), u(), ce(), d() (+41 more)

### Community 6 - "jQuery Minified"
Cohesion: 0.06
Nodes (37): nt(), an(), at(), bt(), ct(), er(), ft(), gn() (+29 more)

### Community 7 - "Babel Minified A"
Cohesion: 0.20
Nodes (44): a(), r(), b(), c(), t(), d(), E(), f() (+36 more)

### Community 10 - "Agent Groups & Pairs"
Cohesion: 0.08
Nodes (7): AgentGroup, AgentPair, FixedPlanAgent, TestBasicAgents, TestFeaturizations, TestGymEnvironment, TestTrajectories

### Community 11 - "Demo Flask Server"
Cohesion: 0.10
Nodes (26): cleanup_game(), _create_game(), creation_params(), debug(), _ensure_consistent_state(), get_agent_names(), get_curr_game(), get_curr_room() (+18 more)

### Community 12 - "Plotting & Git Utils"
Cohesion: 0.06
Nodes (16): get_statistics(), get_value(), accuracy(), create_dir_if_not_exists(), cross_entropy(), delete_dir_if_exists(), get_current_commit_hash(), get_dict_stats() (+8 more)

### Community 13 - "Human Data Processing"
Cohesion: 0.08
Nodes (21): convert_joint_df_trajs_to_overcooked_single(), df_traj_to_python_joint_traj(), extract_df_for_worker_on_layout(), get_human_player_index_for_df(), is_button_press(), is_interact(), joint_state_trajectory_to_single(), json_action_to_python_action() (+13 more)

### Community 15 - "State Visualizer"
Cohesion: 0.10
Nodes (3): StateVisualizer, get_hud_recipes_surface(), render_soup()

### Community 17 - "PPO RLlib Model"
Cohesion: 0.07
Nodes (8): _env_creator(), main(), my_config(), run(), RllibLSTMPPOModel, RllibPPOModel, run_experiments.sh script, run_ppo_bc_experiments.sh script

### Community 19 - "MDP Schedule Tests"
Cohesion: 0.09
Nodes (8): is_iterable(), TestAgentEvaluatorStatic, params_schedule_fn_constant_05_05(), params_schedule_fn_constant_07_03(), params_schedule_fn_constant_09_01(), params_schedule_fn_interval(), TestParamScheduleFnConstant, TestParamScheduleFnInterval

### Community 20 - "RLlib Evaluation"
Cohesion: 0.09
Nodes (10): evaluate(), get_rllib_eval_function(), _evaluate(), RllibUtilsTest, get_base_ae(), get_base_env(), get_base_mlam(), get_required_arguments() (+2 more)

### Community 23 - "D3 Minified C"
Cohesion: 0.11
Nodes (26): fo(), e(), r(), ho(), hr(), ii(), i(), o() (+18 more)

### Community 24 - "Demo Game Config"
Cohesion: 0.09
Nodes (5): DummyAI, DummyComputeAI, DummyOvercookedGame, fix_bc_path(), StayAI

### Community 25 - "RLlib Dependencies"
Cohesion: 0.13
Nodes (6): _env_creater(), main(), run(), gen_trainer_from_params(), load_trainer(), save_trainer()

### Community 26 - "BC Model Loading & Eval"
Cohesion: 0.14
Nodes (12): _get_base_ae(), load_bc_model(), eval_models(), evaluate_hp_bc(), evaluate_hp_ppo(), evaluate_ppo(), evaluate_ppo_bc(), get_agent_from_trainer() (+4 more)

### Community 27 - "Sybe Export & Paths"
Cohesion: 0.13
Nodes (9): main(), parse_args(), create_agent(), create_agent_pair(), save_frames(), save_gif(), stitch_gif(), next_episode_dir() (+1 more)

### Community 28 - "Pygame Rendering Utils"
Cohesion: 0.11
Nodes (10): cumulative_rewards_from_rew_list(), generate_temporary_file_path(), blit_on_new_surface_of_size(), run_static_resizeable_window(), scale_surface_by_factor(), vstack_surfaces(), ipython_images_slider(), display_f() (+2 more)

### Community 29 - "Babel Minified B"
Cohesion: 0.39
Nodes (26): t(), a(), b(), c(), d(), E(), f(), g() (+18 more)

### Community 31 - "Human Data Tests"
Cohesion: 0.12
Nodes (6): csv_to_df_pickle(), get_trajs_from_data(), train_test_split(), TestHumanDataConversion, TestProcessDataFrames, equal_dicts()

### Community 33 - "D3 Minified D"
Cohesion: 0.12
Nodes (24): ae(), e(), ee(), n(), ji(), t(), ki(), ku() (+16 more)

### Community 35 - "State Featurization"
Cohesion: 0.13
Nodes (4): make_closest_feature(), make_layer(), process_for_player(), pos_distance()

### Community 36 - "JS Graphics v2.2"
Cohesion: 0.15
Nodes (3): graphics_start(), GraphicsManager, OvercookedScene

### Community 37 - "D3 Minified E"
Cohesion: 0.12
Nodes (18): bt(), f(), i(), l(), f(), hu(), t(), ju() (+10 more)

### Community 40 - "JS Graphics v2.1"
Cohesion: 0.16
Nodes (3): graphics_start(), GraphicsManager, OvercookedScene

### Community 41 - "D3 Minified F"
Cohesion: 0.13
Nodes (18): fi(), e(), ge(), li(), e(), r(), pe(), e() (+10 more)

### Community 42 - "Planner Module Deps"
Cohesion: 0.14
Nodes (4): load_saved_action_manager(), load_saved_motion_planner(), NotConnectedError, manhattan_distance()

### Community 43 - "Human Trial Processing"
Cohesion: 0.14
Nodes (10): main(), write_csv(), display_state_dict_and_action(), forward_port_state_dict(), forward_port_state_json(), insert_cooking_interact(), is_insertion_needed(), main() (+2 more)

### Community 44 - "Search Priority Queue"
Cohesion: 0.13
Nodes (3): PriorityQueue, SearchNode, SearchTree

### Community 45 - "D3 Minified G"
Cohesion: 0.14
Nodes (15): a(), ar(), er(), gt(), ir(), lt(), me(), t() (+7 more)

### Community 48 - "Demo Server Utils"
Cohesion: 0.11
Nodes (3): create_dirs(), ThreadSafeDict, ThreadSafeSet

### Community 50 - "Docker Compose Config"
Cohesion: 0.11
Nodes (17): build, environment, ports, shm_size, volumes, BUILD_ENV, GRAPHICS, OVERCOOKED_BRANCH (+9 more)

### Community 57 - "JS Graphics v1"
Cohesion: 0.17
Nodes (3): graphics_start(), GraphicsManager, OvercookedScene

### Community 58 - "JS Graphics v2"
Cohesion: 0.17
Nodes (3): graphics_start(), GraphicsManager, OvercookedScene

### Community 59 - "Trajectory JSON Loading"
Cohesion: 0.27
Nodes (4): load_from_json(), get_file_count(), test_render_state_from_dict(), TestStateVisualizer

### Community 62 - "D3 Minified H"
Cohesion: 0.23
Nodes (15): ie(), ue(), a(), f(), g(), h(), i(), l() (+7 more)

### Community 63 - "Codecov Config"
Cohesion: 0.14
Nodes (13): codecov, max_report_age, require_ci_to_pass, status, coverage, precision, range, round (+5 more)

### Community 64 - "CI Test Workflow"
Cohesion: 0.14
Nodes (13): jobs, ubuntu_mdp_tests, on, name, run, uses, with, runs-on (+5 more)

### Community 67 - "Thesis Research Design"
Cohesion: 0.19
Nodes (12): Double Deep Q-Network (DDQN) Baseline, Decentralized Training Decentralized Execution (DTDE), Independent Q-networks per player, Overcooked-AI Intrinsically Motivated RL Thesis, Sybe/overcooked_irl package, JaxMARL server training, Methodology: per-agent state/action spaces and horizon type, Interactive pygame viewer with HUD (+4 more)

### Community 69 - "D3 Minified I"
Cohesion: 0.22
Nodes (12): ai(), ei(), u(), hi(), oi(), r(), qu(), i() (+4 more)

### Community 73 - "PPO RLlib Tests"
Cohesion: 0.18
Nodes (3): _clear_pickle(), set_global_seed(), TestPPORllib

### Community 77 - "Overcooked Core Docs"
Cohesion: 0.20
Nodes (9): overcooked_env.py (environment classes on MDP), overcooked_mdp.py (main game logic), Soup Delivery Task (up to 3 ingredients, cook, deliver), OvercookedState (JSON-serialized), Raw human data schema (state, joint_action, reward, ...), Demo index page (player/layout selection, lobby), Game instructions page (movement, cooking, orders, score), Recipe reward and cook-time rules (onion/tomato values, bonus orders) (+1 more)

### Community 80 - "Human-Aware RL Docs"
Cohesion: 0.25
Nodes (7): On the Utility of Learning about Humans for Human-AI Coordination (Carroll et al., NeurIPS 2019), Behavior Cloning (behavior_cloning_tf2.py), Human-Aware Reinforcement Learning module, Human Experiment Data (Mturk), process_dataframes.py (get_human_human_trajectories, csv_to_df_pickle), Processed human data schema, Human vs. human game mode

### Community 81 - "Benchmark Papers & Docs"
Cohesion: 0.22
Nodes (9): Evaluating the Robustness of Collaborative Agents (Knott et al., AAMAS 2021), layout_generator.py (random layouts), Overcooked-AI Benchmark Environment, testing/overcooked_test.py unit test suite, planning/planners.py and search.py (A* near-optimal planning), PantheonRL: A MARL Library (Sarkar et al., AAAI 2022), Installation via pip / uv, ZSC-Eval: Multi-agent Zero-shot Coordination Benchmark (Wang et al., NeurIPS 2024) (+1 more)

### Community 84 - "D3 Minified J"
Cohesion: 0.33
Nodes (9): ci(), a(), e(), i(), o(), r(), u(), di() (+1 more)

### Community 88 - "D3 Minified K"
Cohesion: 0.29
Nodes (4): fe(), e(), n(), he()

### Community 89 - "D3 Minified L"
Cohesion: 0.36
Nodes (8): jt(), kt(), re(), e(), i(), r(), t(), u()

### Community 92 - "Demo Deployment Docs"
Cohesion: 0.29
Nodes (7): Docker server deployment (up.sh / down.sh), JS graphics interface (graphics_start, graphics_end, drawState), Overcooked Demo web application, OvercookedGame.get_policy custom agent loading, Predefined experiments (config.json), Overcooked Demo server requirements (Flask, Flask-SocketIO, ray, ...), Predefined experiment page (waiting room)

### Community 93 - "Intrinsic Motivation Concepts"
Cohesion: 0.33
Nodes (6): Count-based Exploration (state novelty), Intrinsic Motivation / Intrinsic Reward, Prediction-based Curiosity (transition surprise), Expected text display of env rollout (test_display), Expected text display with state potential (test_display_phi), State potential / delta potential reward shaping

### Community 97 - "PPO Training Docs"
Cohesion: 0.33
Nodes (5): Trained PPO examples download link, PPO rllib training (ppo_rllib.py / ppo_rllib_client.py), RUN_ENV local/production hyperparameter defaults, move_agents.py / overcooked-demo-move CLI, Pre-trained rllib agent directory structure

### Community 104 - "PPO From-Params Client"
Cohesion: 0.40
Nodes (3): _env_creator(), my_config(), naive_params_schedule_fn()

## Knowledge Gaps
- **28 isolated node(s):** `overcooked_ai`, `RUN_ENV`, `Pull Request Template`, `PR Checklist (comments, docs, no warnings, tests)`, `Count-based Exploration (state novelty)` (+23 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 803 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **80 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `OvercookedGridworld` connect `OvercookedGridworld MDP` to `OvercookedEnv Rollouts`, `Behavior Cloning TF2`, `Benchmarking Utils & Stats`, `Actions & Visualization Deps`, `Agent Groups & Pairs`, `Human Data Processing`, `AgentEvaluator`, `Motion Planner`, `MDP Schedule Tests`, `Medium-Level Action Manager`, `Demo Game Config`, `Human Data Tests`, `State Featurization`, `Greedy Human Model`, `Planner Module Deps`, `Human Trial Processing`, `Layout Generator`, `Joint Actions & Layout Loading`, `Pot State Queries`, `Overcooked Demo Game`, `PlayerState`, `Recipe Value & Optimality`, `Soup Delivery & Event Logging`, `PPO RLlib Tests`, `Player Movement & Collisions`, `Sybe OvercookedInterface`, `Movement & Adjacency`, `Start State Functions`, `Direction Actions`, `Grid Validation`, `Ingredient Usefulness Checks`?**
  _High betweenness centrality (0.116) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `OvercookedGridworld` (e.g. with `TestHumanDataConversion` and `TestPPORllib`) actually correct?**
  _`OvercookedGridworld` has 19 INFERRED edges - model-reasoned connections that need verification._
- **What connects `overcooked_ai`, `RUN_ENV`, `Pull Request Template` to the rest of the system?**
  _28 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `D3 Library (minified) A` be split into smaller, more focused modules?**
  _Cohesion score 0.03196202531645569 - nodes in this community are weakly interconnected._
- **Why does `Action` connect `Actions & Visualization Deps` to `OvercookedEnv Rollouts`, `Behavior Cloning TF2`, `Benchmarking Utils & Stats`, `Agent Groups & Pairs`, `Human Data Processing`, `State Visualizer`, `Motion Planner`, `Joint Motion Planner`, `Demo Game Config`, `RLlib Dependencies`, `BC Model Loading & Eval`, `Pygame Rendering Utils`, `Overcooked Multi-Agent RLlib Env`, `OvercookedGridworld MDP`, `Greedy Human Model`, `Planner Module Deps`, `Layout Grid`, `Joint Actions & Layout Loading`, `Overcooked Demo Game`, `Overcooked Tutorial Game`, `Agent Base Class`, `Random Agent`, `Gym Overcooked Wrapper`, `Sybe OvercookedInterface`, `AgentFromPolicy`, `Movement & Adjacency`, `Sample Agent`?**
  _High betweenness centrality (0.065) - this node is a cross-community bridge._
- **Are the 12 inferred relationships involving `OvercookedState` (e.g. with `json_state_to_python_state()` and `forward_port_state_dict()`) actually correct?**
  _`OvercookedState` has 12 INFERRED edges - model-reasoned connections that need verification._
- **Should `OvercookedState Core` be split into smaller, more focused modules?**
  _Cohesion score 0.08298368298368299 - nodes in this community are weakly interconnected._