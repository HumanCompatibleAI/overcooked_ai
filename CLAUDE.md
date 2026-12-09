
# Overcooked-AI: Intrinsically Motivated Reinforcement Learning

## Project
Master's thesis project investigating intrinsic motivation in
multi-agent reinforcement learning using Overcooked-AI.

## Research direction
- Baseline: Double Deep Q-Network (DDQN).
- Both players use learned agents.
- Independent Q-networks for each player.
- Initial approach: Decentralized Training and Decentralized Execution (DTDE).
- Compare extrinsic-only learning against intrinsic reward methods.
- Candidate intrinsic methods:
  - Count-based exploration (state novelty).
  - Prediction-based curiosity (transition surprise).

These choices may change as the research develops.

## Scope of the project

Some of the original Overcooked-AI repository contains functionality
that is outside the scope of this thesis.

Prioritize understanding and using:
- Environment dynamics and state transitions.
- MDP and state representations.
- Available actions and reward calculations.
- Environment interfaces.
- Existing agent and evaluation interfaces.

Human-AI interaction, human demonstrations and unrelated
experimental functionality are generally outside the scope
of this project unless they are dependencies of functionality
we need.

## Python environment

- The project uses a local Python virtual environment named `.venv`
  in the repository root.
- Use this environment when running Python scripts, tests or installing
  project dependencies.
- Do not use the global Python installation or another Conda environment.
- Do not install or upgrade dependencies without discussing it first.

## Architecture
- `Sybe/`: My personal working directory, used for experiments, outputs, training results, graphs and visualizations.
- `Sybe/overcooked_irl/`: Python package containing the project's source code and implementation.
- The original Overcooked-AI code should not be modified unless necessary.

Respect the existing project structure. Do not introduce
additional top-level source directories without discussion.

## Working with the original repository

- Treat the original Overcooked-AI implementation as read-only.
- Do not modify original files unless explicitly instructed.
- Prefer extending functionality through `Sybe/`.
- Reuse existing environment functionality rather than
  unnecessarily reimplementing it.
- Verify existing interfaces before making assumptions
  about how the environment works.

## Experiments

- For reproducibility, every experiment run must record its random seed and configuration.
- Store these in the corresponding run directory:
  `Sybe/experiments/<experiment_type>/run_<run_id>/`.
- The configuration should contain all relevant hyperparameters and environment settings needed to reproduce the run.

## Development guidelines
- Prefer modular, readable Python code.
- Keep environment interaction separate from RL algorithms.
- Keep training, agents, networks and replay buffers logically separate.
- Avoid unnecessary abstractions.
- Follow existing naming conventions.
- Explain architectural changes before implementing them.
- Do not commit, push or merge code to github without permission.

## Working methodology
- Understand existing code before proposing modifications.
- For non-trivial tasks, first explain the proposed approach,
  affected files and important design decisions.
- Wait for my approval before implementing architectural changes
  or changes involving multiple modules.
- Prefer small, incremental changes.
- Explain important implementation decisions.
- Add tests for new functionality where appropriate.
- Never silently change existing interfaces.
- Do not assume an algorithmic design decision is final.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, use the graph before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. For a precise structural lookup, run a terse `file:line` command — `graphify def NAME`, `graphify callers NAME` / `graphify callees NAME` (add `--depth 3` for callers of callers), `graphify chain FROM TO`, `graphify importers FILE`, `graphify tests NAME`, or `graphify outline FILE`; `callers` already cross-checks with rg, so do not grep again to confirm. Use `graphify query "<question>"` for a broad question about how a feature spans files. Read raw files only for the lines these commands point to. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
