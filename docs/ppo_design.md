# Cooperative PPO on Cramped Room

The question is whether a chef trained in self-play helps an imperfect teammate deliver more soup than a uniformly random chef does. The experiment uses the repository's real two-player Overcooked environment, movement and collision logic, cooking timer, serving events, and rewards.

## Policy and environment

- Both training chefs share a network. Each sees the built-in 26-channel spatial encoding from its own perspective. The 5 × 4 kitchen gives 520 inputs per chef. The channels describe terrain, both chefs and orientations, objects, pot contents and cooking status, and end-of-episode urgency. The layout has a fixed three-onion order. The encoding supplies an urgency flag near the horizon rather than an exact clock.
- A two-layer MLP (64 tanh units each) produces six categorical action logits and a scalar state value. Actions are north, south, east, west, stay, and interact. Each timestep both chefs independently sample a primitive action. A finite episode ends after 200 simultaneous steps or an environment terminal state.
- We select the repository's classic cooking rules (`old_dynamics=True`), which start cooking when the third onion enters the pot. The environment counts successful deliveries and awards sparse team reward. PPO trains on (team delivery reward + both players' built-in shaping rewards) / 10. Shaping rewards useful dish pickups, ingredient placement, and cooked soup pickup. Evaluation uses only the sparse score and delivery counts.
- Four complete episodes form an update. Compute advantages per player with GAE (discount 0.99, lambda 0.95, zero terminal bootstrap). Flatten the trajectories after computing advantages. Normalize advantages across the batch. Run four epochs of shuffled minibatches of 128, clipping policy ratios at 1 ± 0.2. Use critic MSE weight 0.5, entropy bonus 0.01, Adam learning rate 0.0003, and gradient norm cap 0.5.
- Player perspectives share weights, collection uses frozen old action log probabilities, and only the training command takes optimizer steps. Seed Python, NumPy, and PyTorch. Evaluate by sampling from the learned distribution with recorded seeds. Checkpoints contain weights and run settings for inference.

## Comparison

For the main evaluation, replace one chef with PPO, uniform random, or the repository's GreedyHumanModel. Hold the teammate fixed to a greedy planner that skips its turn with probability 0.2. Alternate focal seats and reuse the same episode seeds and partner skip draws across conditions. The partner can deliver on its own. Team-score differences estimate how well each pairing works. Evaluate self-play separately to check that a pair of trained agents can cook without a scripted partner.

The upstream RLlib pipeline imports legacy Gym, Ray and TensorFlow. The native implementation uses the existing game API with CPU PyTorch. Historical human trajectories and the interactive demo exist in the repository. The scripted teammate serves as a repeatable proxy for an imperfect collaborator. Human performance and transfer to new kitchens require separate measurements.
