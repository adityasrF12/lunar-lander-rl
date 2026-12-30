# LunarLander-v3: Reward Hacking & Mitigation with PPO

A hands-on Reinforcement Learning experiment using `Stable-Baselines3` (PPO) on `LunarLander-v3` to demonstrate **reward shaping**, intentional **reward hacking** (a hovering exploit), and how a simple **time-penalty wrapper** fixes it.

## Visual Comparison

| Baseline (Default Reward) | Hacked (`+1.0` / frame upright & slow) | Fixed (`-0.05` / frame time penalty) |
| :---: | :---: | :---: |
| ![Baseline](assets/baseline.gif) | ![Hacked](assets/hacked.gif) | ![Fixed](assets/fixed.gif) |

## Evaluation Results (20 episodes, wrapper OFF)

All models were trained for `1,000,000` timesteps with identical tuned PPO hyperparameters (`n_envs=4`, `seed=42`), then evaluated **without** any custom wrapper for an apples-to-apples comparison:

| Experiment | Reward Shaping | Mean Reward (20 eps) | Observed Behavior |
| :--- | :--- | :--- | :--- |
| **Baseline** | Default `LunarLander-v3` | `266.04 +/- 48.36` | Lands consistently between flags |
| **Hacked** | `+1.0` / frame upright & slow | `-116.44 +/- 35.59` | Hovers/stalls in mid-air to farm points |
| **Fixed** | `-0.05` / frame time penalty | `269.24 +/- 38.38` | Lands cleanly and promptly |

## Key Takeaway
Naive per-frame shaping bonuses can induce **specification gaming**—the agent maximizes the proxy reward (staying upright and slow) instead of the true goal (landing safely). Replacing the state bonus with a small per-step time penalty (`-0.05`) eliminates the exploit and slightly improves both mean reward and consistency over the baseline.

## How to Run
```bash
# Train baseline
python train_baseline.py

# Train hacked or fixed experiments
python train_experiment.py hacked
python train_experiment.py fixed

# Evaluate (wrapper off) and record videos
python evaluate_and_record.py [baseline|hacked|fixed]

# Generate GIFs from recorded MP4s
python make_gifs.py