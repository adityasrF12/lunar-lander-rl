import os
import sys
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from envs.reward_wrappers import HoverHackWrapper, FixedRewardWrapper

MODE = sys.argv[1]  # "hacked" or "fixed"
WRAPPER_MAP = {
    "hacked": HoverHackWrapper,
    "fixed": FixedRewardWrapper,
}

assert MODE in WRAPPER_MAP, "Usage: python train_experiment.py [hacked|fixed]"

os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

env = make_vec_env(
    "LunarLander-v3",
    n_envs=4,
    seed=42,
    wrapper_class=WRAPPER_MAP[MODE],
)

model = PPO(
    "MlpPolicy",
    env,
    n_steps=1024,
    batch_size=64,
    n_epochs=4,
    gamma=0.999,
    gae_lambda=0.98,
    ent_coef=0.01,
    verbose=1,
    tensorboard_log="./logs/",
    seed=42,
)

model.learn(total_timesteps=1_000_000, tb_log_name=f"ppo_{MODE}")
model.save(f"models/ppo_{MODE}")

env.close()