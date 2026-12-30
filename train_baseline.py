import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

env = make_vec_env("LunarLander-v3", n_envs=4, seed=42)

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

model.learn(total_timesteps=1_000_000, tb_log_name="ppo_baseline_tuned")
model.save("models/ppo_baseline")

env.close()