import sys
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

NAME = sys.argv[1]  # "baseline", "hacked", or "fixed"
MODEL_PATH = f"models/ppo_{NAME}"
VIDEO_FOLDER = f"videos/{NAME}"

# Evaluate WITHOUT any custom wrapper so scores are apples-to-apples
eval_env = Monitor(gym.make("LunarLander-v3"))
model = PPO.load(MODEL_PATH)

mean_reward, std_reward = evaluate_policy(
    model, eval_env, n_eval_episodes=20, deterministic=True
)
print(f"[{NAME}] True Mean Reward (20 eps, wrapper OFF): {mean_reward:.2f} +/- {std_reward:.2f}")
eval_env.close()

# Record 2 sample episodes
rec_env = gym.make("LunarLander-v3", render_mode="rgb_array")
rec_env = RecordVideo(
    rec_env,
    video_folder=VIDEO_FOLDER,
    episode_trigger=lambda ep: ep < 2,
    name_prefix=NAME,
)

for ep in range(2):
    obs, info = rec_env.reset(seed=100 + ep)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = rec_env.step(action)
        done = terminated or truncated

rec_env.close()
print(f"Saved videos to {VIDEO_FOLDER}/")