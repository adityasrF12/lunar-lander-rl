import gymnasium as gym


class HoverHackWrapper(gym.Wrapper):
    """Intentionally flawed shaping: rewards staying upright & slow every frame."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        vx, vy, angle = obs[2], obs[3], obs[4]

        # Upright and slow? Give +1.0 per frame (encourages hovering!)
        if abs(angle) < 0.1 and abs(vx) < 0.2 and abs(vy) < 0.2:
            reward += 1.0

        return obs, reward, terminated, truncated, info


class FixedRewardWrapper(gym.Wrapper):
    """Fixes reward hacking by penalizing elapsed time per frame."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Small time penalty so hovering/stalling loses points
        reward -= 0.05

        return obs, reward, terminated, truncated, info