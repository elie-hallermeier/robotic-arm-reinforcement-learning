import os
from typing import List

import gymnasium as gym
import gymnasium_robotics

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize


class SaveOnStepsCallback(BaseCallback):
    """
    Saves (model + VecNormalize) at specific global timesteps.
    Works with VecNormalize + VecEnv.

    Note: Timesteps are SB3 "total_timesteps" (global), not per-env.
    """

    def __init__(self, save_steps: List[int], save_dir: str = "checkpoints", verbose: int = 1):
        super().__init__(verbose=verbose)
        self.save_steps = sorted(save_steps)
        self.save_dir = save_dir
        self._next_index = 0

    def _init_callback(self) -> None:
        os.makedirs(self.save_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self._next_index >= len(self.save_steps):
            return True

        current_steps = self.num_timesteps
        target_steps = self.save_steps[self._next_index]

        if current_steps >= target_steps:
            step_str = str(target_steps)

            model_path = os.path.join(self.save_dir, f"sac_reach_{step_str}_steps")
            vecnorm_path = os.path.join(self.save_dir, f"sac_reach_vecnormalize_{step_str}_steps.pkl")

            # Save model
            self.model.save(model_path)

            # Save VecNormalize stats if present
            env = self.model.get_env()
            if isinstance(env, VecNormalize):
                env.save(vecnorm_path)
            else:
                raise RuntimeError("Expected VecNormalize env, but did not find it.")

            if self.verbose:
                print(f"Saved checkpoint at {target_steps} steps")
                print(f"  Model: {model_path}.zip")
                print(f"  VecNormalize: {vecnorm_path}")

            self._next_index += 1

        return True


def main() -> None:
    gym.register_envs(gymnasium_robotics)

    # Good default for M2 Pro, you can keep 16 or 24
    n_envs = 16

    env = make_vec_env(
        "FetchReachDense-v4",
        n_envs=n_envs,
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "spawn"},
    )

    # Normalize observations (important)
    env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
    )

    # More checkpoints early to see jitter, then spread out later
    save_steps = [
        2_000,
        5_000,
        10_000,
        20_000,
        40_000,
        60_000,
        80_000,
        100_000,
        150_000,
        200_000,
        300_000,
        400_000,
        600_000,
        800_000,
        1_000_000,
    ]

    save_callback = SaveOnStepsCallback(
        save_steps=save_steps,
        save_dir="checkpoints",
        verbose=1,
    )

    model = SAC(
        policy="MultiInputPolicy",
        env=env,
        verbose=1,
        tensorboard_log="tb_logs",
        device="cpu",
        train_freq=4,
        gradient_steps=1,
        learning_rate=3e-4,
        batch_size=256,
        gamma=0.98,
    )

    total_timesteps = 500_000
    model.learn(total_timesteps=total_timesteps, callback=save_callback)

    # Save final
    model.save("sac_fetch_reach_final")
    env.save("vecnormalize_final.pkl")

    env.close()


if __name__ == "__main__":
    main()
