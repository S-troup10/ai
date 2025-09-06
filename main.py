import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize, VecTransposeImage
from gymnasium.wrappers import RescaleObservation


def make_env(rank, render_mode=None):
    """ Utility function for SubprocVecEnv. """
    def _init():
        env = gym.make("CarRacing-v3", render_mode=render_mode, continuous=True)
        env = Monitor(env)
        # Rescale observation from [-10,10] → [0,255] for CNN
        env = RescaleObservation(env, 0, 255)
        return env
    return _init


if __name__ == "__main__":
    # ===============================
    # Parallel Environments
    # ===============================
    num_envs = 16  # Increase for faster training (depending on CPU cores)
    train_env = SubprocVecEnv([make_env(i) for i in range(num_envs)])
    train_env = VecMonitor(train_env)
    train_env = VecNormalize(train_env, norm_obs=False, norm_reward=True, clip_obs=10.)
    train_env = VecTransposeImage(train_env)  # (H,W,C) → (C,H,W) for PyTorch

    # ===============================
    # Paths
    # ===============================
    log_dir = "./logs/"
    model_dir = "./models/ppo_carracing/"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    final_model_path = os.path.join(model_dir, "ppo_carracing_final.zip")

    # ===============================
    # Load or Create PPO Model
    # ===============================
    if os.path.exists(final_model_path):
        print("✅ Loading existing model...")
        model = PPO.load(final_model_path, env=train_env, device="cuda")
    else:
        print("🚀 No model found, creating new PPO model...")
        model = PPO(
            "CnnPolicy",
            train_env,
            verbose=1,
            tensorboard_log=log_dir,
            n_steps=4096,       # more steps per update = faster
            batch_size=1024,    # larger batch for GPU
            learning_rate=3e-4,
            n_epochs=5,         # fewer epochs per update
            device="cuda",
        )

    # ===============================
    # Checkpoint Callback
    # ===============================
    checkpoint_callback = CheckpointCallback(
        save_freq=500_000 // num_envs,  # save less frequently
        save_path=model_dir,
        name_prefix="ppo_carracing"
    )

    # ===============================
    # Train
    # ===============================
    #model.learn(total_timesteps=1000000, callback=checkpoint_callback, progress_bar=True)

    # Save final model
    model.save(final_model_path)
    # Save VecNormalize stats
    train_env.save(os.path.join(model_dir, "vecnormalize.pkl"))

    # ===============================
    # Test one episode
    # ===============================
    iterations = 10
    for i in range(iterations):
        test_env = gym.make("CarRacing-v3", render_mode="human", continuous=True)
        obs, _ = test_env.reset()
        done, truncated = False, False
        total_reward = 0

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = test_env.step(action)
            total_reward += reward

        print("Test episode reward:", total_reward)
    test_env.close()

    # ===============================
    # Evaluation (5 episodes)

