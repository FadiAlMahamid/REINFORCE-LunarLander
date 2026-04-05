import torch
import numpy as np
import os

from pg_agent import ReinforceAgent
from environment import create_env
from utils import load_config, plot_results, deploy, log_progress, save_checkpoint


# ===================================================================
# --- The Training Function ---
# ===================================================================
def train(env, agent, num_episodes, start_episode, all_rewards, all_losses,
          print_every, moving_avg_window, target_reward,
          checkpoint_every, model_filepath, history_filepath, plot_filepath):
    """
    Executes the main episode-based training loop for REINFORCE.

    REINFORCE is a Monte Carlo method: the agent collects a full episode
    trajectory, computes discounted returns, then performs a single policy
    update.

    Args:
        env (gym.Env): The training environment.
        agent (ReinforceAgent): The REINFORCE agent.
        num_episodes (int): Total number of episodes to train for.
        start_episode (int): Episode to start from (for resuming).
        all_rewards (list): List to accumulate reward history.
        all_losses (list): List to accumulate loss history.
        print_every (int): Frequency (in episodes) to log progress.
        moving_avg_window (int): Window size for reward averaging.
        target_reward (float): Average reward threshold for early stopping.
        checkpoint_every (int): Frequency (in episodes) to save a checkpoint. 0 to disable.
        model_filepath (str): Path to save model weights.
        history_filepath (str): Path to save training history.
        plot_filepath (str): Path to save the training plot.

    Returns:
        tuple: (all_rewards, all_losses)
    """
    print(f"Starting training from episode {start_episode}...")

    last_print_episode = start_episode
    last_checkpoint_episode = start_episode

    # Each episode is one complete trajectory τ = (s₀, a₀, r₀, ..., s_T).
    for episode in range(start_episode, num_episodes):
        state, _ = env.reset()
        episode_reward = 0.0
        done = False

        # --- Collection Phase ---
        # Step through the environment until the episode ends,
        # storing (sₜ, log π(aₜ|sₜ), rₜ) at each step.
        while not done:
            # Sample action from π_θ(a|s)  →  aₜ ~ π_θ(·|sₜ)
            action, log_prob = agent.choose_action(state)
            # Execute action and observe next state and reward
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            # Store (sₜ, log π(aₜ|sₜ), rₜ) in the episode buffer
            agent.store_step(state, log_prob, reward)
            state = next_state
            episode_reward += reward

        all_rewards.append(episode_reward)

        # --- Learning Phase ---
        # Compute returns and update the policy. Buffer is cleared after.
        loss = agent.learn()
        all_losses.append(loss)

        # --- Periodic Logging ---
        if episode + 1 - last_print_episode >= print_every:
            last_print_episode = episode + 1
            should_stop = log_progress(episode, num_episodes, all_rewards,
                                       moving_avg_window, target_reward, agent)
            if should_stop:
                break

        # --- Periodic Checkpoint ---
        if checkpoint_every > 0 and episode + 1 - last_checkpoint_episode >= checkpoint_every:
            last_checkpoint_episode = episode + 1
            save_checkpoint(episode, agent, all_rewards, all_losses,
                            model_filepath, history_filepath, plot_filepath,
                            moving_avg_window, target_reward)

    print("Training finished.")
    return all_rewards, all_losses


# ===================================================================
# --- Main Execution ---
# ===================================================================
def main():
    """
    Entry point for the REINFORCE LunarLanderContinuous-v3 training script.

    Supports three execution modes (set in config.yaml):
        - "new":    Train from scratch.
        - "resume": Load a checkpoint and continue training.
        - "deploy": Load a trained model and visualize the agent.
    """
    print("--- Starting REINFORCE on LunarLanderContinuous-v3 ---")

    # --- 1. Load Configuration ---
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(os.path.join(SCRIPT_DIR, "config.yaml"))

    # Environment
    env_name = cfg["environment"]["name"]
    seed = cfg["seed"]

    # Training
    train_cfg = cfg["training"]
    mode = train_cfg["mode"]
    num_episodes = train_cfg["num_episodes"]
    target_reward = train_cfg["target_reward"]
    print_every = train_cfg["print_every"]
    checkpoint_every = train_cfg.get("checkpoint_every", 0)
    moving_avg_window = train_cfg["plot_window"]
    deploy_trials = train_cfg.get("deploy_trials", 5)

    # Agent
    agent_cfg = cfg["agent"]
    use_baseline = agent_cfg["use_baseline"]
    lr_policy = agent_cfg["lr_policy"]
    lr_value = agent_cfg["lr_value"]
    gamma = agent_cfg["gamma"]
    hidden_size = agent_cfg["hidden_size"]
    grad_clip_norm = agent_cfg["grad_clip_norm"]
    eps = agent_cfg["eps"]
    sigma_eps = agent_cfg["sigma_eps"]
    sigma_min = agent_cfg["sigma_min"]
    sigma_max = agent_cfg["sigma_max"]

    # Paths
    paths_cfg = cfg["paths"]
    algorithm = paths_cfg["folder_baseline"] if use_baseline else paths_cfg["folder_vanilla"]
    results_dir = os.path.join(SCRIPT_DIR, paths_cfg["results_dir"], algorithm)
    model_filepath = os.path.join(results_dir, paths_cfg["model_filename"])
    history_filepath = os.path.join(results_dir, paths_cfg["history_filename"])
    plot_filepath = os.path.join(results_dir, paths_cfg["plot_filename"])

    # --- 2. Set Seed for Reproducibility ---
    np.random.seed(seed)
    torch.manual_seed(seed)

    # --- 3. Set Device ---
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # --- 4. Save Location Setup ---
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    # --- 5. Initialization ---
    env, state_size, action_size = create_env(env_name)

    agent = ReinforceAgent(
        state_size=state_size,
        action_size=action_size,
        lr_policy=lr_policy,
        lr_value=lr_value,
        gamma=gamma,
        device=device,
        use_baseline=use_baseline,
        hidden_size=hidden_size,
        grad_clip_norm=grad_clip_norm,
        eps=eps,
        sigma_eps=sigma_eps,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
    )

    # --- 6. Run ---
    episode_rewards = []
    episode_losses = []

    if mode == 'new':
        try:
            episode_rewards, episode_losses = train(
                env=env,
                agent=agent,
                num_episodes=num_episodes,
                start_episode=0,
                all_rewards=episode_rewards,
                all_losses=episode_losses,
                print_every=print_every,
                moving_avg_window=moving_avg_window,
                target_reward=target_reward,
                checkpoint_every=checkpoint_every,
                model_filepath=model_filepath,
                history_filepath=history_filepath,
                plot_filepath=plot_filepath,
            )
        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            print(f"Saving model and history to {results_dir}...")
            agent.save_model(model_filepath)
            np.savez(
                history_filepath,
                rewards=np.array(episode_rewards, dtype=np.float32),
                losses=np.array(episode_losses, dtype=np.float32),
            )
            plot_results(episode_rewards, episode_losses, save_path=plot_filepath,
                         moving_avg_window=moving_avg_window, target_reward=target_reward)

    elif mode == 'resume':
        start_episode = 0
        if os.path.exists(model_filepath):
            print(f"Loading model from {model_filepath}...")
            agent.load_model(model_filepath)
            if os.path.exists(history_filepath):
                print(f"Loading history from {history_filepath}...")
                with np.load(history_filepath) as data:
                    episode_rewards = data['rewards'].tolist()
                    episode_losses = data['losses'].tolist()
                start_episode = len(episode_rewards)
                print(f"Resuming from Episode {start_episode}")
            else:
                print("Warning: Model found but no history file.")
        else:
            print(f"No model found at {model_filepath}. Starting from scratch.")

        try:
            episode_rewards, episode_losses = train(
                env=env,
                agent=agent,
                num_episodes=num_episodes,
                start_episode=start_episode,
                all_rewards=episode_rewards,
                all_losses=episode_losses,
                print_every=print_every,
                moving_avg_window=moving_avg_window,
                target_reward=target_reward,
                checkpoint_every=checkpoint_every,
                model_filepath=model_filepath,
                history_filepath=history_filepath,
                plot_filepath=plot_filepath,
            )
        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            print(f"Saving model and history to {results_dir}...")
            agent.save_model(model_filepath)
            np.savez(
                history_filepath,
                rewards=np.array(episode_rewards, dtype=np.float32),
                losses=np.array(episode_losses, dtype=np.float32),
            )
            plot_results(episode_rewards, episode_losses, save_path=plot_filepath,
                         moving_avg_window=moving_avg_window, target_reward=target_reward)

    else:  # deploy
        if os.path.exists(model_filepath):
            print(f"Loading model from {model_filepath}...")
            agent.load_model(model_filepath, for_training=False)
            deploy(env_name, agent, num_trials=deploy_trials)
        else:
            print(f"No model found at {model_filepath}. Cannot deploy.")

    env.close()
    print("\n--- Program Finished ---")

if __name__ == "__main__":
    main()