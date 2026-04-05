import numpy as np


# ===================================================================
# --- The Episode Buffer (On-Policy Trajectory Storage) ---
# ===================================================================
class EpisodeBuffer:
    """
    Temporary storage for a single episode's trajectory data.

    Unlike off-policy methods (e.g., DQN) that use a large Replay Buffer
    to store and reuse past experiences, REINFORCE is on-policy: it can
    only learn from data collected under the *current* policy. Once the
    policy is updated, all previous data becomes stale and must be discarded.

    This buffer stores one episode at a time:
        - states:    observation vectors sₜ
        - log_probs: log π(aₜ | sₜ), needed for the policy gradient
        - rewards:   immediate rewards rₜ

    The buffer is cleared after every learning update (end of each episode).
    """
    def __init__(self):
        """Initializes empty trajectory storage."""
        self.states = []
        self.log_probs = []
        self.rewards = []

    def store(self, state, log_prob, reward):
        """
        Stores data from a single time step.

        Args:
            state (np.ndarray): The observation vector at time t.
            log_prob (torch.Tensor): log π(aₜ | sₜ), with gradient attached.
            reward (float): The immediate reward received after taking action aₜ.
        """
        self.states.append(np.asarray(state, dtype=np.float32))
        self.log_probs.append(log_prob)
        self.rewards.append(float(reward))

    def get_data(self):
        """
        Returns the stored trajectory as three parallel sequences.

        Returns:
            tuple: (states, log_probs, rewards) — lists of equal length T,
                   where T is the number of steps in the episode.
        """
        return self.states, self.log_probs, self.rewards

    def clear(self):
        """
        Discards all stored data. Must be called after each learning update
        to satisfy the on-policy requirement: stale data cannot be reused.
        """
        self.states.clear()
        self.log_probs.clear()
        self.rewards.clear()

    def __len__(self):
        """Returns the number of transitions stored in the current episode."""
        return len(self.rewards)
