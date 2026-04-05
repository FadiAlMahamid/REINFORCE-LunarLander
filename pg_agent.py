import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal
from policy_network import PolicyNetwork
from value_network import ValueNetwork
from episode_buffer import EpisodeBuffer


# ===================================================================
# --- The REINFORCE Agent (Continuous Actions, with optional Baseline) ---
# ===================================================================
class ReinforceAgent:
    """
    REINFORCE agent for continuous action spaces (e.g., LunarLanderContinuous).

    Implements the classic Monte Carlo policy gradient algorithm adapted for
    continuous actions using a squashed Gaussian policy:

        1. The policy network outputs raw (unbounded) μ and σ.
        2. Sample action_unbounded ~ N(μ, σ), then squash: action = tanh(action_unbounded).
        3. Compute log π(a|s) with the Jacobian correction for the tanh transformation:
               log π(a|s) = log N(action_unbounded; μ, σ) − Σ log(1 − tanh²(action_unbounded))
        4. After a full episode, compute returns and update the policy.

    Squashing guarantees actions are strictly in (-1, 1), so the action executed
    by the environment always matches the action the log_prob was computed for.

    When use_baseline=False (vanilla REINFORCE), G₀ is used as the weight.
    When use_baseline=True, a learned V(s) is subtracted from Gₜ to reduce variance:
        Aₜ = Gₜ − V(sₜ)
        ∇J = E[log π(a|s) · Aₜ]
    """
    def __init__(self, state_size, action_size, lr_policy, lr_value, gamma,
                 device, use_baseline=True, hidden_size=128,
                 grad_clip_norm=1.0, eps=1e-6, sigma_eps=1e-5, sigma_min=0.001,
                 sigma_max=5.0):
        """
        Initializes the REINFORCE agent for continuous control.

        Args:
            state_size (int): Dimension of the observation space.
            action_size (int): Dimension of the continuous action space.
            lr_policy (float): Learning rate for the policy network.
            lr_value (float): Learning rate for the value network.
            gamma (float): Discount factor γ for future rewards.
            device (torch.device): Device to run computations on.
            use_baseline (bool): Whether to use a value network as baseline.
                                  False → vanilla REINFORCE with G₀.
                                  True  → REINFORCE with baseline using Gₜ.
            hidden_size (int): Hidden layer size for both networks.
            grad_clip_norm (float): Maximum gradient norm for clipping.
            eps (float): Small constant ε for numerical stability. Used in the Jacobian
                         correction (log(1 − tanh² + ε)) and advantage normalization
                         (std + ε) to prevent log(0) and division by zero.
            sigma_eps (float): Numerical stability floor added to softplus output (σ_ε).
            sigma_min (float): Lower clamp bound for the policy's σ output (σ_min).
            sigma_max (float): Upper clamp bound for the policy's σ output (σ_max).
        """
        self.gamma = gamma
        self.device = device
        self.use_baseline = use_baseline
        self.grad_clip_norm = grad_clip_norm
        self.eps = eps

        # --- Policy Network (Actor) ---
        # Outputs (μ, σ) for the squashed Gaussian policy.
        self.policy_net = PolicyNetwork(
            state_size, action_size, hidden_size,
            sigma_eps=sigma_eps, sigma_min=sigma_min, sigma_max=sigma_max
        ).to(device)
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr_policy)

        # --- Value Network (Baseline / Critic) ---
        if self.use_baseline:
            self.value_net = ValueNetwork(state_size, hidden_size).to(device)
            self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=lr_value)

        # --- On-Policy Episode Buffer ---
        self.buffer = EpisodeBuffer()

    def choose_action(self, state, deterministic=False):
        """
        Samples a continuous action from the squashed Gaussian policy.

        The network outputs raw (unbounded) μ and σ. An action is sampled
        from N(μ, σ) and squashed through tanh to bound it to (-1, 1).
        The log probability includes the Jacobian correction for the tanh transformation:

            log π(a|s) = log N(action_unbounded; μ, σ) − Σ log(1 − tanh²(action_unbounded))

        Args:
            state (np.ndarray): The current observation vector.
            deterministic (bool): If True, return the mean action (no sampling).

        Returns:
            tuple: (action_np, log_prob)
                - action_np (np.ndarray): The action vector, shape (action_size,).
                - log_prob (torch.Tensor): Scalar log probability. None when deterministic.
        """
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

        if deterministic:
            # Deployment: use the mean action, squashed to [-1, 1] via tanh.
            # No exploration noise — we take the mode of the policy.
            with torch.no_grad():
                mu, _ = self.policy_net(state_t)
                action = torch.tanh(mu)
                return action.cpu().numpy()[0], None

        # The policy network outputs raw (unbounded) μ and σ.
        # We construct the Gaussian distribution π(a|s) = N(μ(s), σ(s)).
        mu, sigma = self.policy_net(state_t)
        dist = Normal(mu, sigma)

        # Reparameterized sampling: action_unbounded = μ + σ · ε
        # This keeps gradients flowing through the sampling step.
        action_unbounded = dist.rsample()  # (1, action_size)

        # Apply tanh to strictly bound the action to (-1, 1).
        # This guarantees the action sent to the environment matches the action
        # the log_prob is computed for — no silent clipping mismatch.
        action = torch.tanh(action_unbounded)

        # Compute log π(aₜ|sₜ) with the Jacobian correction for the tanh transformation.
        # Since action = tanh(action_unbounded), a change-of-variables correction is needed:
        #   log π(a|s) = log N(action_unbounded; μ, σ) − Σ log(1 − tanh²(action_unbounded))
        # We sum over action dimensions to get the joint log prob of the full action vector.
        log_prob = dist.log_prob(action_unbounded)                      # log N(u; μ, σ)
        log_prob = log_prob - torch.log(1 - action.pow(2) + self.eps)   # − log(1 − tanh²(u) + ε)
        log_prob = log_prob.sum(dim=1)                                  # Σᵢ log πᵢ → joint log prob

        action_np = action.detach().cpu().numpy()[0]
        return action_np, log_prob.squeeze(0)

    def store_step(self, state, log_prob, reward):
        """
        Stores one time step's data in the episode buffer.

        Args:
            state (np.ndarray): The observation at this time step.
            log_prob (torch.Tensor): log π(aₜ | sₜ) with gradient attached.
            reward (float): The immediate reward from the environment.
        """
        # We only store state, log_prob, and reward — not action or next_state.
        # REINFORCE computes the policy gradient from log π(aₜ|sₜ) and returns,
        # so the raw action value is not needed after log_prob is computed.
        # next_state is not needed either since REINFORCE uses full Monte Carlo returns,
        # not bootstrapped TD estimates that require V(sₜ₊₁).
        self.buffer.store(state, log_prob, reward)

    def compute_G0(self, rewards):
        """
        Computes the total discounted return G₀ for the full episode.

        G₀ = r₀ + γ · r₁ + γ² · r₂ + ...

        This is the original vanilla REINFORCE formulation (Williams, 1992).
        The same scalar G₀ is used as the weight for every timestep's
        gradient update, since the full episode return is the only signal.

        Args:
            rewards (list): List of immediate rewards [r₀, r₁, ..., r_T].

        Returns:
            np.ndarray: Array of length T+1 with G₀ repeated at every step.
        """
        G_0 = 0.0
        for i, r in enumerate(rewards):
            G_0 += (self.gamma ** i) * r  # G₀ += γⁱ · rᵢ
        return np.full(len(rewards), G_0, dtype=np.float32)

    def compute_Gt(self, rewards):
        """
        Computes per-step discounted returns (reward-to-go) for each timestep.

        Gₜ = rₜ + γ · rₜ₊₁ + γ² · rₜ₊₂ + ...

        Each Gₜ only includes rewards from time t onward, which reduces
        variance compared to G₀ while remaining an unbiased estimator.

        Args:
            rewards (list): List of immediate rewards [r₀, r₁, ..., r_T].

        Returns:
            np.ndarray: Array of discounted returns [G₀, G₁, ..., G_T].
        """
        G_t_list = []
        G_t = 0.0
        for r in reversed(rewards):
            G_t = r + self.gamma * G_t  # Gₜ = rₜ + γ · Gₜ₊₁
            G_t_list.append(G_t)
        G_t_list.reverse()
        return np.array(G_t_list, dtype=np.float32)

    def learn(self):
        """
        Performs the REINFORCE update after a complete episode.

        Steps:
            1. Compute returns: G₀ (vanilla REINFORCE) or Gₜ (with baseline).
            2. (If baseline) Compute advantages: Aₜ = Gₜ − V(sₜ).
            3. Normalize advantages (not part of algorithm — stabilizes training).
            4. Update policy: L = −E[log π · Aₜ].
            5. (If baseline) Update value network: minimize MSE(V(s), Gₜ).
            6. Clear the episode buffer.

        Returns:
            float: The policy loss value for this episode.
        """
        states, log_probs, rewards = self.buffer.get_data()

        if len(rewards) == 0:
            return 0.0

        # --- 1. Compute Discounted Returns ---
        # Vanilla REINFORCE uses G₀ (full episode return, same for all steps).
        # REINFORCE with baseline uses Gₜ (reward-to-go, lower variance).
        if self.use_baseline:
            G_t = torch.tensor(self.compute_Gt(rewards), dtype=torch.float32).to(self.device)
        else:
            G_0 = torch.tensor(self.compute_G0(rewards), dtype=torch.float32).to(self.device)

        log_probs_t = torch.stack(log_probs).to(self.device)

        # --- 2. Compute advantages ---
        if self.use_baseline:
            states_t = torch.tensor(np.stack(states), dtype=torch.float32).to(self.device)
            V_t = self.value_net(states_t).squeeze(-1)
            A_t = G_t - V_t.detach()  # Aₜ = Gₜ − V(sₜ)
        else:
            A_t = G_0

        # --- 3. Normalize Advantages ---
        # Note: this is NOT part of the original REINFORCE algorithm.
        # It scales Aₜ to zero mean and unit variance, which stabilizes training
        # and helps the agent converge faster by keeping gradient magnitudes consistent.
        if A_t.std() > 0:
            A_t = (A_t - A_t.mean()) / (A_t.std() + self.eps)  # Aₜ ← (Aₜ − μ) / (σ + ε)

        # --- 4. Update Policy ---
        # Policy loss: maximize E[log π(aₜ|sₜ) · Aₜ] by minimizing its negative.
        # Aₜ scales each log probability — actions with high advantage are reinforced,
        # actions with low or negative advantage are suppressed.
        #   L(θ) = −E[log π(aₜ|sₜ) · Aₜ]
        policy_loss = -(log_probs_t * A_t).mean()  # L(θ) = −E[log π(aₜ|sₜ) · Aₜ]

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        # Clip gradients to prevent exploding updates from large log-prob gradients
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.grad_clip_norm)
        self.policy_optimizer.step()

        # --- 5. Update Value Network ---
        if self.use_baseline:
            # Value loss: minimize MSE between predicted V(sₜ) and actual returns Gₜ.
            # L(w) = E[(Gₜ − V(sₜ))²]
            value_loss = F.mse_loss(V_t, G_t)  # L(w) = E[(Gₜ − V(sₜ))²]
            self.value_optimizer.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.grad_clip_norm)
            self.value_optimizer.step()

        # --- 6. Clear buffer (on-policy requirement) ---
        self.buffer.clear()

        return policy_loss.item()

    def save_model(self, filepath):
        """
        Saves a training checkpoint to file.

        Stores both networks (when baseline is used) so training can
        be resumed with the exact same state.
        """
        checkpoint = {
            'policy_network': self.policy_net.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
        }
        if self.use_baseline:
            checkpoint['value_network'] = self.value_net.state_dict()
            checkpoint['value_optimizer'] = self.value_optimizer.state_dict()

        torch.save(checkpoint, filepath)

    def load_model(self, filepath, for_training=True):
        """
        Loads a training checkpoint from file.

        Args:
            filepath (str): Path to the saved checkpoint file.
            for_training (bool): If True, sets networks to train mode (for resume).
                                 If False, sets networks to eval mode (for deploy).
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        self.policy_net.load_state_dict(checkpoint['policy_network'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])

        if self.use_baseline and 'value_network' in checkpoint:
            self.value_net.load_state_dict(checkpoint['value_network'])
            self.value_optimizer.load_state_dict(checkpoint['value_optimizer'])

        if for_training:
            self.policy_net.train()
            if self.use_baseline:
                self.value_net.train()
        else:
            self.policy_net.eval()
            if self.use_baseline:
                self.value_net.eval()
