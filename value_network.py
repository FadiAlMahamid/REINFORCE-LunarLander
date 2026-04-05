import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ===================================================================
# --- The Value Network (Baseline / Critic) ---
# ===================================================================
class ValueNetwork(nn.Module):
    """
    State-value network used as a baseline in REINFORCE with Baseline.

    Approximates V(s) — the expected future return from a given state.
    Subtracting this baseline from the Monte Carlo return reduces variance
    in the policy gradient without introducing bias:

        Aₜ = Gₜ − V(sₜ)

    Uses conservative initialization so early value estimates are near zero,
    which prevents large initial advantages from destabilizing training.

    Architecture:
        Input (state_size) → FC (hidden_size) → ReLU → FC (hidden_size) → ReLU → FC (1)
    """
    def __init__(self, state_size, hidden_size=128):
        """
        Initializes the value network.

        Args:
            state_size (int): Dimension of the input state vector.
            hidden_size (int): Number of neurons in the hidden layers.
        """
        super(ValueNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)

        # Conservative initialization: start with near-zero value predictions.
        # This prevents large initial advantages which could cause the policy
        # to make huge updates before the value estimate has stabilized.
        nn.init.orthogonal_(self.fc1.weight, gain=1.0)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.orthogonal_(self.fc2.weight, gain=1.0)
        nn.init.constant_(self.fc2.bias, 0.0)
        nn.init.orthogonal_(self.fc3.weight, gain=0.01)
        nn.init.constant_(self.fc3.bias, 0.0)

    def forward(self, x):
        """
        Forward pass: state -> scalar value estimate.

        Args:
            x (torch.Tensor): Batch of state vectors, shape (batch, state_size).

        Returns:
            torch.Tensor: Value estimates, shape (batch, 1).
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
