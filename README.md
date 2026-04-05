# REINFORCE for LunarLanderContinuous-v3

A complete implementation of **REINFORCE** (Williams, 1992) adapted for continuous action spaces using a squashed Gaussian policy with Jacobian correction. Applied to the LunarLanderContinuous-v3 environment with an optional learned baseline.

## Overview

This extends the classic REINFORCE algorithm to continuous control by replacing the discrete Categorical distribution with a Gaussian policy whose output is squashed through `tanh` to bound actions to (−1, 1). The key challenge is correctly accounting for the change of variables (Jacobian correction) when computing log probabilities.

| Component | Addresses | Implementation |
|---|---|---|
| **Squashed Gaussian** | Bounded continuous actions | `tanh(N(μ, σ))` with Jacobian correction |
| **Learned Baseline** | High variance of Monte Carlo returns | `Aₜ = Gₜ − V(sₜ)` |
| **σ Clamping** | Exploration collapse / explosion | `softplus + clamp(σ_min, σ_max)` |
| **Conservative Init** | Wild early actions | Orthogonal init with small gains |

## Project Structure

```
REINFORCE-LunarLander/
├── config.yaml          # All hyperparameters and settings
├── training_script.py   # Main training loop and entry point
├── pg_agent.py          # REINFORCE agent (continuous, optional baseline)
├── policy_network.py    # Gaussian policy: outputs μ and σ
├── value_network.py     # State-value baseline V(s)
├── episode_buffer.py    # On-policy episode trajectory storage
├── environment.py       # Gymnasium LunarLanderContinuous-v3 wrapper
├── utils.py             # Config loading, plotting, deployment
└── README.md
```

## How REINFORCE (Continuous) Works

### 1. Policy Network: Squashed Gaussian

The policy network (`policy_network.py`) outputs a Gaussian distribution over continuous actions:

- **Architecture**: `Input(8) → FC(128) → ReLU → FC(128) → ReLU → [μ_head, σ_head]`
- **Two output heads** from a shared torso:
  - **μ head**: `FC(128 → 2)` — mean action (orthogonal init, gain=0.01 for conservative start)
  - **σ head**: `FC(128 → 2)` — standard deviation, processed through:
    ```
    σ = clamp(softplus(σ_raw) + σ_eps, σ_min, σ_max)
    ```
    where `σ_eps=1e-5`, `σ_min=0.05`, `σ_max=5.0`

**σ head initialization**: weights=0, bias=0.5 → `softplus(0.5) ≈ 0.97` (starts with roughly unit exploration)

### 2. Action Sampling and Squashing

Actions are sampled and bounded in three steps (`pg_agent.py`):

1. **Sample unbounded**: `a_unbounded ~ N(μ, σ)` via reparameterized sampling (`rsample()`)
2. **Squash**: `a = tanh(a_unbounded)` → guarantees `a ∈ (−1, 1)`
3. **Jacobian correction**: adjusts log probability for the change of variables

The squashing ensures the action executed by the environment always matches the action the log probability was computed for — critical for correct policy gradients.

### 3. Jacobian Correction for tanh

When applying `tanh` to a Gaussian sample, the probability density changes. The correction:

```
log π(a|s) = log N(a_unbounded; μ, σ) − Σ_d log(1 − tanh²(a_unbounded_d))
```

- First term: standard Gaussian log probability
- Second term: log-determinant of the Jacobian of the tanh transformation
- `ε = 1e-6` added inside the log to prevent `log(0)` when `|tanh(x)| ≈ 1`
- Sum over action dimensions `d` for the joint log probability

### 4. Returns, Baseline, and Gradient Update

Identical algorithm to REINFORCE-CartPole, adapted for continuous actions:

- **Reward-to-go**: `Gₜ = rₜ + γ · Gₜ₊₁` (computed via reverse iteration)
- **Advantage**: `Aₜ = Gₜ − V(sₜ).detach()` when baseline enabled
- **Policy loss**: `L(θ) = −E[log π(aₜ|sₜ) · Aₜ]`
- **Value loss**: `L(w) = E[(Gₜ − V(sₜ))²]`

The value network uses a deeper architecture than CartPole: `Input(8) → FC(128) → ReLU → FC(128) → ReLU → FC(1)`, with conservative output init (gain=0.01).

### Key Formulas

```
Gaussian sample:        a_unbounded ~ N(μ(s), σ(s))
Squashed action:        aₜ = tanh(a_unbounded)
Jacobian correction:    log π(a|s) = log N(a_unbounded; μ, σ) − Σ_d log(1 − tanh²(a_unbounded_d))
Policy gradient:        ∇_θ J = E[log π(aₜ|sₜ) · Aₜ]
Reward-to-go:           Gₜ = rₜ + γ · Gₜ₊₁
Advantage (baseline):   Aₜ = Gₜ − V(sₜ)
Policy loss:            L(θ) = −mean(log π(aₜ|sₜ) · Aₜ)
Value loss:             L(w) = mean((Gₜ − V(sₜ))²)
σ processing:           σ = clamp(softplus(σ_raw) + σ_eps, σ_min, σ_max)
```

## Key Differences from CartPole (Discrete)

| Aspect | CartPole (Discrete) | LunarLander (Continuous) |
|---|---|---|
| **Action space** | 2 discrete actions | 2D continuous [−1, 1] |
| **Policy distribution** | Categorical(logits) | N(μ, σ) + tanh squashing |
| **Log probability** | `dist.log_prob(a)` | Gaussian log prob + Jacobian correction |
| **Policy network** | 1 hidden layer, single output | 2 hidden layers, dual heads (μ, σ) |
| **Value network** | 1 hidden layer | 2 hidden layers |
| **σ management** | N/A | softplus + ε floor + clamping |
| **Weight init** | Default PyTorch | Orthogonal (gain=√2 hidden, 0.01 μ head) |
| **Learning rate** | 0.001 | 0.0003 (3.3× smaller) |
| **Discount γ** | 0.99 | 0.995 (higher for longer episodes) |
| **Training episodes** | 3,000 | 6,000 |
| **Deployment** | Custom Matplotlib renderer | Gymnasium `render_mode="human"` |

## Requirements

- Python 3.10+
- PyTorch
- Gymnasium with Box2D support
- NumPy, PyYAML, Matplotlib

## Installation

```bash
pip install torch gymnasium[box2d] numpy pyyaml matplotlib
```

## Running

```bash
# Set mode in config.yaml, then:
python training_script.py
```

Execution modes (set `mode` in `config.yaml`):
- `"new"` — train from scratch
- `"resume"` — load checkpoint and continue training
- `"deploy"` — visualize trained agent

## Configuration

All hyperparameters are in `config.yaml`. Key settings:

- **Policy**: `lr_policy: 0.0003`, `hidden_size: 128`
- **Baseline**: `use_baseline: true`, `lr_value: 0.001`
- **Training**: `gamma: 0.995`, `grad_clip_norm: 1.0`
- **σ bounds**: `sigma_min: 0.05`, `sigma_max: 5.0`, `sigma_eps: 1e-5`
- **Numerical**: `eps: 1e-6` (Jacobian correction)
- **Schedule**: `num_episodes: 6000`, `target_reward: 200`

## References

- Williams, R. J. (1992). "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning." *Machine Learning*.
- Haarnoja, T., et al. (2018). "Soft Actor-Critic." *ICML*. (Popularized tanh squashing with Jacobian correction.)
