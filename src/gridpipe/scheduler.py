"""Flow-matching sigma and timestep schedule for MOSS-Image."""

from __future__ import annotations

import torch


def grid(count: int, shift: float, total: int = 1000) -> torch.Tensor:
    """Build a flow-matching sigma grid."""
    lower = shift / (total + shift - 1)
    values = torch.linspace(1, lower, count)
    return shift * values / (1 + (shift - 1) * values)


def make_sigmas(
    num_inference_steps: int = 50,
    *,
    num_train_timesteps: int = 1000,
    shift: float = 5.0,
    training_shift: float = 1.0,
) -> torch.Tensor:
    """Map the training grid to inference sigmas and append zero."""
    sigmas = grid(num_inference_steps, shift, num_train_timesteps)
    training = grid(num_train_timesteps, training_shift, num_train_timesteps).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=num_train_timesteps - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where(
        (sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(),
        lower,
        upper,
    )
    sigmas = torch.unique_consecutive(training[nearest])
    # FlowMatchEulerDiscreteScheduler.set_timesteps appends the terminal sigma 0.
    return torch.cat((sigmas, torch.zeros(1, dtype=sigmas.dtype)))


def make_timesteps(
    num_inference_steps: int = 50, **kwargs
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return timesteps and sigmas for an inference schedule."""
    sigmas = make_sigmas(num_inference_steps, **kwargs)
    timesteps = sigmas[:-1] * 1000.0
    return timesteps, sigmas
