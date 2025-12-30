"""
Trading strategies for Polymarket.

Usage:
    from strategies import create_strategy, AVAILABLE_STRATEGIES

    strategy = create_strategy("mean_revert")
    action = strategy.act(state)
"""
import platform
import sys

from .base import Strategy, MarketState, Action
from .random_strat import RandomStrategy
from .mean_revert import MeanRevertStrategy
from .momentum import MomentumStrategy
from .fade_spike import FadeSpikeStrategy
from .gating import GatingStrategy

# Auto-detect backend: MLX on Apple Silicon, PyTorch on everything else
_RL_BACKEND = None


def _detect_rl_backend():
    """Detect best available RL backend for current platform."""
    global _RL_BACKEND
    if _RL_BACKEND is not None:
        return _RL_BACKEND

    # Check if we're on Apple Silicon macOS
    is_macos = sys.platform == "darwin"
    is_arm = platform.machine() == "arm64"

    if is_macos and is_arm:
        try:
            import mlx.core  # noqa: F401
            _RL_BACKEND = "mlx"
            return _RL_BACKEND
        except ImportError:
            pass

    # Fall back to PyTorch (works on x86 Linux, Windows, Intel Mac)
    try:
        import torch  # noqa: F401
        _RL_BACKEND = "torch"
        return _RL_BACKEND
    except ImportError:
        pass

    # No backend available
    _RL_BACKEND = None
    return _RL_BACKEND


def _get_rl_strategy_class():
    """Get the appropriate RLStrategy class for current platform."""
    backend = _detect_rl_backend()

    if backend == "mlx":
        from .rl_mlx import RLStrategy
        return RLStrategy
    elif backend == "torch":
        from .rl_torch import RLStrategy
        return RLStrategy
    else:
        raise ImportError(
            "No RL backend available. Install either:\n"
            "  - mlx (Apple Silicon): pip install mlx\n"
            "  - torch (x86/GPU): pip install torch"
        )


# Lazy import RLStrategy to allow graceful degradation
class _RLStrategyProxy:
    """Proxy class that lazily loads the appropriate RLStrategy."""

    def __new__(cls, *args, **kwargs):
        RLStrategyClass = _get_rl_strategy_class()
        return RLStrategyClass(*args, **kwargs)


RLStrategy = _RLStrategyProxy


AVAILABLE_STRATEGIES = [
    "random",
    "mean_revert",
    "momentum",
    "fade_spike",
    "rl",
    "gating",
]


def create_strategy(name: str, **kwargs) -> Strategy:
    """Factory function to create strategies."""
    strategies = {
        "random": RandomStrategy,
        "mean_revert": MeanRevertStrategy,
        "momentum": MomentumStrategy,
        "fade_spike": FadeSpikeStrategy,
        "rl": _get_rl_strategy_class(),
    }

    if name == "gating":
        # Create gating with default experts
        experts = [
            MeanRevertStrategy(),
            MomentumStrategy(),
            FadeSpikeStrategy(),
        ]
        return GatingStrategy(experts, **kwargs)

    if name not in strategies:
        raise ValueError(f"Unknown strategy: {name}")

    return strategies[name](**kwargs)


__all__ = [
    # Base
    "Strategy",
    "MarketState",
    "Action",
    # Strategies
    "RandomStrategy",
    "MeanRevertStrategy",
    "MomentumStrategy",
    "FadeSpikeStrategy",
    "RLStrategy",
    "GatingStrategy",
    # Factory
    "create_strategy",
    "AVAILABLE_STRATEGIES",
]
