"""Search agent package.

Entry points used by the training harness:
  search_agent.generate    - multi-turn rollout function
  search_agent.reward_func - EM-based reward function
"""

from ._core import generate
from .reward import reward_func

__all__ = ["generate", "reward_func"]
