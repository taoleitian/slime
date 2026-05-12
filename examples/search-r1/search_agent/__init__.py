"""Search agent package.

Entry points used by the training harness:
  search_agent.generate                          - multi-turn rollout function
  search_agent.reward_func                       - EM-based reward function
  search_agent.post_process.post_process_rewards - GRPO normalization + turn advantages
"""

from ._core import generate
from .reward import reward_func
from .post_process import post_process_rewards

__all__ = ["generate", "reward_func", "post_process_rewards"]
