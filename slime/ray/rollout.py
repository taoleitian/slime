import itertools
import logging
import multiprocessing
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import ray
import torch
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

from slime.backends.sglang_utils.sglang_engine import SGLangEngine
from slime.rollout.base_types import call_rollout_fn
from slime.utils import logging_utils
from slime.utils.health_monitor import RolloutHealthMonitor
from slime.utils.http_utils import _wrap_ipv6, find_available_port, get_host_info, init_http_client
from slime.utils.logging_utils import configure_logger, init_tracking
from slime.utils.metric_utils import (
    MetricChecker,
    compute_pass_rate,
    compute_rollout_step,
    compute_statistics,
    dict_add_prefix,
)
from slime.utils.misc import Box, group_by, load_function
from slime.utils.seqlen_balancing import get_seqlen_balanced_partitions
from slime.utils.types import Sample

from ..utils.metric_utils import has_repetition
from .utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, Lock

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


@ray.remote
class RolloutManager:
    """The class to run rollout and convert rollout data to training data."""

    def __init__(self, args, pg):
        configure_logger()

        self.args = args
        self.pg = pg
        _start_router(args)
        # TODO make args immutable
        init_tracking(args, primary=False, router_addr=f"http://{args.sglang_router_ip}:{args.sglang_router_port}")
        init_http_client(args)

        data_source_cls = load_function(self.args.data_source_path)
        self.data_source = data_source_cls(args)

        self.generate_rollout = load_function(self.args.rollout_function_path)
        self.eval_generate_rollout = load_function(self.args.eval_function_path)
        self.custom_reward_post_process_func = None
        if self.args.custom_reward_post_process_path is not None:
            self.custom_reward_post_process_func = load_function(self.args.custom_reward_post_process_path)
        self.custom_convert_samples_to_train_data_func = None
        if self.args.custom_convert_samples_to_train_data_path is not None:
            self.custom_convert_samples_to_train_data_func = load_function(
                self.args.custom_convert_samples_to_train_data_path
            )
        logger.info(f"import {self.args.rollout_function_path} as generate_rollout function.")
        logger.info(f"import {self.args.eval_function_path} as eval_generate_rollout function.")

        if self.args.debug_train_only:
            self.all_rollout_engines = []
        else:
            num_gpu_per_engine = min(args.rollout_num_gpus_per_engine, args.num_gpus_per_node)
            num_engines = args.rollout_num_gpus // num_gpu_per_engine
            self.all_rollout_engines = [None] * num_engines
        self.num_new_engines = init_rollout_engines(args, pg, self.all_rollout_engines)
        self.nodes_per_engine = max(1, args.rollout_num_gpus_per_engine // args.num_gpus_per_node)
        self.rollout_engine_lock = Lock.options(num_cpus=1, num_gpus=0).remote()
        self.rollout_id = -1

        self._metric_checker = MetricChecker.maybe_create(args)
        self._health_monitor = None
        if self.args.use_fault_tolerance:
            self._health_monitor = RolloutHealthMonitor(self, args)
            self._health_monitor.start()  # Start the monitor thread (in paused state)
            self._ci_fault_injection_pending = self.args.ci_test  # Flag for CI fault injection

    def _try_ci_fault_injection(self):
        """Try to inject fault during generate (when health monitor is running)."""
        if not self._ci_fault_injection_pending:
            return

        # Only inject fault once
        self._ci_fault_injection_pending = False

        if self.all_rollout_engines and self.all_rollout_engines[0]:
            logger.info("CI Fault Injection: Simulating crash on engine 0 during generate")
            try:
                # This will cause the ray actor to exit
                self.all_rollout_engines[0].simulate_crash.remote()
                # Wait for health monitor to detect the crash and mark engine as None
                # health_check_interval + health_check_timeout + buffer
                wait_time = self.args.rollout_health_check_interval + self.args.rollout_health_check_timeout + 5
                logger.info(f"CI Fault Injection: Waiting {wait_time}s for health monitor to detect crash")
                time.sleep(wait_time)
            except Exception as e:
                logger.warning(f"CI Fault Injection failed: {e}")

    def dispose(self):
        if self._metric_checker is not None:
            self._metric_checker.dispose()
        if self._health_monitor is not None:
            self._health_monitor.stop()

    # TODO maybe rename "rollout_engines" and "all_rollout_engines" later
    @property
    def rollout_engines(self):
        # when doing multi-node serving, we will only send request to node-0 for each engine.
        return self.all_rollout_engines[:: self.nodes_per_engine]

    def get_rollout_engines_and_lock(self):
        return self.rollout_engines, self.rollout_engine_lock, self.num_new_engines

    def get_num_rollout_per_epoch(self):
        assert self.args.rollout_global_dataset
        return len(self.data_source) // self.args.rollout_batch_size

    def generate(self, rollout_id):
        start_time = time.time()
        self.rollout_id = rollout_id
        self.health_monitoring_resume()
        if self.args.ci_test and self.args.use_fault_tolerance and rollout_id >= 2:
            self._try_ci_fault_injection()
        data, metrics = self._get_rollout_data(rollout_id=rollout_id)
        self._save_debug_rollout_data(data, rollout_id=rollout_id, evaluation=False)
        rollout_time = time.time() - start_time
        samples = data
        data = self._convert_samples_to_train_data(samples)
        _log_rollout_data(rollout_id, self.args, samples, metrics, rollout_time)
        return self._split_train_data_by_dp(data, self.train_parallel_config["dp_size"])

    def eval(self, rollout_id):
        if self.args.debug_train_only:
            # if debug train only, we don't generate evaluation data
            return
        self.health_monitoring_resume()

        result = call_rollout_fn(self.eval_generate_rollout, self.args, rollout_id, self.data_source, evaluation=True)
        data = result.data
        self._save_debug_rollout_data(data, rollout_id=rollout_id, evaluation=True)
        metrics = _log_eval_rollout_data(rollout_id, self.args, data, result.metrics)
        if self._metric_checker is not None:
            self._metric_checker.on_eval(metrics)

    def save(self, rollout_id):
        self.data_source.save(rollout_id)

    def load(self, rollout_id=None):
        self.data_source.load(rollout_id)

    def offload(self):
        self.health_monitoring_pause()
        return ray.get(
            [engine.release_memory_occupation.remote() for engine in self.rollout_engines if engine is not None]
        )

    def onload(self, tags: list[str] | None = None):
        return ray.get(
            [
                engine.resume_memory_occupation.remote(tags=tags)
                for engine in self.rollout_engines
                if engine is not None
            ]
        )

    def onload_weights(self):
        self.onload(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    def onload_kv(self):
        self.onload(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])

    def recover_rollout_engines(self):
        """Restart any dead rollout engines and update num_new_engines for update_weights detection."""
        self.health_monitoring_pause()
        if self.rollout_id == -1:
            return self.rollout_engines, self.rollout_engine_lock, self.num_new_engines

        dead_indices = [i for i, engine in enumerate(self.all_rollout_engines) if engine is None]
        self.num_new_engines = init_rollout_engines(self.args, self.pg, self.all_rollout_engines)
        logger.info(f"Recovered {self.num_new_engines} dead rollout engines")
        assert self.num_new_engines == len(dead_indices), "num_new_engines does not match dead_indices length"
        if self.args.offload_rollout and dead_indices:
            new_engines = [self.all_rollout_engines[i] for i in dead_indices]
            ray.get([engine.release_memory_occupation.remote() for engine in new_engines])
            ray.get([engine.resume_memory_occupation.remote(tags=[GPU_MEMORY_TYPE_WEIGHTS]) for engine in new_engines])

        return self.rollout_engines, self.rollout_engine_lock, self.num_new_engines

    def clear_num_new_engines(self):
        # when fault tolerance is not enabled, we need to manually clear num_new_engines after update_weights
        self.num_new_engines = 0

    def health_monitoring_pause(self) -> None:
        if self._health_monitor is not None:
            self._health_monitor.pause()

    def health_monitoring_resume(self) -> None:
        if self._health_monitor is not None:
            self._health_monitor.resume()

    def check_weights(self, action: str):
        return ray.get([engine.check_weights.remote(action=action) for engine in self.rollout_engines])

    def _get_rollout_data(self, rollout_id):
        if self.args.load_debug_rollout_data:
            data = torch.load(
                self.args.load_debug_rollout_data.format(rollout_id=rollout_id),
                weights_only=False,
            )["samples"]
            data = [Sample.from_dict(sample) for sample in data]
            if (ratio := self.args.load_debug_rollout_data_subsample) is not None:
                original_num_rows = len(data)
                rough_subsample_num_rows = int(original_num_rows * ratio)
                data = data[: rough_subsample_num_rows // 2] + data[-rough_subsample_num_rows // 2 :]
                logger.info(
                    f"Subsample loaded debug rollout data using {ratio=} and change num rows {original_num_rows} -> {len(data)}"
                )
            metrics = None
        else:
            data = call_rollout_fn(self.generate_rollout, self.args, rollout_id, self.data_source, evaluation=False)
            metrics = data.metrics
            data = data.samples
            # flatten the data if it is a list of lists
            while isinstance(data[0], list):
                data = list(itertools.chain.from_iterable(data))

            if not self.args.disable_rollout_trim_samples:
                global_batch_size = self.args.global_batch_size
                if self.args.use_dynamic_global_batch_size:
                    logger.info(f"Collected {len(data)} samples from rollout to train with dynamic global batch size")
                    # TODO: this is a temporary solution, we should directly save dynamic_global_batch_size to rollout data
                    self._dynamic_global_batch_size = self._compute_dynamic_global_batch_size(len(data))
                    global_batch_size = self._dynamic_global_batch_size

                if len(data) % global_batch_size != 0:
                    trim_len = (len(data) // global_batch_size) * global_batch_size
                    if trim_len == 0:
                        raise ValueError(f"Not enough samples {len(data)} for global_batch_size {global_batch_size}")
                    origin_data_length = len(data)
                    data = data[:trim_len]
                    logger.info(f"trim number of samples from {origin_data_length} to {trim_len}")
                logger.info(f"Final collected {len(data)} samples from rollout to train")

        return data, metrics

    def _compute_dynamic_global_batch_size(self, num_samples: int) -> int:
        """Calculate dynamic global_batch_size to ensure only one training step.

        Strategy: global_batch_size = num_samples rounded down to a multiple of dp_size
        This ensures num_steps_per_rollout = num_samples // global_batch_size = 1
        """
        dp_size = self.train_parallel_config["dp_size"]
        original_gbs = self.args.global_batch_size

        # Round down to a multiple of dp_size to ensure only one training step
        dynamic_gbs = (num_samples // dp_size) * dp_size

        if dynamic_gbs == 0:
            # Too few samples, use at least dp_size
            dynamic_gbs = dp_size
            logger.warning(f"num_samples={num_samples} < dp_size={dp_size}, using dp_size as global_batch_size")

        # Calculate how many samples will be discarded
        wasted = num_samples - dynamic_gbs

        if dynamic_gbs != original_gbs or wasted > 0:
            logger.info(
                f"Dynamic global_batch_size: {original_gbs} -> {dynamic_gbs} "
                f"(num_samples={num_samples}, dp_size={dp_size}, "
                f"num_steps=1, wasted={wasted})"
            )

        return dynamic_gbs

    def _save_debug_rollout_data(self, data, rollout_id, evaluation: bool):
        # TODO to be refactored (originally Buffer._set_data)
        if (path_template := self.args.save_debug_rollout_data) is not None:
            path = Path(path_template.format(rollout_id=("eval_" if evaluation else "") + str(rollout_id)))
            logger.info(f"Save debug rollout data to {path}")
            path.parent.mkdir(parents=True, exist_ok=True)

            # TODO may improve the format
            if evaluation:
                dump_data = dict(
                    samples=[sample.to_dict() for dataset_name, info in data.items() for sample in info["samples"]]
                )
            else:
                dump_data = dict(
                    samples=[sample.to_dict() for sample in data],
                )

            torch.save(dict(rollout_id=rollout_id, **dump_data), path)

    def _post_process_rewards(self, samples: list[Sample] | list[list[Sample]]):
        if self.custom_reward_post_process_func is not None:
            return self.custom_reward_post_process_func(self.args, samples)

        raw_rewards = [sample.get_reward_value(self.args) for sample in samples]
        if (
            self.args.advantage_estimator in ["grpo", "gspo", "reinforce_plus_plus_baseline"]
            and self.args.rewards_normalization
        ):
            # group norm
            rewards = torch.tensor(raw_rewards, dtype=torch.float)
            if rewards.shape[-1] == self.args.n_samples_per_prompt * self.args.rollout_batch_size:
                rewards = rewards.reshape(-1, self.args.n_samples_per_prompt)
            else:
                # when samples count are not equal in each group
                rewards = rewards.view(-1, rewards.shape[-1])
            mean = rewards.mean(dim=-1, keepdim=True)
            rewards = rewards - mean
            std = rewards.std(dim=-1, keepdim=True)
            zero_std_mask = std <= 1e-12

            if self.args.advantage_estimator in ["grpo", "gspo"] and self.args.grpo_std_normalization:
                rewards = rewards / (std + 1e-6)
            rewards = torch.where(zero_std_mask, torch.zeros_like(rewards), rewards)

            return raw_rewards, rewards.flatten().tolist()

        return raw_rewards, raw_rewards

    def _convert_samples_to_train_data(self, samples: list[Sample] | list[list[Sample]]):
        """
        Convert inference generated samples to training data.
        """
        if self.custom_convert_samples_to_train_data_func is not None:
            return self.custom_convert_samples_to_train_data_func(self.args, samples)

        raw_rewards, rewards = self._post_process_rewards(samples)

        assert len(raw_rewards) == len(samples)
        assert len(rewards) == len(samples)

        train_data = {
            "tokens": [sample.tokens for sample in samples],
            "responses": [sample.response for sample in samples],
            "response_lengths": [sample.response_length for sample in samples],
            # some reward model, e.g. remote rm, may return multiple rewards,
            # we could use key to select the reward.
            "rewards": rewards,
            "raw_reward": raw_rewards,
            "truncated": [1 if sample.status == Sample.Status.TRUNCATED else 0 for sample in samples],
            "sample_indices": [sample.index for sample in samples],
        }

        # loss mask
        # TODO: compress the loss mask
        loss_masks = []
        for sample in samples:
            # always instantiate loss_mask if not provided
            if sample.loss_mask is None:
                sample.loss_mask = [1] * sample.response_length

            assert (
                len(sample.loss_mask) == sample.response_length
            ), f"loss mask length {len(sample.loss_mask)} != response length {sample.response_length}"
            if sample.remove_sample:
                sample.loss_mask = [0] * sample.response_length
            loss_masks.append(sample.loss_mask)
        train_data["loss_masks"] = loss_masks

        # overwriting the raw reward
        if samples[0].metadata and "raw_reward" in samples[0].metadata:
            train_data["raw_reward"] = [sample.metadata["raw_reward"] for sample in samples]

        def _is_success_reward(v) -> bool:
            if isinstance(v, dict):
                for k in ("outcome_reward", "raw_reward", "reward", "value", "score"):
                    vv = v.get(k, None)
                    if isinstance(vv, (int, float)):
                        return float(vv) == 1.0
                return False
            return isinstance(v, (int, float)) and float(v) == 1.0

        if samples and all(
            isinstance(getattr(s, "metadata", None), dict) and "success_mask" in s.metadata
            for s in samples
        ):
            train_data["success_mask"] = [bool(s.metadata["success_mask"]) for s in samples]
        else:
            train_data["success_mask"] = [_is_success_reward(r) for r in train_data["raw_reward"]]

        # Advantage diagnostics by sample label (positive/negative):
        # - main advantage: scalar training advantage signal from `rewards`
        # - turn advantage: mean of sample.turn_advantages over response tokens (when available)
        # - turn advantage abs: mean(|sample.turn_advantages|) over response tokens
        def _extract_main_advantage_fallback(sample):
            md = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
            if isinstance(md, dict) and md.get("search_r1_raw_reward") is not None:
                return float(md.get("search_r1_raw_reward", 0.0))
            r = getattr(sample, "reward", None)
            if isinstance(r, dict):
                for k in ("raw_reward", "outcome_reward", "reward", "value", "score"):
                    vv = r.get(k, None)
                    if isinstance(vv, (int, float)):
                        return float(vv)
                return 0.0
            if isinstance(r, (int, float)):
                return float(r)
            return 0.0

        def _to_float_or_none(v):
            if isinstance(v, (int, float, np.number)):
                return float(v)
            if torch.is_tensor(v) and v.numel() == 1:
                return float(v.item())
            return None

        def _extract_turn_advantage_stats(sample):
            ta = getattr(sample, "turn_advantages", None)
            if isinstance(ta, list) and len(ta) > 0:
                vals = [float(x) for x in ta]
                mean_v = float(sum(vals) / len(vals))
                abs_mean_v = float(sum(abs(v) for v in vals) / len(vals))
                return mean_v, abs_mean_v, True
            return 0.0, 0.0, False

        main_pos_vals: list[float] = []
        main_neg_vals: list[float] = []
        main_pos_cnt: list[int] = []
        main_neg_cnt: list[int] = []
        turn_pos_vals: list[float] = []
        turn_neg_vals: list[float] = []
        turn_pos_abs_vals: list[float] = []
        turn_neg_abs_vals: list[float] = []
        turn_pos_cnt: list[int] = []
        turn_neg_cnt: list[int] = []
        for i, s in enumerate(samples):
            is_pos = bool(train_data["success_mask"][i])
            main_adv = _to_float_or_none(rewards[i]) if i < len(rewards) else None
            if main_adv is None:
                main_adv = _extract_main_advantage_fallback(s)
            turn_adv_mean, turn_adv_abs_mean, has_turn_adv = _extract_turn_advantage_stats(s)

            main_pos_vals.append(main_adv if is_pos else 0.0)
            main_neg_vals.append(main_adv if not is_pos else 0.0)
            main_pos_cnt.append(1 if is_pos else 0)
            main_neg_cnt.append(1 if not is_pos else 0)

            turn_pos_vals.append(turn_adv_mean if (is_pos and has_turn_adv) else 0.0)
            turn_neg_vals.append(turn_adv_mean if ((not is_pos) and has_turn_adv) else 0.0)
            turn_pos_abs_vals.append(turn_adv_abs_mean if (is_pos and has_turn_adv) else 0.0)
            turn_neg_abs_vals.append(turn_adv_abs_mean if ((not is_pos) and has_turn_adv) else 0.0)
            turn_pos_cnt.append(1 if (is_pos and has_turn_adv) else 0)
            turn_neg_cnt.append(1 if ((not is_pos) and has_turn_adv) else 0)

        train_data["advantage/main_positive"] = main_pos_vals
        train_data["advantage/main_negative"] = main_neg_vals
        train_data["advantage/main_positive_sample_count"] = main_pos_cnt
        train_data["advantage/main_negative_sample_count"] = main_neg_cnt
        train_data["advantage/turn_positive"] = turn_pos_vals
        train_data["advantage/turn_negative"] = turn_neg_vals
        train_data["advantage/turn_positive_abs"] = turn_pos_abs_vals
        train_data["advantage/turn_negative_abs"] = turn_neg_abs_vals
        train_data["advantage/turn_positive_sample_count"] = turn_pos_cnt
        train_data["advantage/turn_negative_sample_count"] = turn_neg_cnt

        # Search-R1 div-by-tool-calls: pass raw (unweighted) reward for wandb logging
        if any(getattr(s, "metadata", None) and s.metadata.get("search_r1_raw_reward") is not None for s in samples):
            train_data["search_r1_raw_reward"] = [
                s.metadata.get("search_r1_raw_reward") if s.metadata.get("search_r1_raw_reward") is not None else s.get_reward_value(self.args)
                for s in samples
            ]
        if any(
            getattr(s, "metadata", None) and s.metadata.get("search_r1_combined_reward_pre_norm") is not None
            for s in samples
        ):
            train_data["search_r1_combined_reward_pre_norm"] = [
                float(s.metadata.get("search_r1_combined_reward_pre_norm", 0.0))
                if isinstance(getattr(s, "metadata", None), dict)
                else 0.0
                for s in samples
            ]
        # Optional Search-R1 scalar reward components for wandb tracking.
        if any(
            (isinstance(getattr(s, "reward", None), dict) and "format_reward" in s.reward)
            or (isinstance(getattr(s, "metadata", None), dict) and "search_r1_format_reward" in s.metadata)
            for s in samples
        ):
            train_data["format_reward"] = [
                float(s.reward.get("format_reward", 0.0))
                if isinstance(getattr(s, "reward", None), dict) and "format_reward" in s.reward
                else float(s.metadata.get("search_r1_format_reward", 0.0))
                if isinstance(getattr(s, "metadata", None), dict)
                else 0.0
                for s in samples
            ]
        if any(isinstance(getattr(s, "reward", None), dict) and "success_tool_bonus" in s.reward for s in samples):
            train_data["search_r1_success_tool_bonus"] = [
                float(s.reward.get("success_tool_bonus", 0.0))
                if isinstance(getattr(s, "reward", None), dict)
                else 0.0
                for s in samples
            ]
        # Turn-level value diagnostics over valid multi-turn samples.
        turn_value_mean_vals: list[float] = []
        turn_value_s0_vals: list[float] = []
        turn_value_sn_vals: list[float] = []
        v_gain_sn_s0_vals: list[float] = []
        delta_v_abs_mean_vals: list[float] = []
        delta_v_abs_p90_vals: list[float] = []
        for s in samples:
            md = getattr(s, "metadata", None)
            if not isinstance(md, dict) or int(md.get("search_r1_turn_value_mean_valid", 0)) <= 0:
                continue
            turn_value_mean_vals.append(float(md.get("search_r1_turn_value_mean", 0.0)))
            turn_value_s0_vals.append(float(md.get("search_r1_turn_value_s0", 0.0)))
            turn_value_sn_vals.append(float(md.get("search_r1_turn_value_sn", 0.0)))
            v_gain_sn_s0_vals.append(float(md.get("search_r1_v_gain_sn_s0", 0.0)))
            delta_v_abs_mean_vals.append(float(md.get("search_r1_delta_v_abs_mean", 0.0)))
            delta_v_abs_p90_vals.append(float(md.get("search_r1_delta_v_abs_p90", 0.0)))
        if turn_value_mean_vals:
            train_data["advantage/turn_value_mean"] = turn_value_mean_vals
        if turn_value_s0_vals:
            train_data["advantage/turn_value_s0_mean"] = turn_value_s0_vals
        if turn_value_sn_vals:
            train_data["advantage/turn_value_sn_mean"] = turn_value_sn_vals
        if v_gain_sn_s0_vals:
            train_data["advantage/v_gain_sn_s0"] = v_gain_sn_s0_vals
        if delta_v_abs_mean_vals:
            train_data["advantage/delta_v_abs_mean"] = delta_v_abs_mean_vals
        if delta_v_abs_p90_vals:
            train_data["advantage/delta_v_abs_p90"] = delta_v_abs_p90_vals

        _tcp = "tool_calls/positive_tool_calling"
        _tcn = "tool_calls/negative_tool_calling"
        _tpc = "tool_calls/positive_sample_count"
        _tnc = "tool_calls/negative_sample_count"
        if samples and all(
            isinstance(getattr(s, "metadata", None), dict) and _tcp in s.metadata and _tcn in s.metadata
            for s in samples
        ):
            train_data[_tcp] = [int(s.metadata[_tcp]) for s in samples]
            train_data[_tcn] = [int(s.metadata[_tcn]) for s in samples]
        if samples and all(
            isinstance(getattr(s, "metadata", None), dict) and _tpc in s.metadata and _tnc in s.metadata
            for s in samples
        ):
            train_data[_tpc] = [int(s.metadata[_tpc]) for s in samples]
            train_data[_tnc] = [int(s.metadata[_tnc]) for s in samples]

        # For rollout buffer
        if samples[0].metadata and "round_number" in samples[0].metadata:
            train_data["round_number"] = [sample.metadata["round_number"] for sample in samples]

        def _collect_optional_response_aligned_field(field_name: str) -> list | None:
            values = [getattr(sample, field_name, None) for sample in samples]
            if all(v is None for v in values):
                return None

            normalized_values = []
            for i, (value, sample) in enumerate(zip(values, samples, strict=False)):
                if value is not None:
                    normalized_values.append(value)
                    continue

                # Zero-length responses have no response-aligned payload and should be represented as empty lists.
                if sample.response_length == 0:
                    normalized_values.append([])
                    continue

                raise ValueError(
                    f"Sample index {i} has response_length={sample.response_length}, but `{field_name}` is None."
                )
            return normalized_values

        # Add rollout log probabilities for off-policy correction
        rollout_log_probs = _collect_optional_response_aligned_field("rollout_log_probs")
        if rollout_log_probs is not None:
            train_data["rollout_log_probs"] = rollout_log_probs

        if samples[0].rollout_routed_experts is not None:
            train_data["rollout_routed_experts"] = [sample.rollout_routed_experts for sample in samples]

        if samples[0].train_metadata is not None:
            train_data["metadata"] = [sample.train_metadata for sample in samples]

        if any(sample.multimodal_train_inputs is not None for sample in samples):
            train_data["multimodal_train_inputs"] = [sample.multimodal_train_inputs for sample in samples]

        teacher_log_probs = _collect_optional_response_aligned_field("teacher_log_probs")
        if teacher_log_probs is not None:
            train_data["teacher_log_probs"] = teacher_log_probs

        # turn_advantages may be None for single-turn samples even when response_length > 0,
        # so we cannot use _collect_optional_response_aligned_field (which raises on that case).
        # Collect only when at least one sample has non-None turn_advantages.
        raw_turn_advs = [getattr(s, "turn_advantages", None) for s in samples]
        if any(ta is not None for ta in raw_turn_advs):
            # Fill missing entries with None so loss.py can detect per-sample presence.
            train_data["turn_advantages"] = raw_turn_advs
        raw_turn_adv_masks = [getattr(s, "turn_adv_mask", None) for s in samples]
        if any(tm is not None for tm in raw_turn_adv_masks):
            # Fill missing entries with None so loss.py can detect per-sample presence.
            train_data["turn_adv_masks"] = raw_turn_adv_masks
        raw_turn_adv_weights = [getattr(s, "turn_adv_weights", None) for s in samples]
        if any(tw is not None for tw in raw_turn_adv_weights):
            # Fill missing entries with None so loss.py can detect per-sample presence.
            train_data["turn_adv_weights"] = raw_turn_adv_weights
        teacher_topk_ids = _collect_optional_response_aligned_field("teacher_topk_ids")
        if teacher_topk_ids is not None:
            train_data["teacher_topk_ids"] = teacher_topk_ids
        teacher_topk_logprobs = _collect_optional_response_aligned_field("teacher_topk_logprobs")
        if teacher_topk_logprobs is not None:
            train_data["teacher_topk_logprobs"] = teacher_topk_logprobs
        teacher_topk_probs = _collect_optional_response_aligned_field("teacher_topk_probs")
        if teacher_topk_probs is not None:
            train_data["teacher_topk_probs"] = teacher_topk_probs
        if hasattr(samples[0], "opd_token_mask"):
            opd_token_mask = _collect_optional_response_aligned_field("opd_token_mask")
            if opd_token_mask is not None:
                train_data["opd_token_mask"] = opd_token_mask

        # For samples that exceeded search step limit without a properly formatted final answer
        # (e.g. Search-R1 max_turns with no <answer>...</answer>), set advantage to 0 in training.
        # When generate sets metadata["zero_advantage"] (e.g. Search-R1: no <answer> in final response),
        # use it so format_invalid_ratio in rollout log corresponds to zero-advantage samples.
        def _zero_advantage(sample):
            if "zero_advantage" in sample.metadata:
                return bool(sample.metadata["zero_advantage"])
            return (
                sample.metadata.get("finish_reason") == "turns"
                if "finish_reason" in sample.metadata
                else sample.metadata.get("exceeded_search_step_limit", False)
            )

        train_data["zero_advantage"] = [_zero_advantage(s) for s in samples]

        return train_data

    def set_train_parallel_config(self, config: dict):
        self.train_parallel_config = config

    def _split_train_data_by_dp(self, data, dp_size):
        """Split the train data by data parallel size."""
        rollout_data = {}

        if "prompt" in data:
            rollout_data["prompt"] = data["prompt"]

        total_lengths = [len(t) for t in data["tokens"]]
        data["total_lengths"] = total_lengths

        if self.args.balance_data:
            partitions = get_seqlen_balanced_partitions(total_lengths, dp_size, equal_size=True)
        else:
            partitions = [range(i, len(total_lengths), dp_size) for i in range(dp_size)]

        rollout_data_refs = []

        for i in range(dp_size):
            rollout_data = {}
            partition = partitions[i]
            rollout_data["partition"] = partition
            for key in [
                "tokens",
                "responses",
                "multimodal_train_inputs",
                "response_lengths",
                "rewards",
                "truncated",
                "loss_masks",
                "round_number",
                "sample_indices",
                "rollout_log_probs",
                "rollout_routed_experts",
                "prompt",
                "teacher_log_probs",
                "teacher_topk_ids",
                "teacher_topk_logprobs",
                "teacher_topk_probs",
                "opd_token_mask",
                "turn_advantages",
                "turn_adv_masks",
                "turn_adv_weights",
                "zero_advantage",
                "success_mask",
                "tool_calls/positive_tool_calling",
                "tool_calls/negative_tool_calling",
                "tool_calls/positive_sample_count",
                "tool_calls/negative_sample_count",
                "advantage/main_positive",
                "advantage/main_negative",
                "advantage/main_positive_sample_count",
                "advantage/main_negative_sample_count",
                "advantage/turn_positive",
                "advantage/turn_negative",
                "advantage/turn_positive_abs",
                "advantage/turn_negative_abs",
                "advantage/turn_positive_sample_count",
                "advantage/turn_negative_sample_count",
            ]:
                if key not in data:
                    continue
                val = [data[key][j] for j in partition]
                rollout_data[key] = val
            # keys that need to be splited at train side
            for key in [
                "raw_reward",
                "search_r1_raw_reward",
                "search_r1_combined_reward_pre_norm",
                "format_reward",
                "search_r1_success_tool_bonus",
                "advantage/turn_value_mean",
                "advantage/turn_value_s0_mean",
                "advantage/turn_value_sn_mean",
                "advantage/v_gain_sn_s0",
                "advantage/delta_v_abs_mean",
                "advantage/delta_v_abs_p90",
                "total_lengths",
            ]:
                if key not in data:
                    continue
                rollout_data[key] = data[key]
            # Pass dynamic global_batch_size to training side
            if hasattr(self, "_dynamic_global_batch_size"):
                rollout_data["dynamic_global_batch_size"] = self._dynamic_global_batch_size
            rollout_data_refs.append(Box(ray.put(rollout_data)))
        return rollout_data_refs


def init_rollout_engines(args, pg, all_rollout_engines):
    if args.debug_train_only:
        return 0

    num_gpu_per_engine = min(args.rollout_num_gpus_per_engine, args.num_gpus_per_node)
    num_engines = args.rollout_num_gpus // num_gpu_per_engine
    assert len(all_rollout_engines) == num_engines
    if args.prefill_num_servers is not None:
        prefill_num_servers = args.prefill_num_servers * args.rollout_num_gpus_per_engine // num_gpu_per_engine
        assert (
            num_engines > prefill_num_servers
        ), f"num_engines {num_engines} should be larger than prefill_num_servers {prefill_num_servers}"

    pg, reordered_bundle_indices, reordered_gpu_ids = pg

    RolloutRayActor = ray.remote(SGLangEngine)

    rollout_engines = []
    for i in range(num_engines):
        if all_rollout_engines[i] is not None:
            continue

        num_gpus = 0.2
        num_cpus = num_gpus

        # Get the base GPU ID from placement group
        base_gpu_id = int(reordered_gpu_ids[i * num_gpu_per_engine])

        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=pg,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=reordered_bundle_indices[i * num_gpu_per_engine],
        )

        env_vars = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST} | {
            key: os.environ.get(key, default_val)
            for key, default_val in {
                "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
                "SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK": "true",
                "SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK": "true",
                "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true",
                "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
                "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
                "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
            }.items()
        }
        # Keep allocator configs empty for rollout engines. SGLang's TorchMemorySaver
        # currently fails when expandable_segments is enabled via alloc conf env vars.
        env_vars["PYTORCH_CUDA_ALLOC_CONF"] = ""
        env_vars["PYTORCH_ALLOC_CONF"] = ""

        worker_type = "regular"
        if args.prefill_num_servers is not None:
            if i < prefill_num_servers:
                worker_type = "prefill"
            else:
                worker_type = "decode"

        rollout_engine = RolloutRayActor.options(
            num_cpus=num_cpus,
            num_gpus=num_gpus,
            scheduling_strategy=scheduling_strategy,
            runtime_env={
                "env_vars": env_vars,
            },
        ).remote(args, rank=i, worker_type=worker_type, base_gpu_id=base_gpu_id)

        rollout_engines.append((i, rollout_engine))
        all_rollout_engines[i] = rollout_engine

    num_new_engines = len(rollout_engines)

    if num_new_engines == 0:
        return num_new_engines

    if args.rollout_external:
        addr_and_ports = _allocate_rollout_engine_addr_and_ports_external(args=args, rollout_engines=rollout_engines)
    else:
        addr_and_ports = _allocate_rollout_engine_addr_and_ports_normal(
            args=args, num_engines=num_engines, rollout_engines=rollout_engines
        )

    # TODO: don't ray.get here to overlap train actor init with rollout engine init.
    # somehow if we don't sync here, the --debug-rollout-only mode will crash.
    init_handles = [(rank, engine.init.remote(**(addr_and_ports[rank]))) for rank, engine in rollout_engines]
    for rank, init_handle in init_handles:
        try:
            ray.get(init_handle)
        except Exception as e:
            logger.exception(
                "Failed to initialize rollout engine rank=%s, addr_and_ports=%s. "
                "Check the corresponding Ray worker logs for the underlying SGLang error.",
                rank,
                addr_and_ports[rank],
            )
            raise RuntimeError(
                f"rollout engine init failed at rank={rank}, addr_and_ports={addr_and_ports[rank]}"
            ) from e

    return num_new_engines


def _allocate_rollout_engine_addr_and_ports_external(args, rollout_engines):
    addr_and_ports = []
    for rank, _ in rollout_engines:
        addr = args.rollout_external_engine_addrs[rank]
        [host, port] = addr.split(":")
        addr_and_ports.append(
            dict(
                dist_init_addr=addr,
                nccl_port=None,
                host=host,
                port=int(port),
            )
        )
    return addr_and_ports


def _allocate_rollout_engine_addr_and_ports_normal(*, args, num_engines, rollout_engines):
    # get ports
    # there are 4 ports we need to allocate
    # 1. server port
    # 2. nccl port
    # 3. dist_init_addr port
    # 4. other ports for dp_attention, which is of size 4 + dp_size
    num_engines_per_node = max(
        1, min(args.num_gpus_per_node, args.rollout_num_gpus) // args.rollout_num_gpus_per_engine
    )
    addr_and_ports = [{} for _ in range(num_engines)]

    # Calculate prefill limit to identify prefill engines
    prefill_limit = 0
    if args.prefill_num_servers is not None:
        num_gpu_per_engine = min(args.rollout_num_gpus_per_engine, args.num_gpus_per_node)
        prefill_limit = args.prefill_num_servers * args.rollout_num_gpus_per_engine // num_gpu_per_engine

    visited_nodes = set()
    for rank, engine in rollout_engines:
        if rank // num_engines_per_node in visited_nodes:
            continue
        visited_nodes.add(rank // num_engines_per_node)
        # TODO: currently when restarting engines, we will set port for all engines on this node starting with this rank.
        # e.g. for 8 gpus, if we are restarting engine on gpu 3, we will set port for engine 3,4,5,6,7 on this node.
        num_engines_on_this_node = num_engines_per_node - (rank % num_engines_per_node)

        def get_addr_and_ports(engine):
            # use small ports to prevent ephemeral port between 32768 and 65536.
            # also, ray uses port 10002-19999, thus we avoid near-10002 to avoid racing condition
            start_port = 15000

            def port(consecutive=1):
                nonlocal start_port
                _, port = ray.get(
                    engine._get_current_node_ip_and_free_port.remote(
                        start_port=start_port,
                        consecutive=consecutive,
                    )
                )
                start_port = port + consecutive
                return port

            def addr():
                addr, _ = ray.get(engine._get_current_node_ip_and_free_port.remote())
                return addr

            return addr, port

        get_addr, get_port = get_addr_and_ports(engine)

        for i in range(num_engines_on_this_node):
            current_rank = rank + i
            addr_and_ports[current_rank]["host"] = get_addr()
            addr_and_ports[current_rank]["port"] = get_port()
            addr_and_ports[current_rank]["nccl_port"] = get_port()

            if args.prefill_num_servers is not None and current_rank < prefill_limit:
                addr_and_ports[current_rank]["disaggregation_bootstrap_port"] = get_port()

        if args.rollout_num_gpus_per_engine > args.num_gpus_per_node:
            num_node_per_engine = args.rollout_num_gpus_per_engine // args.num_gpus_per_node
            if rank % num_node_per_engine == 0:
                # this is the first node in the engine, we need to allocate the dist_init_addr port
                dist_init_addr = f"{get_addr()}:{get_port(30 + args.sglang_dp_size)}"
                for i in range(num_node_per_engine):
                    addr_and_ports[rank + i]["dist_init_addr"] = dist_init_addr
        else:
            for i in range(num_engines_on_this_node):
                addr_and_ports[rank + i]["dist_init_addr"] = f"{get_addr()}:{get_port(30 + args.sglang_dp_size)}"

    for i, _ in rollout_engines:
        for key in ["port", "nccl_port", "dist_init_addr"]:
            assert key in addr_and_ports[i], f"Engine {i} {key} is not set."
        logger.info(f"Ports for engine {i}: {addr_and_ports[i]}")

    return addr_and_ports


def _start_router(args):
    """start sgl router and slime router"""
    if args.sglang_router_ip is not None:
        return

    args.sglang_router_ip = _wrap_ipv6(get_host_info()[1])
    if args.sglang_router_port is None:
        args.sglang_router_port = find_available_port(random.randint(3000, 4000))

    if args.use_slime_router:
        assert args.prefill_num_servers is None, "slime router does not support prefill_num_servers."
        from slime.router.router import run_router

        router_args = args

    else:
        from sglang_router.launch_router import RouterArgs

        from slime.utils.http_utils import run_router

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)
        router_args.host = args.sglang_router_ip
        router_args.port = args.sglang_router_port
        router_args.prometheus_port = find_available_port(random.randint(4000, 5000))
        router_args.log_level = "warn"
        router_args.request_timeout_secs = args.sglang_router_request_timeout_secs

        if hasattr(args, "sglang_router_policy") and args.sglang_router_policy:
            router_args.policy = args.sglang_router_policy

        if args.prefill_num_servers is not None:
            router_args.pd_disaggregation = True

        logger.info(f"Launch router with args: {router_args}")

    # Use spawn to avoid forking a Ray actor process that may already host
    # event-loop threads (uvloop/libuv), which can trigger native aborts.
    mp_ctx = multiprocessing.get_context("spawn")
    process = mp_ctx.Process(
        target=run_router,
        args=(router_args,),
    )
    process.daemon = True  # Set the process as a daemon
    process.start()
    # Wait 3 seconds
    time.sleep(3)
    assert process.is_alive()
    logger.info(f"Router launched at {args.sglang_router_ip}:{args.sglang_router_port}")


def _log_eval_rollout_data(rollout_id, args, data, extra_metrics: dict[str, Any] | None = None):
    if args.custom_eval_rollout_log_function_path is not None:
        custom_log_func = load_function(args.custom_eval_rollout_log_function_path)
        if custom_log_func(rollout_id, args, data, extra_metrics):
            return

    def _is_numeric(v: Any) -> bool:
        return isinstance(v, (int, float, np.number)) and not isinstance(v, bool)

    def _collect_numeric_components(value: Any, prefix: str = "") -> dict[str, float]:
        if _is_numeric(value):
            return {prefix.rstrip(".") or "value": float(value)}
        if not isinstance(value, dict):
            return {}

        out: dict[str, float] = {}
        for key, sub_value in value.items():
            # Skip bulky / non-metric bookkeeping payloads.
            if key == "meta_info":
                continue
            child_prefix = f"{prefix}{key}."
            out.update(_collect_numeric_components(sub_value, child_prefix))
        return out

    def _extract_main_eval_reward(value: Any, preferred_key: str | None) -> float | None:
        if _is_numeric(value):
            return float(value)
        if not isinstance(value, dict):
            return None

        if preferred_key:
            preferred_value = value.get(preferred_key)
            if _is_numeric(preferred_value):
                return float(preferred_value)

        # Common conventions from reward model dict payloads.
        for key in ("reward", "score", "value"):
            candidate = value.get(key)
            if _is_numeric(candidate):
                return float(candidate)

        # If only one numeric leaf exists, treat it as main reward.
        numeric_leaves = _collect_numeric_components(value)
        if len(numeric_leaves) == 1:
            return next(iter(numeric_leaves.values()))
        return None

    log_dict = extra_metrics or {}
    reward_key = args.eval_reward_key or args.reward_key
    for key in data.keys():
        rewards = data[key]["rewards"]
        scalar_rewards: list[float] = []
        component_values: dict[str, list[float]] = {}

        for reward in rewards:
            main_reward = _extract_main_eval_reward(reward, reward_key)
            if main_reward is not None:
                scalar_rewards.append(main_reward)

            for component_name, component_value in _collect_numeric_components(reward).items():
                component_values.setdefault(component_name, []).append(component_value)

        if scalar_rewards:
            log_dict[f"eval/{key}"] = sum(scalar_rewards) / len(scalar_rewards)
        else:
            logger.warning(
                f"Skip eval/{key}: no scalar reward found in {len(rewards)} rewards "
                f"(set --eval-reward-key/--reward-key if rewards are dicts)."
            )

        for component_name, values in component_values.items():
            if values:
                log_dict[f"eval/{key}/{component_name}"] = sum(values) / len(values)

        if (samples := data[key].get("samples")) is not None:
            log_dict |= dict_add_prefix(compute_metrics_from_samples(args, samples), f"eval/{key}/")
        if "truncated" in data[key]:
            truncated = data[key]["truncated"]
            log_dict[f"eval/{key}-truncated_ratio"] = sum(truncated) / len(truncated)
        if args.log_passrate and scalar_rewards:
            log_dict |= dict_add_prefix(
                compute_pass_rate(
                    flat_rewards=scalar_rewards,
                    group_size=args.n_samples_per_eval_prompt,
                ),
                f"eval/{key}-",
            )

    logger.info(f"eval {rollout_id}: {log_dict}")

    step = compute_rollout_step(args, rollout_id)
    log_dict["eval/step"] = step
    logging_utils.log(args, log_dict, step_key="eval/step")

    return log_dict


def _log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    if args.custom_rollout_log_function_path is not None:
        custom_log_func = load_function(args.custom_rollout_log_function_path)
        if custom_log_func(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
            return

    if args.load_debug_rollout_data:
        return

    log_dict = {**(rollout_extra_metrics or {})}
    log_dict |= dict_add_prefix(compute_metrics_from_samples(args, samples), "rollout/")
    log_dict |= dict_add_prefix(compute_perf_metrics_from_samples(args, samples, rollout_time), "perf/")
    logger.info(f"perf {rollout_id}: {log_dict}")
    step = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = step
    logging_utils.log(args, log_dict, step_key="rollout/step")


def compute_metrics_from_samples(args, samples):
    response_lengths = [sample.effective_response_length for sample in samples]

    log_dict = {}
    log_dict |= dict_add_prefix(compute_statistics(response_lengths), "response_len/")
    log_dict |= _compute_zero_std_metrics(args, samples)
    log_dict |= _compute_reward_cat_metrics(args, samples)
    log_dict["repetition_frac"] = np.mean([int(has_repetition(s.response)) for s in samples]).item()
    log_dict["truncated_ratio"] = np.mean([int(s.status == Sample.Status.TRUNCATED) for s in samples]).item()
    return log_dict


def compute_perf_metrics_from_samples(args, samples, rollout_time):
    non_generation_time = [sample.non_generation_time for sample in samples]

    log_dict = {}
    log_dict["rollout_time"] = rollout_time
    if max(non_generation_time) > 0:
        log_dict |= dict_add_prefix(compute_statistics(non_generation_time), "non_generation_time/")

    def token_perf(response_lengths, non_generation_time, key=""):
        max_response_length = max(response_lengths)
        if args.rollout_num_gpus:
            log_dict[f"{key}tokens_per_gpu_per_sec"] = sum(response_lengths) / rollout_time / args.rollout_num_gpus
        log_dict[f"longest_{key}sample_tokens_per_sec"] = max_response_length / rollout_time

        if max(non_generation_time) == 0:
            return

        non_generation_time = [
            t for t, length in zip(non_generation_time, response_lengths, strict=True) if length == max_response_length
        ]
        mean_non_generation_time = sum(non_generation_time) / len(non_generation_time)

        log_dict[f"longest_{key}sample_non_generation_time"] = mean_non_generation_time
        log_dict[f"longest_{key}sample_tokens_per_sec_without_non_generation"] = max_response_length / (
            rollout_time - mean_non_generation_time
        )

    token_perf([sample.response_length for sample in samples], non_generation_time, key="")
    token_perf([sample.effective_response_length for sample in samples], non_generation_time, key="effective_")

    return log_dict


def _compute_zero_std_metrics(args, all_samples: list[Sample]):
    # only compute in GRPO-like algorithms where one prompt has multiple responses
    if args.advantage_estimator == "ppo":
        return {}

    def _is_zero_std(samples: list[Sample]):
        rewards = [sample.get_reward_value(args) for sample in samples]
        return len(rewards) == 0 or all(rewards[0] == r for r in rewards)

    all_sample_groups = group_by(all_samples, lambda s: s.group_index)
    interesting_sample_groups = [g for g in all_sample_groups.values() if _is_zero_std(g)]

    interesting_rewards = [str(round(g[0].get_reward_value(args), 1)) for g in interesting_sample_groups]

    return {f"zero_std/count_{reward}": len(items) for reward, items in group_by(interesting_rewards).items()}


def _compute_spec_metrics(args, all_samples: list[Sample]):
    if args.sglang_speculative_algorithm is None:
        return {}
    num_samples = len(all_samples)
    metrics = {}
    metrics["spec_accept_rate"] = sum(sample.spec_info.spec_accept_rate for sample in all_samples) / num_samples
    metrics["spec_accept_length"] = sum(sample.spec_info.spec_accept_length for sample in all_samples) / num_samples
    return metrics


def _compute_prefix_cache_metrics(args, all_samples: list[Sample]):
    num_samples = len(all_samples)
    metrics = {}
    total_cached_tokens = sum(sample.prefix_cache_info.cached_tokens for sample in all_samples)
    total_prompt_tokens = sum(sample.prefix_cache_info.total_prompt_tokens for sample in all_samples)

    metrics["prefix_cache_hit_rate"] = total_cached_tokens / total_prompt_tokens if total_prompt_tokens > 0 else 0.0
    metrics["avg_cached_tokens_per_sample"] = total_cached_tokens / num_samples
    return metrics


def _compute_reward_cat_metrics(args, all_samples: list[Sample]):
    reward_cat_key = args.log_reward_category
    if reward_cat_key is None:
        return {}

    samples_of_reward_cat = group_by(all_samples, lambda s: s.reward[reward_cat_key])

    return {f"error_cat/{reward_cat}": len(s) / len(all_samples) for reward_cat, s in samples_of_reward_cat.items()}
