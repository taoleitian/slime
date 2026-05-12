from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Any

import torch
import torch.distributed as dist


_CURRENT_CAPTURE: "RouterShiftCapture | None" = None
_ROUTER_SHIFT_PATCHED = False


@dataclass
class RouterShiftCapture:
    mode: str
    old_topk_indices: list[torch.Tensor] = field(default_factory=list)
    old_topk_logprobs: list[torch.Tensor] = field(default_factory=list)
    current_logprobs: list[torch.Tensor] = field(default_factory=list)

    def record_router(self, router: Any, logits: torch.Tensor, routing_map: torch.Tensor) -> None:
        if self.mode not in {"old", "current"}:
            raise RuntimeError(f"Unsupported router shift capture mode: {self.mode}")

        with torch.no_grad():
            logits = logits.detach()
            if logits.size(-1) != int(router.config.num_moe_experts):
                raise RuntimeError(
                    "Router logits expert dimension does not match config: "
                    f"{logits.size(-1)} vs {router.config.num_moe_experts}"
                )

            logprobs = _compute_router_logprobs(router, logits)
            logprobs = _maybe_gather_sequence_parallel(router, logprobs)
            logprobs = logprobs.reshape(-1, logprobs.size(-1)).contiguous()

            if self.mode == "current":
                self.current_logprobs.append(logprobs)
                return

            routing_shape = tuple(logits.shape[:-1]) + (logits.size(-1),)
            if routing_map.numel() != prod(routing_shape):
                raise RuntimeError(
                    "Router routing_map cannot be reshaped to logits token layout: "
                    f"routing_map={tuple(routing_map.shape)}, logits={tuple(logits.shape)}"
                )
            routing_map = routing_map.reshape(routing_shape).float()
            routing_map = _maybe_gather_sequence_parallel(router, routing_map).bool()
            routing_map = routing_map.reshape(-1, routing_map.size(-1)).contiguous()

            topk_indices = _selected_indices_from_routing_map(
                routing_map, int(router.config.moe_router_topk)
            )
            topk_logprobs = logprobs.gather(dim=-1, index=topk_indices)
            self.old_topk_indices.append(topk_indices)
            self.old_topk_logprobs.append(topk_logprobs)


def ensure_router_shift_patched() -> None:
    global _ROUTER_SHIFT_PATCHED
    if _ROUTER_SHIFT_PATCHED:
        return

    from megatron.core.transformer.moe.router import TopKRouter

    original_routing = TopKRouter.routing

    def routing_with_router_shift_capture(self, logits: torch.Tensor):
        probs, routing_map = original_routing(self, logits)
        capture = _CURRENT_CAPTURE
        if capture is not None:
            capture.record_router(self, logits, routing_map)
        return probs, routing_map

    routing_with_router_shift_capture._slime_router_shift_patched = True
    routing_with_router_shift_capture._slime_router_shift_original = original_routing
    TopKRouter.routing = routing_with_router_shift_capture
    _ROUTER_SHIFT_PATCHED = True


def start_router_shift_capture(mode: str) -> None:
    global _CURRENT_CAPTURE
    if _CURRENT_CAPTURE is not None:
        raise RuntimeError("Router shift capture is already active.")
    ensure_router_shift_patched()
    _CURRENT_CAPTURE = RouterShiftCapture(mode=mode)


def stop_router_shift_capture() -> RouterShiftCapture:
    global _CURRENT_CAPTURE
    if _CURRENT_CAPTURE is None:
        raise RuntimeError("Router shift capture is not active.")
    capture = _CURRENT_CAPTURE
    _CURRENT_CAPTURE = None
    if capture.mode == "old" and (not capture.old_topk_indices or not capture.old_topk_logprobs):
        raise RuntimeError("Router shift capture did not collect old router top-k tensors.")
    if capture.mode == "current" and not capture.current_logprobs:
        raise RuntimeError("Router shift capture did not collect current router logprobs.")
    return capture


def extract_old_router_shift_tensors(
    capture: RouterShiftCapture,
    *,
    args: Any,
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
) -> dict[str, list[torch.Tensor]]:
    if capture.mode != "old":
        raise RuntimeError(f"Expected old router capture, got {capture.mode}.")
    if len(capture.old_topk_indices) != len(capture.old_topk_logprobs):
        raise RuntimeError(
            "Mismatched old router capture layer counts: "
            f"indices={len(capture.old_topk_indices)}, logprobs={len(capture.old_topk_logprobs)}"
        )
    return {
        "old_router_topk_indices": _slice_layer_tensors_by_response(
            capture.old_topk_indices,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
        ),
        "old_router_topk_logprobs": _slice_layer_tensors_by_response(
            capture.old_topk_logprobs,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
        ),
    }


def extract_current_router_shift_tensors(
    capture: RouterShiftCapture,
    *,
    args: Any,
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
) -> dict[str, list[torch.Tensor]]:
    if capture.mode != "current":
        raise RuntimeError(f"Expected current router capture, got {capture.mode}.")
    return {
        "current_router_logprobs": _slice_layer_tensors_by_response(
            capture.current_logprobs,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
        )
    }


def compute_router_shift_metrics(
    old_router_topk_indices: list[torch.Tensor] | torch.Tensor,
    old_router_topk_logprobs: list[torch.Tensor] | torch.Tensor,
    current_router_logprobs: list[torch.Tensor] | torch.Tensor,
    loss_mask: list[torch.Tensor] | torch.Tensor,
    gamma_min: float = 0.8,
    distributed: bool = True,
) -> dict[str, torch.Tensor]:
    old_indices_list = _as_sample_list(old_router_topk_indices, "old_router_topk_indices")
    old_logprobs_list = _as_sample_list(old_router_topk_logprobs, "old_router_topk_logprobs")
    current_logprobs_list = _as_sample_list(current_router_logprobs, "current_router_logprobs")
    loss_mask_list = _as_sample_list(loss_mask, "loss_mask")

    if not (
        len(old_indices_list)
        == len(old_logprobs_list)
        == len(current_logprobs_list)
        == len(loss_mask_list)
    ):
        raise RuntimeError(
            "Router shift sample count mismatch: "
            f"indices={len(old_indices_list)}, old_logprobs={len(old_logprobs_list)}, "
            f"current={len(current_logprobs_list)}, loss_mask={len(loss_mask_list)}"
        )

    device = _first_tensor_device(old_logprobs_list, current_logprobs_list, loss_mask_list)
    local_delta_sum = torch.zeros((), device=device, dtype=torch.float32)
    local_ratio_sum = torch.zeros((), device=device, dtype=torch.float32)
    local_clip_sum = torch.zeros((), device=device, dtype=torch.float32)
    local_count = torch.zeros((), device=device, dtype=torch.float32)

    with torch.no_grad():
        for sample_id, (old_indices, old_logprobs, current_logprobs, mask) in enumerate(
            zip(old_indices_list, old_logprobs_list, current_logprobs_list, loss_mask_list, strict=True)
        ):
            _validate_router_shift_sample(
                sample_id,
                old_indices=old_indices,
                old_logprobs=old_logprobs,
                current_logprobs=current_logprobs,
                loss_mask=mask,
            )
            old_indices = old_indices.to(device=current_logprobs.device, dtype=torch.long)
            old_logprobs = old_logprobs.to(device=current_logprobs.device, dtype=torch.float32)
            current_logprobs = current_logprobs.float()
            mask = mask.to(device=current_logprobs.device).bool()

            current_on_old = current_logprobs.gather(dim=-1, index=old_indices)
            delta_layer = (current_on_old - old_logprobs).abs().mean(dim=-1)
            delta_token = delta_layer.mean(dim=0)
            valid_delta = delta_token[mask]

            if valid_delta.numel() == 0:
                continue

            gamma_token = torch.exp(-valid_delta)
            local_delta_sum = local_delta_sum + valid_delta.sum()
            local_ratio_sum = local_ratio_sum + gamma_token.sum()
            local_clip_sum = local_clip_sum + (gamma_token < gamma_min).float().sum()
            local_count = local_count + torch.tensor(
                float(valid_delta.numel()), device=current_logprobs.device, dtype=torch.float32
            )

        if distributed and dist.is_available() and dist.is_initialized():
            from megatron.core import mpu

            reduce_group = mpu.get_data_parallel_group(with_context_parallel=True)
            for tensor in (local_delta_sum, local_ratio_sum, local_clip_sum, local_count):
                dist.all_reduce(tensor, group=reduce_group)

        denom = torch.clamp_min(local_count, 1.0)
        return {
            "train/router_shift_delta": local_delta_sum / denom,
            "train/router_shift_ratio": local_ratio_sum / denom,
            "train/router_shift_clipfrac": local_clip_sum / denom,
        }


def _compute_router_logprobs(router: Any, logits: torch.Tensor) -> torch.Tensor:
    score_function = getattr(router, "score_function", getattr(router.config, "moe_router_score_function", None))
    logits = logits.float()
    if score_function == "softmax":
        return torch.log_softmax(logits, dim=-1)
    if score_function == "sigmoid":
        scores = torch.sigmoid(logits)
        tiny = torch.finfo(scores.dtype).tiny
        probs = scores / torch.clamp_min(scores.sum(dim=-1, keepdim=True), tiny)
        return torch.log(torch.clamp_min(probs, tiny))
    raise RuntimeError(f"Router shift metrics only support softmax/sigmoid routers, got {score_function!r}.")


def _maybe_gather_sequence_parallel(router: Any, tensor: torch.Tensor) -> torch.Tensor:
    if not getattr(router.config, "sequence_parallel", False):
        return tensor
    from megatron.core import tensor_parallel

    return tensor_parallel.gather_from_sequence_parallel_region(
        tensor.contiguous(), tensor_parallel_output_grad=False
    )


def _selected_indices_from_routing_map(routing_map: torch.Tensor, topk: int) -> torch.Tensor:
    if routing_map.dim() != 2:
        raise RuntimeError(f"Expected flattened routing_map [tokens, experts], got {tuple(routing_map.shape)}")
    selected_per_token = routing_map.long().sum(dim=-1)
    if not torch.all(selected_per_token == topk):
        min_selected = int(selected_per_token.min().item()) if selected_per_token.numel() else 0
        max_selected = int(selected_per_token.max().item()) if selected_per_token.numel() else 0
        raise RuntimeError(
            "Router shift metrics require exactly top-k selected experts per token. "
            f"Expected {topk}, observed min={min_selected}, max={max_selected}."
        )
    if routing_map.size(0) == 0:
        return torch.empty((0, topk), device=routing_map.device, dtype=torch.long)
    return routing_map.nonzero(as_tuple=False)[:, 1].reshape(routing_map.size(0), topk).long()


def _slice_layer_tensors_by_response(
    layer_tensors: list[torch.Tensor],
    *,
    args: Any,
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
) -> list[torch.Tensor]:
    if not layer_tensors:
        raise RuntimeError("Router shift capture has no layer tensors.")
    per_layer_chunks = [
        _slice_flat_tensor_by_response(
            layer_tensor,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
        )
        for layer_tensor in layer_tensors
    ]

    sample_count = len(total_lengths)
    result = []
    for sample_id in range(sample_count):
        chunks = [layer_chunks[sample_id] for layer_chunks in per_layer_chunks]
        first_shape = chunks[0].shape
        for layer_id, chunk in enumerate(chunks):
            if chunk.shape != first_shape:
                raise RuntimeError(
                    "Router shift response slice shape mismatch across layers: "
                    f"sample={sample_id}, layer=0 shape={tuple(first_shape)}, "
                    f"layer={layer_id} shape={tuple(chunk.shape)}"
                )
        result.append(torch.stack(chunks, dim=0))
    return result


def _slice_flat_tensor_by_response(
    tensor: torch.Tensor,
    *,
    args: Any,
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
) -> list[torch.Tensor]:
    from megatron.core import mpu

    from .cp_utils import get_logits_and_tokens_offset_with_cp

    if tensor.dim() < 2:
        raise RuntimeError(f"Expected router tensor [tokens, ...], got {tuple(tensor.shape)}")

    qkv_format = args.qkv_format
    cp_size = mpu.get_context_parallel_world_size()
    chunks: list[torch.Tensor] = []
    end = 0

    for i, (total_length, response_length) in enumerate(
        zip(total_lengths, response_lengths, strict=True)
    ):
        max_seq_len = max_seq_lens[i] if max_seq_lens is not None else None
        if cp_size == 1:
            if qkv_format == "bshd":
                if max_seq_len is None:
                    raise RuntimeError("max_seq_lens is required for bshd router shift slicing.")
                end = max_seq_len * i + total_length
            else:
                end += total_length
            start = end - response_length
            chunks.append(tensor[start - 1 : end - 1])
            continue

        chunk_size, chunks_offset, logits_offset, _ = get_logits_and_tokens_offset_with_cp(
            total_length, response_length, qkv_format, max_seq_len
        )
        tensor_0 = tensor[end : end + chunk_size]
        tensor_1 = tensor[end + chunk_size : end + 2 * chunk_size]
        end += 2 * chunk_size

        tensor_0 = tensor_0[
            logits_offset[0][0] - chunks_offset[0][0] : logits_offset[0][1] - chunks_offset[0][0]
        ]
        tensor_1 = tensor_1[
            logits_offset[1][0] - chunks_offset[1][0] : logits_offset[1][1] - chunks_offset[1][0]
        ]
        chunks.append(torch.cat([tensor_0, tensor_1], dim=0))

    return chunks


def _as_sample_list(value: list[torch.Tensor] | torch.Tensor, name: str) -> list[torch.Tensor]:
    if isinstance(value, list):
        return value
    if torch.is_tensor(value):
        if name == "loss_mask":
            if value.dim() != 2:
                raise RuntimeError(f"{name} tensor must have shape [B, T], got {tuple(value.shape)}")
            return [value[i] for i in range(value.size(0))]
        if value.dim() < 3:
            raise RuntimeError(f"{name} tensor must include a sample dimension, got {tuple(value.shape)}")
        return [value[:, i] for i in range(value.size(1))]
    raise RuntimeError(f"{name} must be a tensor or list of tensors, got {type(value).__name__}")


def _first_tensor_device(*values: list[torch.Tensor]) -> torch.device:
    for tensors in values:
        for tensor in tensors:
            if torch.is_tensor(tensor):
                return tensor.device
    raise RuntimeError("Router shift metrics received no tensors.")


def _validate_router_shift_sample(
    sample_id: int,
    *,
    old_indices: torch.Tensor,
    old_logprobs: torch.Tensor,
    current_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
) -> None:
    if old_indices.dim() != 3:
        raise RuntimeError(
            f"old_router_topk_indices[{sample_id}] must have shape [L, T, K], got {tuple(old_indices.shape)}"
        )
    if old_logprobs.shape != old_indices.shape:
        raise RuntimeError(
            f"old_router_topk_logprobs[{sample_id}] shape {tuple(old_logprobs.shape)} "
            f"does not match indices shape {tuple(old_indices.shape)}"
        )
    if current_logprobs.dim() != 3:
        raise RuntimeError(
            f"current_router_logprobs[{sample_id}] must have shape [L, T, E], "
            f"got {tuple(current_logprobs.shape)}"
        )
    if current_logprobs.shape[:2] != old_indices.shape[:2]:
        raise RuntimeError(
            f"current_router_logprobs[{sample_id}] layer/token shape {tuple(current_logprobs.shape[:2])} "
            f"does not match old indices {tuple(old_indices.shape[:2])}"
        )
    if loss_mask.dim() != 1 or loss_mask.size(0) != old_indices.size(1):
        raise RuntimeError(
            f"loss_mask[{sample_id}] must have shape [T] with T={old_indices.size(1)}, "
            f"got {tuple(loss_mask.shape)}"
        )
    max_index = int(old_indices.max().item()) if old_indices.numel() else -1
    if max_index >= current_logprobs.size(-1):
        raise RuntimeError(
            f"old_router_topk_indices[{sample_id}] contains expert id {max_index}, "
            f"but current_router_logprobs has E={current_logprobs.size(-1)}"
        )
