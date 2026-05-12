import argparse
import json
import logging
import os
from typing import Any

import yaml
from sglang_router.launch_router import RouterArgs
from transformers import AutoConfig

from slime.backends.sglang_utils.arguments import add_sglang_arguments
from slime.backends.sglang_utils.arguments import validate_args as sglang_validate_args
from slime.utils.eval_config import EvalDatasetConfig, build_eval_dataset_configs, ensure_dataset_list
from slime.utils.logging_utils import configure_logger

logger = logging.getLogger(__name__)


def reset_arg(parser, name, **kwargs):
    """
    Reset the default value of a Megatron argument.
    :param parser: The argument parser.
    :param name: The name of the argument to reset.
    :param default: The new default value.
    """
    for action in parser._actions:
        if name in action.option_strings:
            if "default" in kwargs:
                action.default = kwargs["default"]
            break
    else:
        parser.add_argument(name, **kwargs)


def get_slime_extra_args_provider(add_custom_arguments=None):
    def add_slime_arguments(parser):
        # Ray
        def add_cluster_arguments(parser):
            parser.add_argument("--actor-num-nodes", type=int, default=1, help="Number of nodes for training actor")
            parser.add_argument(
                "--actor-num-gpus-per-node", type=int, default=8, help="Number of gpus per node for training actor"
            )
            parser.add_argument(
                "--critic-num-nodes", type=int, default=None, help="Number of nodes for training actor"
            )
            parser.add_argument(
                "--critic-num-gpus-per-node", type=int, default=None, help="Number of gpus per node for training actor"
            )

            parser.add_argument(
                "--rollout-num-gpus",
                type=int,
                default=None,
                help=(
                    "Number of GPUs for inference. Note that when using --colocate, "
                    "i.e. the training and the inference engines are on the same gpus, this param will be ignored and will be set as "
                    "actor_num_gpus_per_node * actor_num_nodes."
                ),
            )
            parser.add_argument(
                "--rollout-num-gpus-per-engine",
                type=int,
                default=1,
                help="Number of GPUs per inference engine, just like the tp_size in sglang.",
            )
            parser.add_argument(
                "--num-gpus-per-node",
                type=int,
                default=8,
                help=(
                    "Number of gpus per node for rollout."
                    "Notice: If you are going to use less than 8 gpus per node under colocate mode, you should set this number."
                ),
            )
            parser.add_argument(
                "--colocate",
                action="store_true",
                default=False,
                help=(
                    "Whether to colocate the inference engines and the actor. "
                    "Turning this on will also set --offload to true."
                ),
            )
            parser.add_argument(
                "--offload",
                action="store_true",
                default=False,
                help=("Equivalent to --offload-train + --offload-rollout. "),
            )
            parser.add_argument(
                "--offload-train",
                action=argparse.BooleanOptionalAction,
                help=(
                    "Whether to offload the training actor to CPU during training. "
                    "This will always be true when --colocate is set."
                ),
            )
            parser.add_argument(
                "--offload-rollout",
                action=argparse.BooleanOptionalAction,
                help=(
                    "Whether to offload the rollout generator to CPU during training. "
                    "This will always be true when --colocate is set."
                ),
            )

            reset_arg(parser, "--distributed-backend", type=str, default="nccl")
            reset_arg(parser, "--distributed-timeout-minutes", type=int, default=10)

            return parser

        def add_train_arguments(parser):
            parser.add_argument(
                "--train-backend",
                type=str,
                choices=["megatron", "fsdp"],
                default="megatron",
                help="The backend for training.",
            )
            parser.add_argument(
                "--qkv-format",
                type=str,
                choices=["thd", "bshd"],
                default="thd",
                help="The qkv layout for Megatron backend.",
            )
            parser.add_argument(
                "--true-on-policy-mode",
                action="store_true",
                default=False,
                help="Whether to enable true-on-policy mode.",
            )
            parser.add_argument(
                "--train-env-vars",
                type=json.loads,
                default="{}",
                help="Extra environment variables for training process, e.g. PyTorch memory management ones.",
            )
            parser.add_argument(
                "--train-memory-margin-bytes",
                type=int,
                default=1024**3,
                help="Add margin for train memory allocation. By default we will reserve 1GB as margin.",
            )
            parser.add_argument(
                "--disable-weights-backuper",
                action="store_false",
                dest="enable_weights_backuper",
                help="Whether to disable weights backuper to save host memory.",
            )
            parser.add_argument(
                "--megatron-to-hf-mode",
                choices=["raw", "bridge"],
                default="raw",
                help="The method to convert megatron weights to hugging face weights for SGLang.",
            )
            parser.add_argument(
                "--custom-model-provider-path",
                type=str,
                default=None,
                help=(
                    "Path to a custom model provider function. "
                    "If set, we will use this function instead of the default model provider. "
                    "The function should have the signature "
                    "`def custom_model_provider(pre_process: bool, post_process: bool, vp_stage: int | None = None) -> GPTModel`. "
                    "Example: 'my_module.my_model_provider'."
                ),
            )
            parser.add_argument(
                "--recompute-loss-function",
                action="store_true",
                help="Whether to disable recompute loss function to save memory during training.",
            )
            parser.add_argument(
                "--log-probs-chunk-size", type=int, default=-1, help="Chunk size to compute log probs to save memory"
            )
            parser.add_argument(
                "--only-train-params-name-list",
                type=str,
                nargs="*",
                default=None,
                help=r"""List of regex patterns of parameter names to TRAIN. All other parameters will be FROZEN. 
                        Supports Python regex syntax (re.search).

                        Examples:
                        1. Train ONLY MoE experts:
                            --only-train-params-name-list experts

                        2. Train ONLY Indexer parameters:
                            --only-train-params-name-list self_attention.wq_b self_attention.wk self_attention.k_norm self_attention.weights_proj

                        3. Train ONLY Layer 20 to 23:
                            --only-train-params-name-list layers\.2[0-3]\.
                        """,
            )

            parser.add_argument(
                "--freeze-params-name-list",
                type=str,
                nargs="*",
                default=None,
                help="""List of regex patterns of parameter names to FREEZE. Other parameters will remain trainable.
                        Supports Python regex syntax (re.search).

                        Examples:
                        1. Freeze Embeddings and Output Layer (common for fine-tuning):
                            --freeze-params-name-list embedding output_layer

                        2. Freeze Indexer parameters:
                            --freeze-params-name-list self_attention.wq_b self_attention.wk self_attention.k_norm self_attention.weights_proj

                        3. Freeze specific projection layers (e.g., all Gate/Up projections):
                            --freeze-params-name-list linear_fc1
                        """,
            )

            return parser

        # rollout
        def add_rollout_arguments(parser):
            parser.add_argument(
                "--hf-checkpoint",
                type=str,
                default=None,
                help=(
                    "The huggingface checkpoint of the trained model. "
                    "This is used to initialize sglang and also provide the tokenizer. "
                    "Note that, we will always update the parameters in sglang with that of megatron before training, "
                    "so you only need to provide a huggingface checkpoint that has the same architecture as the model you want to train. "
                    "It doesn't necessary need to contain the most up-to-date parameters."
                ),
            )
            parser.add_argument(
                "--model-name",
                type=str,
                default=None,
                help=(
                    "The name of the model, this is used to convert the megatron weights into huggingface format. "
                    "If not set, we will use `type(AutoConfig.from_pretrained(args.hf_checkpoint)).__name__.lower()` as model_name. "
                    "Also, sometimes this will help alleviate the bug that transformers cannot find certain model."
                ),
            )
            parser.add_argument(
                "--rollout-function-path",
                type=str,
                default="slime.rollout.sglang_rollout.generate_rollout",
                help=(
                    "Path to the rollout generation function."
                    "You should use this model to create your own custom rollout function, "
                    "and then set this to the path of your custom rollout function. "
                    "The signature of the function should be "
                    "`def generate_rollout(args, rollout_id, *, evaluation=False) -> list[list[Sample]]`"
                    "and within the output sample, you should at least set `tokens`, `response_length`, `reward` "
                    "and `truncated`."
                ),
            )
            parser.add_argument(
                "--rollout-temperature",
                type=float,
                default=1.0,
                help="the temperature for the inference engine during rollout.",
            )
            parser.add_argument(
                "--rollout-top-p", type=float, default=1.0, help="the top-p for the inference engine during rollout."
            )
            parser.add_argument(
                "--rollout-top-k", type=int, default=-1, help="the top-k for the inference engine during rollout."
            )
            parser.add_argument(
                "--rollout-max-context-len",
                type=int,
                default=None,
                help=(
                    "The maximum context size for the inference engine during rollout."
                    "It should no exceed the `max_position_embeddinds` in Huggingface model's `config.json`"
                ),
            )
            parser.add_argument(
                "--rollout-max-prompt-len",
                type=int,
                default=None,
                help=(
                    "The maximum length of the prompt for the inference engine during rollout. "
                    "If set, we will filter out the long prompts during initialization of the global dataset. "
                    "This is not recommended if the dataset is large."
                ),
            )
            parser.add_argument(
                "--rollout-max-response-len",
                type=int,
                default=None,
                help=(
                    "The maximum length of the response for the inference engine during rollout. "
                    "It is basically `max_tokens` in sglang."
                ),
            )
            parser.add_argument(
                "--rollout-skip-special-tokens",
                action="store_true",
                default=False,
                help=(
                    "Whether to skip special tokens in the response during rollout. "
                    "This is useful when you want to use the response as a prompt for the next rollout."
                ),
            )
            parser.add_argument(
                "--rollout-stop",
                type=str,
                nargs="+",
                default=None,
                help=(
                    "The stop words for the inference engine during rollout. "
                    "It can be a list of strings or a single string. "
                    "It may be hard to pass special tokens in command line, in that case rollout_stop_token_ids can be used."
                ),
            )
            parser.add_argument(
                "--rollout-stop-token-ids",
                type=int,
                nargs="+",
                default=None,
                help=(
                    "The stop token ids for the inference engine during rollout. "
                    "It can be a list of integers or a single integer."
                ),
            )
            parser.add_argument(
                "--rollout-shuffle",
                action="store_true",
                default=False,
                help=("Whether to shuffle the prompts during rollout."),
            )
            parser.add_argument(
                "--rollout-seed",
                type=int,
                default=42,
                help=(
                    "The seed for the random number generator during rollout. "
                    "This is used to shuffle the prompts and also for the random sampling of the prompts."
                ),
            )

            # sampling
            parser.add_argument(
                "--over-sampling-batch-size",
                type=int,
                default=None,
                help=(
                    "This defines the granularity of the sampling batch in the rollout function. "
                    "When the number of available samples falls below the target, a sampling "
                    "operation of size over_sampling_batch_size will be triggered."
                    "Regardless of whether partial rollout is used or filters are applied, "
                    "the sampling granularity is always determined by this value. "
                    "If this value is None, rollout_batch_size will be used as the default over_sampling_batch_size."
                ),
            )
            parser.add_argument(
                "--dynamic-sampling-filter-path",
                type=str,
                default=None,
                help=(
                    "This is the filter function for dynamic sampling. "
                    "It should be able to judge whether the result of a prompt should be selected or not."
                    "We will do dynamic filter for sampling as in DAPO. e.g. not all correct or all wrong samples."
                    "You could use `slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std` as an example."
                ),
            )

            # partial rollout
            parser.add_argument(
                "--partial-rollout",
                action="store_true",
                default=False,
                help=(
                    "Whether to use partial rollout. "
                    "If set, the unfinished samples during dynamic sampling will be recycled back to data buffer. "
                    "This is useful for long responses."
                ),
            )
            parser.add_argument(
                "--mask-offpolicy-in-partial-rollout",
                action="store_true",
                default=False,
                help=(
                    "Whether to mask previous generation in partial rollout. "
                    "If set, only on-policy generated tokens will be used in training"
                ),
            )
            parser.add_argument(
                "--custom-generate-function-path",
                type=str,
                default=None,
                help=(
                    "Only substitue the `def generate(args, sample, sampling_params)` function within the example rollout function. "
                    "This should be useful if you need to implement some special rollout logic, e.g. multi-turn, function calling."
                ),
            )
            parser.add_argument(
                "--custom-rollout-log-function-path",
                type=str,
                default=None,
                help=(
                    "The custom function for logging rollout data. The signature of the functions is: "
                    "def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool. "
                    "The return value indicates whether to skip the default logging. "
                ),
            )
            parser.add_argument(
                "--custom-eval-rollout-log-function-path",
                type=str,
                default=None,
                help=(
                    "The custom function for logging eval rollout data. "
                    "def log_eval_rollout_data(rollout_id, args, data, extra_metrics) -> bool. "
                    "The return value indicates whether to skip the default logging. "
                ),
            )
            parser.add_argument(
                "--rollout-jsonl-dir",
                type=str,
                default=None,
                help=(
                    "Directory to save rollout JSONL logs. Passed to custom rollout log functions "
                    "(e.g. search_r1_rollout_log) that write JSONL. If unset, those functions may skip writing or use their own default."
                ),
            )

            parser.add_argument(
                "--buffer-filter-path",
                type=str,
                default=None,
                help=(
                    "Path to the buffer filter function. "
                    "It should be able to select the samples in the buffer. "
                    "The function should take list[list[Sample]] and return list[list[Sample]]."
                ),
            )
            # update weight
            parser.add_argument(
                "--update-weight-buffer-size",
                type=int,
                default=512 * 1024**2,
                help=(
                    "buffer size for update weight, in bytes. "
                    "This is used for updating weights by chunk and should be useful for MoE models."
                ),
            )
            parser.add_argument(
                "--update-weights-interval",
                type=int,
                default=1,
                help="Interval for updating the weights",
            )
            parser.add_argument(
                "--keep-old-actor",
                action="store_true",
                help="Whether to keep the rollout model on training process",
            )

            parser.add_argument(
                "--rollout-data-postprocess-path",
                type=str,
                default=None,
                help=(
                    "The called after we have all the rollout data including log_probs. "
                    "It may be helpful for updating loss mask."
                ),
            )
            parser.add_argument(
                "--rollout-external",
                action="store_true",
                default=False,
                help="Use external SGLang instances instead of launching them inside the framework.",
            )
            parser.add_argument(
                "--rollout-external-engine-addrs",
                type=str,
                default=None,
                nargs="+",
                help="Address and ports of the external engines.",
            )
            return parser

        def add_fault_tolerance_arguments(parser):
            parser.add_argument(
                "--use-fault-tolerance",
                action="store_true",
                default=False,
                help="Whether to enable the fault tolerance function during rollout.",
            )
            parser.add_argument(
                "--rollout-health-check-interval",
                type=float,
                default=30.0,
                help="Interval in seconds between rollout engine /health_generate checks during generate/eval.",
            )
            parser.add_argument(
                "--rollout-health-check-timeout",
                type=float,
                default=30.0,
                help="Timeout in seconds to wait for a rollout engine /health_generate response before killing it.",
            )
            parser.add_argument(
                "--rollout-health-check-first-wait",
                type=float,
                default=0,
                help="Initial grace period (in seconds) before starting health checks. This allows time for model compilation and initialization. Increase this value significantly when using deepgemm.",
            )
            return parser

        # data
        def add_data_arguments(parser):
            # dataset
            # TODO: maybe add an num_epoch and calculate the num_rollout from buffer
            parser.add_argument(
                "--num-rollout",
                type=int,
                default=None,
                help="Number of rollout steps. If not set, we will calculate the number of rollout steps from the dataset size.",
            )
            parser.add_argument(
                "--num-epoch",
                type=int,
                default=None,
                help=(
                    "Number of epochs for the training. "
                    "This is used to calculate the number of rollout steps from the dataset size. "
                    "If set, we will calculate the number of rollout steps as `num_rollout = num_epoch * dataset_size // rollout_batch_size`."
                    "If both `--num-epoch` and `--num-rollout` are set, `--num-epoch` will be ignored."
                ),
            )

            parser.add_argument(
                "--disable-rollout-global-dataset",
                action="store_false",
                dest="rollout_global_dataset",
                help=(
                    "Whether to use a global dataset for rollout. "
                    "If set, the rollout will use the `--prompt-data` as the prompt dataset, "
                    "and the prompts for rollout will be sampled from the dataset. "
                    "If not set, you need to manage the data by your self."
                ),
            )

            parser.add_argument(
                "--data-source-path",
                type=str,
                default="slime.rollout.data_source.RolloutDataSourceWithBuffer",
                help="The data source class for rollout data.",
            )
            parser.add_argument(
                "--prompt-data",
                type=str,
                default=None,
                help=(
                    "The path to the prompt data. "
                    "Currently we only support jsonl format, and each line should contains --input-key and --label-key, "
                    "which will be used as the prompt and the label respectively. "
                    "If you want to use a custom template, you can set --apply-chat-template to true, in that case, "
                    "the input should be the same structure as an openai message, e.g. [{'role': 'user', 'content': 'blabla'}]. "
                ),
            )
            parser.add_argument("--apply-chat-template", action="store_true", default=False)
            # Temporarily be JSON-serialized str, will be a real dict after using Omegaconf
            parser.add_argument("--apply-chat-template-kwargs", type=json.loads, default="{}")
            parser.add_argument("--input-key", type=str, default="input", help="JSON dataset key")
            parser.add_argument("--label-key", type=str, default=None, help="JSON dataset key")
            parser.add_argument(
                "--multimodal-keys",
                type=json.loads,
                default=None,
                help=(
                    'JSON string for multimodal data mapping media types to data keys. Example: \'{"image": "image_file"}\''
                ),
            )
            parser.add_argument("--metadata-key", type=str, default="metadata", help="JSON dataset key")
            parser.add_argument(
                "--tool-key",
                type=str,
                default="tools",
                help=(
                    "When need to add tools during apply_chat_template, you should provide the key for the tools in the prompt dataset."
                ),
            )

            parser.add_argument(
                "--start-rollout-id",
                type=int,
                default=None,
                help=(
                    "The starting rollout step, if not set, will try to load the step from --load when doing continue training, "
                    "otherwise will be set to 0, meaning training from start."
                ),
            )

            # batch sizes
            parser.add_argument(
                "--rollout-batch-size",
                type=int,
                required=True,
                help=(
                    "The number of prompts in each rollout step. "
                    "The total data returned should be rollout_batch_size * n_samples_per_prompt. "
                ),
            )
            parser.add_argument(
                "--n-samples-per-prompt", type=int, default=1, help="Number of responses for each prompt in generation"
            )

            # gbs of the training, note that the gbs is of sample, not of prompts,
            # so if you hope to train 1 step for each rollout, the global_bach_size should be set as
            # `rollout_batch_size * n_samples_per_prompt`.
            reset_arg(parser, "--global-batch-size", type=int, default=None)
            parser.add_argument(
                "--num-steps-per-rollout",
                type=int,
                default=None,
                help=(
                    "Number of steps per rollout, e.g. It is equivalent to setting gbs as "
                    "`rollout_batch_size * n_samples_per_prompt // num_steps_per_rollout`."
                ),
            )
            # mbs for the training, will be ignored if `use_dynamic_batch_size` is set.
            reset_arg(parser, "--micro-batch-size", type=int, default=1)
            parser.add_argument(
                "--balance-data",
                action="store_true",
                default=False,
                help=(
                    "Balance the number of tokens between data parallel ranks with `karmarkar_karp` for verl. "
                    "Note that this may allocate the different response of the same prompt into different training steps."
                ),
            )

            parser.add_argument(
                "--use-dynamic-batch-size",
                action="store_true",
                default=False,
                help=(
                    "Because the sample length varies, to maximize the GPU utilization, "
                    "we will use the dynamic batch size to adjust the micro batch size according to the maximum number of tokens each gpu can run. "
                    "For example, if we have 3 samples, with the length of 100, 200, and 300, and the max_tokens_per_gpu is 300, when enabling "
                    "dynamic batch size, slime will make 2 micro batches, i.e. [100, 200], [300]."
                ),
            )
            parser.add_argument(
                "--max-tokens-per-gpu",
                type=int,
                default=None,
                help=(
                    "The maximum number of tokens per GPU for dynamic batch size. "
                    "Note that when enabling context parallel (CP), the max tokens per gpu should be around "
                    "`max_response_len // cp_size` instead of `max_response_len`."
                ),
            )
            parser.add_argument(
                "--log-probs-max-tokens-per-gpu",
                type=int,
                default=None,
                help=(
                    "The maximum number of tokens per GPU for calculating log probs. "
                    "This is used to calculate the log probs of the responses during rollout, "
                    "and should be set to a larger value than `max_tokens_per_gpu` if you want better performance. "
                ),
            )
            return parser

        def add_eval_arguments(parser):
            parser.add_argument(
                "--eval-function-path",
                type=str,
                default=None,
                help=(
                    "Path to the eval generation function."
                    "If not set, we will use rollout_function_path as the default. "
                ),
            )

            # change the default value of eval_interval from Megatron to None
            reset_arg(parser, "--eval-interval", type=int, default=None)

            parser.add_argument(
                "--eval-prompt-data",
                type=str,
                default=None,
                nargs="+",
                help=(
                    "Path to the evaluation prompt data, "
                    "should first input the name of the eval dataset and then the path, e.g. "
                    "aime /path/to/aime.jsonl"
                ),
            )
            parser.add_argument(
                "--eval-config",
                type=str,
                default=None,
                help=(
                    "Path to an OmegaConf YAML/JSON file describing evaluation datasets. "
                    "When provided, this overrides --eval-prompt-data."
                ),
            )
            parser.add_argument(
                "--skip-eval-before-train",
                action="store_true",
                default=False,
                help="Whether to skip evaluation before training.",
            )

            # The following keys are used to override the rollout version during eval.
            parser.add_argument("--eval-input-key", type=str, default=None, help="JSON dataset key")
            parser.add_argument("--eval-label-key", type=str, default=None, help="JSON dataset key")
            parser.add_argument("--eval-tool-key", type=str, default=None, help="JSON dataset key")
            parser.add_argument(
                "--n-samples-per-eval-prompt",
                type=int,
                default=1,
                help="number of responses for each prompt in generation",
            )
            parser.add_argument("--eval-temperature", type=float, default=None)
            parser.add_argument("--eval-top-p", type=float, default=None)
            parser.add_argument("--eval-top-k", type=int, default=None)
            parser.add_argument("--eval-max-response-len", type=int, default=None)
            parser.add_argument("--eval-max-prompt-len", type=int, default=None)
            parser.add_argument("--eval-min-new-tokens", type=int, default=None)
            parser.add_argument("--eval-max-context-len", type=int, default=None)

            return parser

        def add_algo_arguments(parser):
            parser.add_argument(
                "--ref-load",
                type=str,
                default=None,
                help=(
                    "The checkpoint for reference model. "
                    "When --load is not set, this will be used as the initial checkpoint for training. "
                ),
            )
            parser.add_argument(
                "--ref-ckpt-step", type=int, default=None, help="The checkpoint step for reference model. "
            )
            reset_arg(parser, "--load", type=str, default=None)
            reset_arg(parser, "--save", type=str, default=None)
            reset_arg(parser, "--save-interval", type=int, default=None)
            reset_arg(parser, "--async-save", action="store_true")
            reset_arg(
                parser,
                "--no-save-optim",
                action="store_true",
                default=False,
                help=(
                    "If set, do not save the optimizer state when saving checkpoints. "
                    "This reduces checkpoint size but disables training resumption from the saved checkpoint."
                ),
            )
            parser.add_argument(
                "--save-hf",
                type=str,
                default=None,
                help=(
                    "Path to save the model in HuggingFace format when using Megatron backend. "
                    "The model will be saved to `save_hf.format(rollout_id)`. "
                ),
            )
            reset_arg(parser, "--seed", type=int, default=1234)
            reset_arg(parser, "--clip-grad", type=float, default=1.0)
            reset_arg(parser, "--calculate-per-token-loss", action="store_true")
            reset_arg(parser, "--lr", type=float, default=1e-6)

            parser.add_argument("--num-critic-only-steps", type=int, default=0, help="Number of critic only steps")
            parser.add_argument("--critic-load", type=str, default=None, help="The checkpoint for critic model.")
            parser.add_argument("--critic-save", type=str, default=None, help="The checkpoint for critic model.")
            parser.add_argument("--critic-lr", type=float, default=None, help="The lr for critic model")
            parser.add_argument(
                "--critic-lr-warmup-iters",
                type=int,
                default=0,
                help="number of iterations to linearly warmup for critic model.",
            )

            parser.add_argument("--eps-clip", type=float, default=0.2, help="PPO clip range")
            parser.add_argument("--eps-clip-high", type=float, default=None, help="PPO clip upper range")
            parser.add_argument(
                "--eps-clip-c",
                type=float,
                default=None,
                help="lower bound of the value for Dual-clip PPO from https://arxiv.org/pdf/1912.09729",
            )
            parser.add_argument("--value-clip", type=float, default=0.2, help="the clip for value loss")
            parser.add_argument(
                "--kl-coef",
                type=float,
                default=0.00,
                help="KL penalty coefficient for reward shaping. This is applied to the reward signal before advantage calculation.",
            )
            parser.add_argument(
                "--loss-type",
                type=str,
                choices=["policy_loss", "sft_loss", "custom_loss"],
                default="policy_loss",
                help=(
                    "Choose loss type, currently support ppo policy_loss or sft_loss, "
                    "if custom_loss is set, we will use the function path from `--custom-loss-function-path`."
                ),
            )
            parser.add_argument(
                "--custom-loss-function-path",
                type=str,
                default=None,
                help=(
                    "Path to the custom loss function, if the loss_type is `custom_loss`, "
                    "we will use this function to calculate the loss. "
                ),
            )
            parser.add_argument(
                "--kl-loss-type",
                type=str,
                choices=["k1", "k2", "k3", "low_var_kl"],
                default="k1",
                help="Choose KL loss type: kl, k2, k3, low_var_kl",
            )
            parser.add_argument(
                "--advantage-estimator",
                type=str,
                choices=[
                    "grpo",
                    "gspo",
                    "reinforce_plus_plus",
                    "reinforce_plus_plus_baseline",
                    "ppo",
                ],
                default="grpo",
                help=(
                    "Advantage estimator to use. With --use-opd, OPD is folded into the scalar reward "
                    "so advantage is computed from combined_reward = task_reward + opd_kl_coef * (-mean(reverse_kl))."
                ),
            )
            parser.add_argument(
                "--disable-compute-advantages-and-returns",
                action="store_false",
                dest="compute_advantages_and_returns",
                help=(
                    "Whether to disable computing advantages and returns. "
                    "If set, we will not compute the advantages and returns, "
                    "This is useful for sft or custom loss function."
                ),
            )
            parser.add_argument(
                "--use-kl-loss", action="store_true", default=False, help="whether to use KL loss from GRPO"
            )
            parser.add_argument(
                "--kl-loss-coef",
                type=float,
                default=0.0,
                help="KL penalty coefficient for the loss function. This is added to the final PPO loss.",
            )
            parser.add_argument(
                "--use-unbiased-kl",
                action="store_true",
                default=False,
                help="Whether to enable unbiased KL estimation.",
            )
            parser.add_argument(
                "--ref-update-interval",
                type=int,
                default=None,
                help="Interval (in rollout steps) to update ref model from actor. If None, ref model is not updated.",
            )
            parser.add_argument("--entropy-coef", type=float, default=0.0, help="Entropy loss coef")
            parser.add_argument(
                "--toolcall-pg-loss-weight",
                type=float,
                default=1.0,
                help=(
                    "Multiplier applied to the policy-gradient loss for tool-calling tokens. "
                    "E.g. 2.0 doubles the PG loss on tokens inside tool-call spans while leaving "
                    "all other tokens unchanged. Requires rollout data to include 'responses' so "
                    "that tool-call masks (opd_tool_call_masks) can be built. No-op when set to 1.0."
                ),
            )
            parser.add_argument("--gamma", type=float, default=1.0, help="PPO GAE gamma")
            parser.add_argument("--lambd", type=float, default=1.0, help="PPO GAE lambd")
            parser.add_argument("--normalize-advantages", action="store_true", default=False)
            parser.add_argument(
                "--disable-grpo-std-normalization",
                action="store_false",
                dest="grpo_std_normalization",
                help="from Dr.GRPO https://arxiv.org/pdf/2503.20783",
            )
            parser.add_argument(
                "--disable-rewards-normalization",
                action="store_false",
                dest="rewards_normalization",
                help="Disable rewards normalization",
            )
            parser.add_argument(
                "--use-rollout-entropy",
                action="store_true",
                default=False,
                help=(
                    "Whether to calculate the entropy when calculating the logprobs from actor and reference model. "
                    "This is useful for doing special loss mask."
                ),
            )
            parser.add_argument(
                "--get-mismatch-metrics",
                action="store_true",
                default=False,
                help="Whether to calculate the mismatch metrics.",
            )
            parser.add_argument(
                "--reset-optimizer-states",
                action="store_true",
                default=False,
                help=(
                    "Whether to reset optimizer states after each rollout. "
                    "If enabled, the optimizer's history will be cleared at the end of each rollout, which can sometimes help with training stability or fulfill specific experiment requirements."
                ),
            )
            parser.add_argument(
                "--use-rollout-logprobs",
                action="store_true",
                default=False,
                help=(
                    "Whether to use the rollout logprobs when calculating the importance sampling ratios. "
                    "If not set, we will use the logprobs from the actor model."
                ),
            )
            # Off-Policy Correction using Importance Sampling: https://fengyao.notion.site/off-policy-rl
            parser.add_argument(
                "--use-tis",
                action="store_true",
                default=False,
                help="Enable TIS from https://fengyao.notion.site/off-policy-rl for off-policy importance sampling.",
            )
            parser.add_argument(
                "--tis-clip",
                type=float,
                default=2.0,
                help="Clipping threshold C for importance sampling ratios to control variance.",
            )
            parser.add_argument(
                "--tis-clip-low",
                type=float,
                default=0,
                help="Lower bound clipping threshold C for importance sampling ratios to control variance.",
            )
            parser.add_argument(
                "--custom-tis-function-path",
                type=str,
                default=None,
                help="Path to the custom TIS/RS function (e.g., examples/train_infer_mismatch_helper/mis.py:compute_mis_weights_with_cp).",
            )
            parser.add_argument(
                "--custom-pg-loss-reducer-function-path",
                type=str,
                default=None,
                help="Path to a custom reducer function for pg_loss only. When set, pg_loss will use this custom reducer while other metrics (pg_clipfrac, ppo_kl, entropy_loss, etc.) still use the default sum_of_sample_mean. (e.g., examples/Dr.GRPO/custom_reducer.py:get_pg_loss_reducer).",
            )

            parser.add_argument(
                "--use-routing-replay",
                action="store_true",
                default=False,
                help="The routing replay technique from https://arxiv.org/abs/2507.18071",
            )
            parser.add_argument(
                "--use-rollout-routing-replay",
                action="store_true",
                default=False,
                help="The rollout routing replay technique from https://arxiv.org/abs/2510.11370",
            )
            parser.add_argument(
                "--enable-router-shift-metrics",
                action="store_true",
                default=False,
                help="Log full-batch RSPO-style MoE router shift diagnostics to W&B train metrics.",
            )
            parser.add_argument(
                "--router-shift-gamma-min",
                type=float,
                default=0.8,
                help="Gamma threshold for train/router_shift_clipfrac.",
            )
            parser.add_argument(
                "--use-opsm",
                action="store_true",
                default=False,
                help="Whether to enable Off-Policy Sequence Masking (OPSM).",
            )
            parser.add_argument(
                "--opsm-delta",
                type=float,
                default=1e-4,
                help="The threshold for Off-Policy Sequence Masking (OPSM).",
            )
            return parser

        def add_on_policy_distillation_arguments(parser):
            """Add on-policy distillation (OPD) related arguments.

            OPD is folded into the scalar reward: combined_reward = task_reward + opd_kl_coef * (-mean(reverse_kl)).
            Advantage is computed only from this combined reward (no separate KL penalty on advantages).
            """
            parser.add_argument(
                "--use-opd",
                action="store_true",
                default=False,
                help="Enable on-policy distillation (OPD). Must specify --opd-type when enabled.",
            )
            parser.add_argument(
                "--opd-type",
                type=str,
                choices=["sglang", "megatron"],
                default=None,
                help=(
                    "Type of on-policy distillation. "
                    "'sglang': Teacher log-probs are obtained from external SGLang server during rollout. "
                    "'megatron': Teacher model is loaded via --opd-teacher-load and forwarded during training."
                ),
            )
            parser.add_argument(
                "--opd-kl-coef",
                type=float,
                default=1.0,
                help="On-policy distillation KL penalty coefficient. Default is 1.0.",
            )
            parser.add_argument(
                "--opd-kl-type",
                type=str,
                choices=["reverse", "forward"],
                default="reverse",
                dest="opd_kl_type",
                help=(
                    "KL divergence direction for OPD: "
                    "'reverse' (default) minimises KL(student||teacher) folded into advantages; "
                    "'forward' minimises KL(teacher_topk||student_topk) as a training loss term "
                    "using teacher top-k distributions (see --opd-forward-kl-top-k)."
                ),
            )
            parser.add_argument(
                "--opd-forward-kl-top-k",
                type=int,
                default=10,
                dest="opd_forward_kl_top_k",
                help=(
                    "Number of teacher top-k tokens requested from the teacher server for forward KL. "
                    "Forward-KL training uses only the top-10 teacher tokens; this value must be >= 10. "
                    "Only used when --opd-kl-type=forward. Default is 10."
                ),
            )
            parser.add_argument(
                "--opd-forward-kl-log-ratio-clip",
                type=float,
                default=3.0,
                dest="opd_forward_kl_log_ratio_clip",
                help=(
                    "Upper clipping threshold c for forward-KL per-term log-ratio: "
                    "min(log p_teacher - log p_student, c). "
                    "Only clips the log-ratio term; teacher probability weights are unchanged. "
                    "Only used when --opd-kl-type=forward. Default is 3.0."
                ),
            )
            parser.add_argument(
                "--opd-reverse-kl-clip",
                type=float,
                default=0.0,
                dest="opd_reverse_kl_clip",
                help=(
                    "Symmetric clipping threshold c for reverse-KL per-token term: "
                    "clamp(student_logp - teacher_logp, -c, +c). "
                    "Set to 0 to disable clipping. "
                    "Only used when --opd-kl-type=reverse. Default is 0.0 (disabled)."
                ),
            )
            parser.add_argument(
                "--opd-mode",
                type=str,
                choices=["naive", "split_alpha"],
                default="naive",
                help=(
                    "Which OPD objective is used for optimization: "
                    "'naive' keeps the original OPD, "
                    "'split_alpha' uses assistant-only tool/non-tool split with fixed alpha."
                ),
            )
            parser.add_argument(
                "--opd-tool-kl-alpha",
                type=float,
                default=0.5,
                help=(
                    "Fixed interpolation weight for OPD reverse-KL over assistant tokens: "
                    "opd = alpha_tool * mean(tool_tokens) + alpha_answer * mean(answer_tokens) + "
                    "(1 - alpha_tool - alpha_answer) * mean(other_non_tool_tokens)."
                ),
            )
            parser.add_argument(
                "--opd-answer-kl-alpha",
                type=float,
                default=0.0,
                help=(
                    "Weight for OPD reverse-KL on <answer>...</answer> tokens in split_alpha mode. "
                    "Only used when --opd-use-answer-kl is set; otherwise answer tokens are merged into non-tool."
                ),
            )
            parser.add_argument(
                "--opd-split-alpha-top-p",
                type=float,
                default=1.0,
                help=(
                    "Top-p token filtering ratio for split_alpha OPD group means (tool/non-tool). "
                    "1.0 keeps all tokens; lower values keep only tokens with largest |reverse-KL| in each group."
                ),
            )
            parser.add_argument(
                "--opd-entropy-top-p",
                type=float,
                default=1.0,
                help=(
                    "Top-p token filtering ratio by student entropy. "
                    "Only tokens with the highest student entropy (most uncertain) are kept for OPD optimization. "
                    "Applied globally across all assistant tokens after split_alpha weighting. "
                    "1.0 = disable (keep all tokens); 0.2 = keep only the top 20%% highest-entropy tokens."
                ),
            )
            parser.add_argument(
                "--opd-use-answer-kl",
                action="store_true",
                default=False,
                dest="opd_use_answer_kl",
                help=(
                    "When set, treat <answer>...</answer> tokens as a separate OPD KL term (3-way: tool / answer / non-tool). "
                    "When unset (default), answer tokens are merged into non-tool (2-way: tool / non-tool)."
                ),
            )
            parser.add_argument(
                "--opd-alpha-pos",
                type=float,
                default=None,
                help=(
                    "Outcome-aware OPD coefficient for positive samples. "
                    "When set together with --opd-alpha-neg, per-sample OPD weight is "
                    "alpha = alpha_pos * y + alpha_neg * (1-y), where y is clipped outcome reward in [0,1]."
                ),
            )
            parser.add_argument(
                "--opd-alpha-neg",
                type=float,
                default=None,
                help=(
                    "Outcome-aware OPD coefficient for negative samples. "
                    "Requires --opd-alpha-pos to be set."
                ),
            )
            parser.add_argument(
                "--opd-teacher-load",
                type=str,
                default=None,
                help=(
                    "The checkpoint for OPD teacher model. Required when --opd-type=megatron. "
                    "The teacher model should have the same architecture as policy/ref model."
                ),
            )
            parser.add_argument(
                "--opd-teacher-ckpt-step", type=int, default=None, help="The checkpoint step for OPD teacher model."
            )
            parser.add_argument(
                "--opd-teacher-use-reference-ground-truth",
                action=argparse.BooleanOptionalAction,
                default=False,
                help=(
                    "Whether to expose reference ground-truth answer text to the OPD teacher input "
                    "(sglang custom reward path)."
                ),
            )
            parser.add_argument(
                "--opd-teacher-reference-gt-field",
                type=str,
                default="ground_truth",
                help=(
                    "Field name in sample.label used to extract teacher reference answer text when "
                    "--opd-teacher-use-reference-ground-truth is enabled."
                ),
            )
            parser.add_argument(
                "--search-r1-use-hint",
                action="store_true",
                default=False,
                help=(
                    "If set, append dataset 'hint' (sample.metadata['hint']) to the prompt in Search-R1 generate "
                    "(e.g. generate_with_search_qwen3). Use for teacher eval when prompts include hints; leave unset for normal rollout."
                ),
            )
            parser.add_argument(
                "--search-r1-inject-source-docs",
                action="store_true",
                default=False,
                help=(
                    "If set, inject source docs text into Search-R1 OPD teacher input when available "
                    "(used by examples/search-r1/search_r1_opd.py)."
                ),
            )
            parser.add_argument(
                "--search-r1-hop-chain-steps",
                type=int,
                default=0,
                dest="search_r1_hop_chain_steps",
                help=(
                    "Append the first N entries of hop_chain to the last user message in search_agent.generate. "
                    "0 = off; 1 = first step only; 2 = first two steps; etc. "
                    "hop_chain comes from sample.metadata (JSONL extra_info.hop_chain)."
                ),
            )
            parser.add_argument(
                "--search-r1-hop-chain-step-variants",
                type=str,
                default="",
                dest="search_r1_hop_chain_step_variants",
                help=(
                    "Comma-separated hop_chain step variants applied within the same prompt group "
                    "(round-robin by sample index inside n_samples_per_prompt). "
                    "Example: '2,0' runs both 2-hop and 0-hop prompts together in one group for reward-based optimization. "
                    "If empty, falls back to --search-r1-hop-chain-steps."
                ),
            )
            parser.add_argument(
                "--opd-zero-positive-advantage",
                action="store_true",
                default=False,
                help=(
                    "Zero OPD KL penalty for positive/success samples while keeping GRPO advantage unchanged."
                ),
            )
            parser.add_argument(
                "--opd-outcome-selective-kl",
                action="store_true",
                default=False,
                help=(
                    "Apply outcome-aware sign filtering to OPD KL: keep KL<0 tokens for positive samples and "
                    "KL>0 tokens for negative samples."
                ),
            )
            parser.add_argument(
                "--opd-advantage-group-normalization",
                action="store_true",
                default=False,
                dest="opd_advantage_group_normalization",
                help=(
                    "Mean-center OPD advantage within each prompt group (samples sharing one prompt). "
                    "Only effective when n_samples_per_prompt > 1."
                ),
            )
            parser.add_argument(
                "--self-imitation-adv-on-success",
                action=argparse.BooleanOptionalAction,
                default=False,
                dest="self_imitation_adv_on_success",
                help=(
                    "If set, successful samples (outcome/raw reward == 1) overwrite OPD penalty with "
                    "-success_self_imitation_adv_value * base_mask. "
                    "Use value=0 to zero OPD on success; use value>0 for positive self-imitation-style bonus."
                ),
            )
            parser.add_argument(
                "--success-self-imitation-adv-value",
                type=float,
                default=0.0,
                help=(
                    "Per-token magnitude used when --self-imitation-adv-on-success is enabled. "
                    "Successful samples apply reverse_kl_for_penalty = -value * base_mask."
                ),
            )
            parser.add_argument(
                "--self-sft-on-success",
                action=argparse.BooleanOptionalAction,
                default=False,
                dest="self_sft_on_success",
                help=(
                    "Add an auxiliary self-SFT loss on successful samples (outcome/raw reward == 1) "
                    "using sampled student tokens."
                ),
            )
            parser.add_argument(
                "--success-self-sft-weight",
                type=float,
                default=1.0,
                help="Weight for auxiliary self-SFT loss on successful samples.",
            )
            parser.add_argument(
                "--self-sft-success-tool-only",
                action=argparse.BooleanOptionalAction,
                default=False,
                dest="self_sft_success_tool_only",
                help=(
                    "If set, self-SFT on successful samples only uses tool-calling tokens "
                    "(intersection of success mask, loss mask, and opd_tool_call_masks)."
                ),
            )
            return parser

        def add_router_arguments(parser):
            parser.add_argument(
                "--use-slime-router",
                action="store_true",
                default=False,
                help="Whether to use SlimeRouter for text-based routing instead of SGLang token-based routing",
            )
            parser.add_argument(
                "--slime-router-middleware-paths",
                type=str,
                nargs="+",
                default="",
            )
            parser.add_argument(
                "--slime-router-timeout",
                type=float,
                default=None,
                help="Timeout for SlimeRouter HTTP requests in seconds.",
            )
            parser.add_argument(
                "--slime-router-max-connections",
                type=int,
                default=None,
                help="Max connections for SlimeRouter HTTP client.",
            )
            parser.add_argument(
                "--slime-router-health-check-failure-threshold",
                type=int,
                default=3,
                help="Number of consecutive failures before marking a worker as unhealthy.",
            )
            RouterArgs.add_cli_args(parser, use_router_prefix=True, exclude_host_port=True)
            return parser

        # wandb
        def add_wandb_arguments(parser):
            # wandb parameters
            parser.add_argument("--use-wandb", action="store_true", default=False)
            parser.add_argument(
                "--wandb-mode",
                type=str,
                default=None,
                choices=["online", "offline", "disabled"],
                help="W&B mode: online (default), offline (local only), or disabled. Overrides WANDB_MODE env var.",
            )
            parser.add_argument(
                "--wandb-dir",
                type=str,
                default=None,
                help="Directory to store wandb logs. Default is ./wandb in current directory.",
            )
            parser.add_argument("--wandb-key", type=str, default=None)
            parser.add_argument("--wandb-host", type=str, default=None)
            parser.add_argument("--wandb-team", type=str, default=None)
            parser.add_argument("--wandb-group", type=str, default=None)
            reset_arg(parser, "--wandb-project", type=str, default=None)
            parser.add_argument(
                "--disable-wandb-random-suffix",
                action="store_false",
                dest="wandb_random_suffix",
                default=True,
                help=(
                    "Whether to add a random suffix to the wandb run name. "
                    "By default, we will add a random 6 length string with characters to the run name."
                ),
            )
            parser.add_argument(
                "--wandb-always-use-train-step",
                action="store_true",
                default=False,
                help=(
                    "Whether to always use train step as the step metric in wandb. "
                    "If set, we will always use the train steps for wandb logging, "
                    "otherwise, will use rollout step for most info other than train/*. "
                ),
            )
            parser.add_argument(
                "--log-multi-turn",
                action="store_true",
                default=False,
                help="Whether to log information for multi-turn rollout.",
            )
            parser.add_argument(
                "--log-passrate",
                action="store_true",
                default=False,
                help="Whether to turn on passrate logging, which will log the pass@n of the responses in the rollout.",
            )
            parser.add_argument(
                "--log-reward-category",
                type=str,
                default=None,
                help=(
                    "Log statistics of the category of reward, such as why the reward function considers it as failed. "
                    "Specify the key in the reward dict using this argument.",
                ),
            )
            parser.add_argument(
                "--log-correct-samples",
                action="store_true",
                default=False,
                help="Whether to turn on passrate logging, which will log the pass@n of the responses in the rollout.",
            )
            parser.add_argument("--wandb-run-id", type=str, default=None)
            return parser

        # tensorboard
        def add_tensorboard_arguments(parser):
            # tb_project_name, tb_experiment_name
            parser.add_argument("--use-tensorboard", action="store_true", default=False)
            parser.add_argument(
                "--tb-project-name",
                type=str,
                default=None,
                help="Directory to store tensorboard logs. Default is  os.environ.get('TENSORBOARD_DIR') directory.",
            )
            parser.add_argument("--tb-experiment-name", type=str, default=None)

            return parser

        # debug
        def add_debug_arguments(parser):
            parser.add_argument(
                "--save-debug-rollout-data",
                type=str,
                default=None,
                help=(
                    "Save the rollout data to this path for debugging. "
                    "The file will be saved to `save_debug_rollout_data.format(rollout_id)`."
                ),
            )
            parser.add_argument(
                "--load-debug-rollout-data",
                type=str,
                default=None,
                help=(
                    "Load the rollout data from this path for debugging. "
                    "The file will be loaded from `load_debug_rollout_data.format(rollout_id)`. "
                    "When this is enabled, slime will not instantiate sglang servers."
                ),
            )
            parser.add_argument(
                "--load-debug-rollout-data-subsample",
                type=float,
                default=None,
                help="Subsample a portion of the debug rollout data for faster debugging.",
            )
            parser.add_argument(
                "--debug-rollout-only",
                action="store_true",
                default=False,
                help=(
                    "Whether to only run the rollout generation without training. "
                    "This is useful for debugging the rollout generation function."
                ),
            )
            parser.add_argument(
                "--debug-train-only",
                action="store_true",
                default=False,
                help=(
                    "Whether to only run the training without sglang servers. "
                    "This is useful for debugging the rollout generation function."
                ),
            )
            parser.add_argument(
                "--save-debug-train-data",
                type=str,
                default=None,
                help=(
                    "Save the train data to this path for debugging. "
                    "The file will be saved to `save_debug_train_data.format(rollout_id)`."
                ),
            )
            parser.add_argument(
                "--dump-details",
                type=str,
                default=None,
                help=("Dump all details of training for post-hoc analysis and visualization."),
            )
            # use together with --record-memory-history and --memory-snapshot-path (defined in Megatron)
            parser.add_argument(
                "--memory-snapshot-dir",
                type=str,
                default=".",
            )
            parser.add_argument(
                "--memory-snapshot-num-steps",
                type=int,
                default=None,
            )
            parser.add_argument(
                "--profile-target",
                type=str,
                choices=["train_overall", "train_actor", "train_log_probs"],
                default=["train_overall"],
                nargs="+",
            )
            parser.add_argument(
                "--memory-recorder",
                type=str,
                choices=["torch", "memray"],
                default="torch",
            )
            parser.add_argument("--check-weight-update-equal", action="store_true")
            return parser

        def add_network_arguments(parser):
            parser.add_argument("--http-proxy", type=str, default=None)
            parser.add_argument("--use-distributed-post", action="store_true", default=False)
            return parser

        def add_reward_model_arguments(parser):
            parser.add_argument(
                "--rm-type",
                type=str,
                default=None,
                help="Type of the reward model",
            )
            parser.add_argument(
                "--reward-key",
                type=str,
                default=None,
                help=(
                    "Some reward model may return a dict instead of a value, "
                    "this is the key to extract the reward value from the dict. "
                ),
            )
            parser.add_argument(
                "--eval-reward-key",
                type=str,
                default=None,
                help="The eval variant for --reward-key",
            )
            parser.add_argument(
                "--group-rm", action="store_true", default=False, help="Whether to do rm on a whole group."
            )
            parser.add_argument(
                "--rm-url",
                type=str,
                default=None,
                help="URL for the reward model service for --rm-type remote_rm, e.g. http://localhost:8000",
            )
            parser.add_argument(
                "--custom-rm-path",
                type=str,
                default=None,
                help=(
                    "Path to the custom reward model function. "
                    "If set, we will use this function to calculate the reward instead of the default one. "
                    "The function should have the signature `def custom_rm(args, sample) -> float`."
                ),
            )
            parser.add_argument(
                "--custom-reward-post-process-path",
                type=str,
                default=None,
                help=(
                    "Path to the custom function that will post process reward, by default it will be the normalization for grpo. "
                ),
            )
            parser.add_argument(
                "--custom-convert-samples-to-train-data-path",
                type=str,
                default=None,
                help=(
                    "Path to a custom function that converts samples to training data. "
                    "If set, this function will replace the default _convert_samples_to_train_data. "
                    "The function should have the signature `def convert_samples_to_train_data(args, samples) -> dict`."
                ),
            )
            parser.add_argument(
                "--search-r1-outcome-reward-coef",
                type=float,
                default=1.0,
                help=(
                    "Scaling coefficient for Search-R1 outcome-based task reward (EM). "
                    "Set to 0.0 to disable outcome reward when using OPD."
                ),
            )
            parser.add_argument(
                "--search-r1-format-score",
                type=float,
                default=0.2,
                help=(
                    "Format reward score for Search-R1 style tasks. "
                    "Controls the additional reward given for well-formatted answers "
                    "(e.g., correct <answer> tags or search reasoning). "
                    "Set to 0.0 to disable format-based reward while keeping outcome reward."
                ),
            )
            parser.add_argument(
                "--search-r1-success-tool-bonus-per-turn",
                type=float,
                default=0.0,
                help=(
                    "Small additional bonus per tool turn, only when Search-R1 outcome reward is 1.0. "
                    "Use with --search-r1-success-tool-bonus-cap to avoid over-encouraging long trajectories."
                ),
            )
            parser.add_argument(
                "--search-r1-success-tool-bonus-cap",
                type=int,
                default=3,
                help=(
                    "Maximum number of tool turns counted in success-only tool bonus. "
                    "Set <=0 to disable cap."
                ),
            )
            parser.add_argument(
                "--search-r1-reward-div-by-tool-calls",
                action="store_true",
                default=False,
                help=(
                    "If set, scale Search-R1 reward by 1 / max(1, num_tool_calls). "
                    "Encourages trajectories with fewer tool calls to have higher effective reward."
                ),
            )
            parser.add_argument(
                "--search-r1-zero-advantage-return-zero",
                action=argparse.BooleanOptionalAction,
                default=True,
                help=(
                    "If True (default), zero_advantage samples get reward 0.0. "
                    "Use --no-search-r1-zero-advantage-return-zero to compute reward normally for them."
                ),
            )
            parser.add_argument(
                "--search-r1-normalize-combined-reward",
                action="store_true",
                default=True,
                help=(
                    "If set, normalize combined_reward (outcome + format) per batch with z-score "
                    "(mean 0, std 1) in Search-R1 OPD post_process_rewards. Helps stabilize training."
                ),
            )
            parser.add_argument(
                "--search-r1-max-turns",
                type=int,
                default=None,
                help=(
                    "Max tool-calling turns for Search-R1 style rollouts (e.g. generate_with_search_qwen3). "
                    "If unset, the generator's built-in default (SEARCH_R1_CONFIGS['max_turns']) is used."
                ),
            )
            parser.add_argument(
                "--search-r1-per-step-timeout-secs",
                type=float,
                default=0.0,
                help=(
                    "Per-step timeout in seconds for each LLM generation call and each tool call "
                    "in Search-R1 rollouts. If a step exceeds this limit, the trajectory is marked "
                    "as forced_truncate (zero advantage) and generation stops. "
                    "0 (default) disables the timeout."
                ),
            )
            parser.add_argument(
                "--search-r1-use-turn-reward",
                action="store_true",
                default=False,
                help=(
                    "Enable turn-level reward for multi-turn Search-R1 trajectories. "
                    "For each turn k, computes delta_V_k = V(S_{k+1}) - V(S_k) where V(S) is the "
                    "teacher model's mean log-prob of the gold answer given prefix S "
                    "(scored through --rm-url endpoint(s)). "
                    "Per-turn advantage uses continuous delta_V and is scaled by "
                    "--search-r1-turn-reward-alpha. "
                    "Optionally normalized across turns (per-sample or group-level) by "
                    "--search-r1-turn-adv-normalization. "
                    "Per-token advantages vary by turn instead of being uniform across the sequence."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-reward-alpha",
                type=float,
                default=1.0,
                help=(
                    "Scale factor for continuous turn reward. "
                    "Per-turn advantage is delta_V_k * alpha."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-reward-epsilon",
                type=float,
                default=0.0,
                help=(
                    "Reserved compatibility flag for legacy scripts. "
                    "No effect in the current turn-advantage pipeline."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-normalization",
                type=str,
                choices=["none", "mean", "zscore", "group_mean"],
                default="none",
                help=(
                    "Optional normalization for turn-level advantages "
                    "before broadcasting to tokens: "
                    "'none' keeps raw turn advantages; "
                    "'mean' subtracts per-sample turn mean; "
                    "'zscore' subtracts mean and divides by per-sample turn std; "
                    "'group_mean' subtracts group (same prompt) mean at each turn index. "
                    "Applied after --search-r1-turn-adv-remaining-space (if enabled) "
                    "and before token-level broadcast."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-remaining-space",
                action="store_true",
                default=False,
                help=(
                    "Apply remaining-space normalization as the first step of turn advantage "
                    "computation: delta_V_k_adj = delta_V_k / (-V(s_k) + epsilon). "
                    "-V(s_k) is the headroom to the log-prob ceiling (0), so the adjusted "
                    "value measures the fraction of remaining space consumed by this turn. "
                    "This prevents systematic underweighting of later turns whose absolute "
                    "delta_V is small only because V is already high. "
                    "Epsilon is set by --search-r1-turn-adv-remaining-space-epsilon. "
                    "Runs before --search-r1-turn-adv-normalization."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-remaining-space-epsilon",
                type=float,
                default=0.1,
                help=(
                    "Epsilon added to the remaining headroom -V(s_k) when "
                    "--search-r1-turn-adv-remaining-space is enabled. "
                    "Prevents division by zero when V(s_k) is already near 0 (the ceiling). "
                    "Defaults to 0.1."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-remaining-space-mode",
                type=str,
                choices=["linear", "log_ratio"],
                default="linear",
                help=(
                    "Computation mode when --search-r1-turn-adv-remaining-space is enabled. "
                    "'linear': delta_V_k_adj = delta_V_k / (-V(s_k) + epsilon). "
                    "'log_ratio': delta_V_k_adj = log(-V(s_k)+epsilon) - log(-V(s_{k+1})+epsilon). "
                    "log_ratio telescopes over turns and preserves final-value ordering under "
                    "the no-extra-transform setting."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-remaining-space-late-turn-boost",
                type=float,
                default=0.0,
                help=(
                    "Optional extra multiplicative boost for later turns when "
                    "--search-r1-turn-adv-remaining-space is enabled. "
                    "After remaining-space normalization, applies "
                    "delta_V_k_adj *= (1 + beta * k/(T-1)) where k is 0-based tool-turn index "
                    "and T is number of tool turns. beta>0 emphasizes later turns; beta=0 disables."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-post-group-norm",
                action="store_true",
                default=False,
                help=(
                    "After turn-level scaling, subtract one token-weighted group mean from all turns "
                    "in the same prompt group. The mean is computed in token space over tool turns "
                    "across all rollouts in the group (centering only; no std scaling). "
                    "Requires samples to have group_index set."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-reward-gt-field",
                type=str,
                default="ground_truth",
                help=(
                    "Label field used to extract the gold answer text for turn-level V(S_k) scoring. "
                    "Defaults to 'ground_truth' (same as --opd-teacher-reference-gt-field)."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-clip",
                type=float,
                default=0.0,
                help=(
                    "Clip threshold C applied to δ^{adj} after remaining-space normalization "
                    "and before per-sample/group normalization: δ^{adj} = clip(δ^{adj}, -C, C). "
                    "Prevents extreme values when V(s_t) is close to 0 and then drops sharply. "
                    "0.0 (default) disables clipping. Recommended range: 3.0 ~ 5.0."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-last-delta-r-final",
                action="store_true",
                default=False,
                help=(
                    "Use R_final - V(s_T) as the delta for the last tool-calling turn "
                    "instead of V(s_{T+1}) - V(s_T). "
                    "R_final is the binary outcome reward {0, 1}; V(s_T) is the teacher value "
                    "after the last tool call. This computes the TD error at the "
                    "trajectory boundary, measuring how far the model's last-turn prediction "
                    "was from the actual outcome."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-value-scale",
                action="store_true",
                default=False,
                help=(
                    "Weight outcome-based advantage by turn value function V(s_{t+1}) directly, "
                    "instead of turn advantage (δV = V(s_{t+1}) − V(s_t)). "
                    "For each tool-calling turn k: A_{g,k} = A_g * w_k where "
                    "w_k = exp(α·A_g·V(s_{k+1})) / mean_k(exp(α·A_g·V(s_{k+1}))). "
                    "Positive samples: turns that RESULT in high-value states get more credit. "
                    "Negative samples: turns resulting in low-value states get more blame. "
                    "Mean-preserving: mean_k(A_{g,k}) = A_g. "
                    "Does not depend on delta_V — skips remaining-space, clip, and normalization. "
                    "α is set by --search-r1-turn-adv-value-scale-alpha."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-value-scale-alpha",
                type=float,
                default=1.0,
                help=(
                    "Temperature α for --search-r1-turn-adv-value-scale softmax weighting. "
                    "Controls concentration: large α → weights concentrate on highest/lowest V turns. "
                    "Can be overridden per sign via --search-r1-turn-adv-value-scale-alpha-pos/-neg."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-value-scale-alpha-pos",
                type=float,
                default=None,
                help=(
                    "Optional positive-sample override for value-scale temperature α. "
                    "Used when rollout-level advantage A_g > 0. "
                    "If unset, falls back to --search-r1-turn-adv-value-scale-alpha."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-value-scale-alpha-neg",
                type=float,
                default=None,
                help=(
                    "Optional negative-sample override for value-scale temperature α. "
                    "Used when rollout-level advantage A_g < 0. "
                    "If unset, falls back to --search-r1-turn-adv-value-scale-alpha."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-value-scale-top-ratio",
                type=float,
                default=1.0,
                help=(
                    "Fraction of tool-calling turns kept when value-scale is enabled. "
                    "Valid range: [0, 1]. 1.0 keeps all tool turns (default). "
                    "When this value is < 1.0, keeps a minimum of 2 turns when available. "
                    "For A_g > 0, keeps turns with highest V(s_{k+1}); for A_g < 0, "
                    "keeps turns with lowest V(s_{k+1}). Non-kept tool turns receive 0 advantage. "
                    "The final answer-only turn is still optimized with A_g."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-top-ratio",
                type=float,
                default=1.0,
                help=(
                    "Fraction of tool-calling turns kept (non-value-scale path). "
                    "Selection is applied per rollout after remaining-space/normalization on turn scores. "
                    "Valid range: [0, 1]. 1.0 keeps all turns (default). "
                    "When this value is < 1.0, keeps a minimum of 2 turns when available. "
                    "When rollout-level advantage A_g > 0, keeps highest-score turns; "
                    "when A_g < 0, keeps lowest-score turns. "
                    "Used by --search-r1-turn-adv-mode to select turns for masking/reweighting "
                    "or to sparsify turn_advantages."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-clip-neg-for-positive",
                action="store_true",
                default=False,
                help=(
                    "In turn_advantages mode, zero out negative turn advantages (delta_V < 0) "
                    "for samples with positive outcome reward (outcome=1). "
                    "Prevents penalizing individual tool turns in ultimately successful trajectories."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-mode",
                type=str,
                choices=["mask", "value_reweight", "turn_advantages"],
                default="mask",
                help=(
                    "How turn-value signals are applied to outcome-based advantages. "
                    "'mask': non-kept turns (from --search-r1-turn-adv-top-ratio) are masked out from PG loss "
                    "at advantage stage. "
                    "'value_reweight': keep outcome/GRPO advantage path, and multiply per-token advantages by "
                    "value-derived turn weights (optionally sparse-selected by top-ratio). "
                    "'turn_advantages': use turn-level per-token advantages produced from delta_V pipeline "
                    "(remaining-space/normalization/projection/top-ratio) in place of uniform GRPO token advantages "
                    "for multi-turn samples. "
                    "Only 'mask' and 'value_reweight' keep the outcome/GRPO path as the primary token-level signal."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-answer-tail-mode",
                type=str,
                choices=["none", "group_norm", "group_mean", "raw"],
                default="none",
                help=(
                    "How to assign turn-level advantages to the final answer-only tail in "
                    "--search-r1-turn-adv-mode=turn_advantages. "
                    "'none' (default): keep answer-tail turn_advantages at 0. "
                    "'group_norm': use teacher value after final answer turn V(s_{n+1}) and apply "
                    "prompt-group normalization (z-score) across rollouts sharing one prompt, then "
                    "broadcast the normalized scalar to all final answer-tail tokens. "
                    "'group_mean': use teacher value V(s_{n+1}) and apply prompt-group mean-centering "
                    "(V - group_mean, no std divide), then broadcast to all final answer-tail tokens. "
                    "'raw': use raw teacher value V(s_{n+1}) directly (no group norm), "
                    "then broadcast scale * V(s_{n+1}) to all final answer-tail tokens."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-answer-tail-scale",
                type=float,
                default=1.0,
                help=(
                    "Scale factor for --search-r1-turn-adv-answer-tail-mode in turn_advantages path. "
                    "group_norm mode: scale * zscore(V(s_{n+1})) within prompt group. "
                    "group_mean mode: scale * (V(s_{n+1}) - group_mean). "
                    "raw mode: scale * V(s_{n+1}) directly."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-k",
                type=int,
                default=1,
                help=(
                    "Look-ahead horizon k for multi-step turn advantage aggregation. "
                    "A_t = sum_{i=0}^{min(k-1, T-1-t)} beta^i * delta_V(t+i), "
                    "where delta_V(t+i) is the (remaining-space-normalized) one-step value change. "
                    "k=1 (default) recovers the original single-step delta_V behaviour. "
                    "beta is set by --search-r1-turn-adv-beta."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-beta",
                type=float,
                default=1.0,
                help=(
                    "Per-step discount factor beta in [0, 1] for --search-r1-turn-adv-k > 1. "
                    "A_t = sum_{i=0}^{k-1} beta^i * delta_V(t+i). "
                    "beta=1.0 (default) gives equal weight to all k steps (pure telescoping sum). "
                    "beta<1 down-weights later steps, matching a decaying credit-assignment prior. "
                    "Has no effect when --search-r1-turn-adv-k=1."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-k-normalize",
                action="store_true",
                default=False,
                help=(
                    "Divide the K-step aggregated turn advantage by sum_{i=0}^{k-1} beta^i, "
                    "i.e., (1 - beta^k) / (1 - beta) (or k when beta=1). This keeps the "
                    "magnitude of A_t comparable across different K so that increasing K "
                    "captures only look-ahead information rather than numerical inflation. "
                    "Applied uniformly to both real delta_V terms and terminal-fill terms. "
                    "Has no effect when --search-r1-turn-adv-k=1."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-k-terminal-outcome",
                action="store_true",
                default=False,
                help=(
                    "When --search-r1-turn-adv-k > 1, fill out-of-boundary steps in the k-step "
                    "look-ahead window with the GRPO group-normalized outcome advantage A_g "
                    "instead of truncating. "
                    "A_t = sum_{i<T-t} beta^i*delta_V(t+i) + sum_{i>=T-t} beta^i*(scale*A_g). "
                    "Gives the last few turns a strong positive signal on success and a strong "
                    "negative signal on failure, proportional to terminal_scale. "
                    "Scale is set by --search-r1-turn-adv-k-terminal-scale."
                ),
            )
            parser.add_argument(
                "--search-r1-turn-adv-k-terminal-scale",
                type=float,
                default=1.0,
                help=(
                    "Scale factor for the terminal outcome fill in "
                    "--search-r1-turn-adv-k-terminal-outcome. "
                    "Out-of-boundary steps are filled with terminal_scale * A_g, "
                    "where A_g is the GRPO group-normalized advantage. "
                    "Has no effect when --search-r1-turn-adv-k-terminal-outcome is disabled."
                ),
            )
            return parser

        def add_rollout_buffer_arguments(parser):
            parser.add_argument(
                "--rollout-buffer-url",
                type=str,
                default=None,
                help="URL for the rollout buffer",
            )

            parser.add_argument(
                "--fetch-trajectory-retry-times",
                type=int,
                default=-1,
                help="Number of times to retry fetching trajectory, -1 means unlimited retry",
            )
            parser.add_argument(
                "--min-batch-collection-ratio",
                type=float,
                default=1,
                help="Minimum batch collection ratio",
            )
            parser.add_argument(
                "--rollout-task-type",
                type=str,
                default="math",
            )
            parser.add_argument(
                "--loss-mask-type",
                type=str,
                default="qwen",
                choices=["qwen", "qwen3", "distill_qwen"],
                help="Loss mask type",
            )
            parser.add_argument(
                "--sft-print-chat-template-text",
                action="store_true",
                default=False,
                help=(
                    "Print the chat-template-rendered text and decoded training text for the first SFT sample. "
                    "Useful for debugging mask / prompt alignment."
                ),
            )
            parser.add_argument(
                "--sft-print-chat-template-max-chars",
                type=int,
                default=4000,
                help="Max number of characters to print when --sft-print-chat-template-text is enabled.",
            )
            parser.add_argument(
                "--data-pad-size-multiplier",
                type=int,
                default=128,
                help="Multiplier for data padding size in data processing.",
            )
            parser.add_argument(
                "--rollout-sample-filter-path",
                type=str,
                default=None,
                help=(
                    "Path to the rollout sample filter function. "
                    "This function determines whether a sample will participate in loss calculation. "
                    "The function should take args and samples (list[Sample]) as input, and return None. "
                    "Please directly modify the remove_sample attribute of Sample. "
                    "Note: This attribute does not determine whether the sample participates in advantage normalization."
                ),
            )
            parser.add_argument(
                "--rollout-all-samples-process-path",
                type=str,
                default=None,
                help=(
                    "Path to the rollout all samples process function that "
                    "can process all samples including filtered ones."
                ),
            )
            parser.add_argument(
                "--disable-rollout-trim-samples",
                action="store_true",
                default=False,
                help="disable trim samples in rollout buffer when converting samples to train data",
            )
            parser.add_argument(
                "--use-dynamic-global-batch-size",
                action="store_true",
                default=False,
                help="enable dynamic global batch size, disable trim samples in rollout buffer when converting samples to train data",
            )
            return parser

        def add_custom_megatron_plugins_arguments(parser):
            """
            Add custom Megatron plugins arguments.
            This is a placeholder for any additional arguments that might be needed.
            """
            # Custom arguments can be added here
            parser.add_argument(
                "--custom-megatron-init-path",
                type=str,
                default=None,
            )
            parser.add_argument(
                "--custom-megatron-before-log-prob-hook-path",
                type=str,
                default=None,
            )
            parser.add_argument(
                "--custom-megatron-before-train-step-hook-path",
                type=str,
                default=None,
            )
            return parser

        def add_mtp_training_arguments(parser):
            """Add MTP training specific arguments."""
            reset_arg(parser, "--mtp-num-layers", type=int, default=None)
            reset_arg(parser, "--mtp-loss-scaling-factor", type=float, default=0.2)
            parser.add_argument(
                "--enable-mtp-training",
                action="store_true",
                default=False,
                help="Enable MTP layer parameter updates during training",
            )

            return parser

        def add_prefill_decode_disaggregation_arguments(parser):
            parser.add_argument(
                "--prefill-num-servers",
                type=int,
                default=None,
                help="Number of prefill servers for disaggregation.",
            )
            return parser

        def add_ci_arguments(parser):
            parser.add_argument(
                "--ci-test",
                action="store_true",
            )
            parser.add_argument(
                "--ci-disable-kl-checker",
                action="store_true",
            )
            parser.add_argument(
                "--ci-metric-checker-key",
                type=str,
                default=None,
            )
            parser.add_argument(
                "--ci-metric-checker-threshold",
                type=float,
                default=None,
            )
            parser.add_argument(
                "--ci-save-grad-norm",
                type=str,
                default=None,
            )
            parser.add_argument(
                "--ci-load-grad-norm",
                type=str,
                default=None,
            )
            return parser

        def add_sglang_tp_size():
            temp_parser = argparse.ArgumentParser(add_help=False)
            temp_parser.add_argument("--rollout-num-gpus-per-engine", type=int, default=1)
            temp_parser.add_argument("--sglang-pp-size", type=int, default=1)
            temp_parser.add_argument("--sglang-pipeline-parallel-size", type=int, default=1)
            temp_args, _ = temp_parser.parse_known_args()
            # Use sglang_pp_size if set (non-default), otherwise use sglang_pipeline_parallel_size
            pp_size = (
                temp_args.sglang_pp_size if temp_args.sglang_pp_size != 1 else temp_args.sglang_pipeline_parallel_size
            )
            sglang_tp_size = temp_args.rollout_num_gpus_per_engine // pp_size
            return sglang_tp_size

        # Add custom arguments in front to prevent overwritten some slime arguments.
        if add_custom_arguments is not None:
            parser = add_custom_arguments(parser)

        parser = add_cluster_arguments(parser)
        parser = add_train_arguments(parser)
        parser = add_rollout_arguments(parser)
        parser = add_fault_tolerance_arguments(parser)
        parser = add_data_arguments(parser)
        parser = add_eval_arguments(parser)
        parser = add_algo_arguments(parser)
        parser = add_on_policy_distillation_arguments(parser)
        parser = add_wandb_arguments(parser)
        parser = add_tensorboard_arguments(parser)
        parser = add_router_arguments(parser)
        parser = add_debug_arguments(parser)
        parser = add_sglang_arguments(parser)
        parser = add_network_arguments(parser)
        parser = add_reward_model_arguments(parser)
        parser = add_rollout_buffer_arguments(parser)
        parser = add_mtp_training_arguments(parser)
        parser = add_prefill_decode_disaggregation_arguments(parser)
        parser = add_ci_arguments(parser)
        parser = add_custom_megatron_plugins_arguments(parser)
        reset_arg(
            parser,
            "--custom-config-path",
            type=str,
            default=None,
            help="Path to the YAML config for custom function arguments.",
        )
        reset_arg(parser, "--padded-vocab-size", type=int, default=None)

        parser.set_defaults(sglang_tensor_parallel_size=add_sglang_tp_size())
        return parser

    return add_slime_arguments


def parse_args(add_custom_arguments=None):
    # Users may call `parse_args` very early, thus we ensure logger is configured here
    configure_logger()

    add_slime_arguments = get_slime_extra_args_provider(add_custom_arguments)

    backend = parse_args_train_backend()
    if backend == "megatron":
        from slime.backends.megatron_utils.arguments import parse_args as megatron_parse_args
        from slime.backends.megatron_utils.arguments import set_default_megatron_args
        from slime.backends.megatron_utils.arguments import validate_args as megatron_validate_args

        args = megatron_parse_args(extra_args_provider=add_slime_arguments)
        if args.hf_checkpoint and not args.debug_rollout_only:
            hf_config = AutoConfig.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
            hf_validate_args(args, hf_config)

        args.rank = 0
        args.world_size = args.actor_num_nodes * args.actor_num_gpus_per_node
        args = set_default_megatron_args(args)
    else:
        logger.warning(
            "🚧 🚧 🚧 FSDP backend is being rewritten, please use Megatron backend for better stability. 🚧 🚧 🚧"
        )

        from slime.backends.fsdp_utils.arguments import load_fsdp_args

        args = load_fsdp_args(extra_args_provider=add_slime_arguments)
        args.rank = 0  # Primary process rank for wandb initialization
        args.world_size = args.actor_num_nodes * args.actor_num_gpus_per_node

    slime_validate_args(args)

    if backend == "megatron":
        megatron_validate_args(args)

        # always use varlen
        args.variable_seq_lengths = True
        if getattr(args, "moe_token_dispatcher_type", None) == "allgather":
            logger.info(
                "--moe-token-dispatcher-type allgather does not support variable sequence length, "
                "please use alltoall dispatcher instead."
            )
            args.moe_token_dispatcher_type = "alltoall"

        if args.pipeline_model_parallel_size == 1:
            assert args.decoder_first_pipeline_num_layers is None and args.decoder_last_pipeline_num_layers is None, (
                "decoder_first_pipeline_num_layers and decoder_last_pipeline_num_layers should be None when "
                "pipeline_model_parallel_size is 1."
            )

    sglang_validate_args(args)

    return args


def parse_args_train_backend():
    if os.environ.get("SLIME_BACKEND") is not None:
        raise Exception("`SLIME_BACKEND` is deprecated, please use --train-backend directly.")

    parser = argparse.ArgumentParser()
    get_slime_extra_args_provider()(parser)
    args_partial, _ = parser.parse_known_args()
    return args_partial.train_backend


def _resolve_eval_datasets(args) -> list[EvalDatasetConfig]:
    """
    Build evaluation dataset configurations from either --eval-config or --eval-prompt-data.
    """
    datasets_config = []
    defaults: dict[str, Any] = {}

    if args.eval_config:
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(args.eval_config)
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(cfg_dict, dict):
            raise ValueError("--eval-config must contain a mapping at the root.")

        eval_cfg = cfg_dict.get("eval", cfg_dict)
        if not isinstance(eval_cfg, dict):
            raise ValueError("--eval-config must define an `eval` mapping or be a mapping itself.")

        defaults = dict(eval_cfg.get("defaults") or {})
        datasets_config = ensure_dataset_list(eval_cfg.get("datasets"))
        if not datasets_config:
            raise ValueError("--eval-config does not define any datasets under `eval.datasets`.")
    elif args.eval_prompt_data:
        values = list(args.eval_prompt_data)
        if len(values) == 1:
            logger.info("[legacy] only one eval_prompt_data detected, will assume it is data for aime")
            values = ["aime", values[0]]
        if len(values) % 2 != 0:
            raise ValueError("eval prompt data must be provided as name/path pairs.")
        datasets_config = [{"name": values[i], "path": values[i + 1]} for i in range(0, len(values), 2)]
    else:
        datasets_config = []

    eval_datasets = build_eval_dataset_configs(args, datasets_config, defaults)
    if eval_datasets:
        args.eval_prompt_data = [item for dataset in eval_datasets for item in (dataset.name, dataset.path)]
    else:
        args.eval_prompt_data = None

    return eval_datasets


def slime_validate_args(args):
    args.eval_datasets = _resolve_eval_datasets(args)

    if args.kl_coef != 0 or args.use_kl_loss:
        if not os.path.exists(args.ref_load):
            raise FileNotFoundError(f"ref_load {args.ref_load} does not exist, please check the path.")

        if not os.path.exists(os.path.join(args.ref_load, "latest_checkpointed_iteration.txt")):
            logger.info(
                f"ref_load {args.ref_load} does not have latest_checkpointed_iteration.txt, "
                "please make sure it is a valid megatron checkpoint directory."
            )

    if args.self_imitation_adv_on_success and args.self_sft_on_success:
        raise ValueError("--self-imitation-adv-on-success and --self-sft-on-success cannot both be enabled.")

    # Validate on-policy distillation (OPD) arguments
    if args.use_opd:
        if args.opd_type is None:
            raise ValueError("--opd-type must be specified when --use-opd is enabled. Choose 'sglang' or 'megatron'.")

        if args.opd_type == "megatron":
            if args.opd_teacher_load is None:
                raise ValueError(
                    "--opd-teacher-load is required when --opd-type=megatron. "
                    "Please provide the path to the teacher model checkpoint."
                )
            if not os.path.exists(args.opd_teacher_load):
                raise FileNotFoundError(
                    f"opd_teacher_load {args.opd_teacher_load} does not exist, please check the path."
                )
            if not os.path.exists(os.path.join(args.opd_teacher_load, "latest_checkpointed_iteration.txt")):
                logger.info(
                    f"opd_teacher_load {args.opd_teacher_load} does not have latest_checkpointed_iteration.txt, "
                    "please make sure it is a valid megatron checkpoint directory."
                )

        elif args.opd_type == "sglang":
            if args.opd_teacher_load is not None:
                raise ValueError(
                    "--opd-teacher-load should not be set when --opd-type=sglang. "
                    "In sglang mode, teacher log-probs are obtained from external server during rollout."
                )

        if not (0.0 <= args.opd_tool_kl_alpha <= 1.0):
            raise ValueError("--opd-tool-kl-alpha must be in [0, 1].")
        if not (0.0 <= args.opd_split_alpha_top_p <= 1.0):
            raise ValueError("--opd-split-alpha-top-p must be in [0, 1].")
        if not (0.0 <= args.opd_entropy_top_p <= 1.0):
            raise ValueError("--opd-entropy-top-p must be in [0, 1].")
        if args.opd_entropy_top_p < 1.0 and not args.use_rollout_entropy:
            raise ValueError(
                "--opd-entropy-top-p < 1.0 requires --use-rollout-entropy to be set "
                "so that per-token student entropy is computed and available for filtering."
            )
        if getattr(args, "opd_use_answer_kl", False):
            if not (0.0 <= args.opd_answer_kl_alpha <= 1.0):
                raise ValueError("--opd-answer-kl-alpha must be in [0, 1] when --opd-use-answer-kl is set.")
            if args.opd_tool_kl_alpha + args.opd_answer_kl_alpha > 1.0:
                raise ValueError(
                    "When --opd-use-answer-kl is set, --opd-tool-kl-alpha + --opd-answer-kl-alpha must be <= 1."
                )
        if args.opd_mode not in {"naive", "split_alpha"}:
            raise ValueError("--opd-mode must be one of: naive, split_alpha.")
        opd_kl_type = getattr(args, "opd_kl_type", "reverse")
        if opd_kl_type not in {"reverse", "forward"}:
            raise ValueError("--opd-kl-type must be one of: reverse, forward.")
        if opd_kl_type == "forward":
            top_k = getattr(args, "opd_forward_kl_top_k", 10)
            if top_k < 1:
                raise ValueError("--opd-forward-kl-top-k must be >= 1.")
            if top_k < 10:
                raise ValueError("--opd-forward-kl-top-k must be >= 10 for forward KL (top-10 computation).")
            clip_c = float(getattr(args, "opd_forward_kl_log_ratio_clip", 3.0))
            if clip_c <= 0:
                raise ValueError("--opd-forward-kl-log-ratio-clip must be > 0.")
            if args.opd_type == "megatron":
                raise ValueError(
                    "--opd-kl-type=forward requires --opd-type=sglang (teacher top-k distributions "
                    "must be fetched from an sglang server)."
                )
        reverse_clip_c = float(getattr(args, "opd_reverse_kl_clip", 0.0))
        if reverse_clip_c < 0:
            raise ValueError("--opd-reverse-kl-clip must be >= 0.")
    else:
        # If OPD is not enabled, opd_teacher_load should not be set
        if args.opd_teacher_load is not None:
            raise ValueError("--opd-teacher-load is set but --use-opd is not enabled. Please add --use-opd flag.")

    if args.megatron_to_hf_mode == "bridge":
        if (
            args.load is not None
            and os.path.exists(args.load)
            and os.path.exists(os.path.join(args.load, "latest_checkpointed_iteration.txt"))
        ):
            # If is a Megatron checkpoint, won't use bridge to load hf weight.
            pass
        else:
            if args.load is None:
                args.load = args.ref_load or args.hf_checkpoint
            # If is a HF checkpoint, set start_rollout_id to 0 here.
            args.start_rollout_id = 0
    else:
        if (
            args.load is None
            or not os.path.exists(args.load)
            or not os.path.exists(os.path.join(args.load, "latest_checkpointed_iteration.txt"))
        ):
            args.no_load_optim = True
            args.no_load_rng = True
            args.finetune = True
            args.load = args.ref_load
            if args.ref_ckpt_step is not None:
                args.ckpt_step = args.ref_ckpt_step
            args.start_rollout_id = 0

    if args.eval_interval is not None:
        assert args.eval_datasets, "Evaluation datasets must be configured when eval_interval is set."

    if args.save_interval is not None:
        assert args.save is not None, "'--save' is required when save_interval is set."

    assert not (args.kl_coef != 0 and args.kl_loss_coef != 0), "Only one of kl_coef and kl_loss_coef can be set"

    if args.advantage_estimator in ["reinforce_plus_plus", "reinforce_plus_plus_baseline"]:
        assert args.normalize_advantages, (
            "The 'reinforce_plus_plus' and 'reinforce_plus_plus_baseline' advantage estimators "
            "require advantage normalization. Please add `--normalize-advantages` to your command."
        )

    if args.use_rollout_logprobs:
        assert not args.use_tis, "use_rollout_logprobs and use_tis cannot be set at the same time."

    if args.enable_router_shift_metrics:
        assert (
            not args.use_rollout_logprobs
        ), "enable_router_shift_metrics requires actor old-logprob computation; disable use_rollout_logprobs."

    if args.get_mismatch_metrics:
        assert (
            args.custom_tis_function_path is not None
        ), "custom_tis_function_path must be set when get_mismatch_metrics is set"

        if args.use_rollout_logprobs:
            logger.info(
                "get_mismatch_metrics is set; For metrics calculation, the log probs will still be recomputed by training engine. One more forward pass will be applied."
            )

    if args.use_dynamic_batch_size:
        assert args.max_tokens_per_gpu is not None, "max_tokens_per_gpu must be set when use_dynamic_batch_size is set"
        if args.log_probs_max_tokens_per_gpu is None:
            args.log_probs_max_tokens_per_gpu = args.max_tokens_per_gpu

    if args.eps_clip_high is None:
        args.eps_clip_high = args.eps_clip

    if args.eval_reward_key is None:
        args.eval_reward_key = args.reward_key

    if args.dump_details is not None:
        args.save_debug_rollout_data = f"{args.dump_details}/rollout_data/{{rollout_id}}.pt"
        args.save_debug_train_data = f"{args.dump_details}/train_data/{{rollout_id}}_{{rank}}.pt"

    if args.load_debug_rollout_data is not None:
        logger.info(
            f"load_debug_rollout_data {args.load_debug_rollout_data} is set, "
            "will not instantiate sglang servers and will only run the training process."
        )
        args.debug_train_only = True

    args.use_critic = args.advantage_estimator == "ppo"
    if args.critic_num_gpus_per_node is None:
        args.critic_num_gpus_per_node = args.actor_num_gpus_per_node
    if args.critic_num_nodes is None:
        args.critic_num_nodes = args.actor_num_nodes
    if args.critic_load is None:
        args.critic_load = args.load
    if args.critic_lr is None:
        args.critic_lr = args.lr

    if args.offload:
        args.offload_train = True
        args.offload_rollout = True
    del args.offload

    if args.debug_rollout_only:
        if args.colocate and (not args.rollout_num_gpus):
            args.rollout_num_gpus = args.actor_num_gpus_per_node * args.actor_num_nodes
        else:
            args.actor_num_gpus_per_node = min(8, args.rollout_num_gpus)
            args.actor_num_nodes = args.rollout_num_gpus // args.actor_num_gpus_per_node
        args.colocate = False
        args.offload_train = args.offload_rollout = False
        if args.train_memory_margin_bytes > 0:
            logger.warning("Force train_memory_margin_bytes=0 since debug_rollout_only does not support it")
            args.train_memory_margin_bytes = 0

    assert not (args.debug_rollout_only and args.debug_train_only), (
        "debug_rollout_only and debug_train_only cannot be set at the same time, " "please set only one of them."
    )

    # always true on offload for colocate at the moment.
    if args.colocate:
        if args.offload_train is None:
            args.offload_train = True
        if args.offload_rollout is None:
            args.offload_rollout = True
        if args.rollout_num_gpus != args.actor_num_gpus_per_node * args.actor_num_nodes:
            logger.info(
                f"rollout_num_gpus {args.rollout_num_gpus} != actor_num_gpus_per_node {args.actor_num_gpus_per_node} "
                f"* actor_num_nodes {args.actor_num_nodes}, overriding rollout_num_gpus to match actor_num_gpus_per_node * actor_num_nodes."
            )
            args.rollout_num_gpus = args.actor_num_gpus_per_node * args.actor_num_nodes
            if args.use_critic:
                args.rollout_num_gpus += args.critic_num_gpus_per_node * args.critic_num_nodes

    if args.offload_train is None:
        args.offload_train = False
    if args.offload_rollout is None:
        args.offload_rollout = False

    if args.eval_function_path is None:
        args.eval_function_path = args.rollout_function_path

    if args.num_steps_per_rollout is not None:
        global_batch_size = args.rollout_batch_size * args.n_samples_per_prompt // args.num_steps_per_rollout
        if args.global_batch_size is not None:
            assert args.global_batch_size == global_batch_size, (
                f"global_batch_size {args.global_batch_size} is not equal to "
                f"rollout_batch_size {args.rollout_batch_size} * n_samples_per_prompt {args.n_samples_per_prompt} "
                f"// num_steps_per_rollout {args.num_steps_per_rollout}"
            )
        args.global_batch_size = global_batch_size

    if args.n_samples_per_prompt == 1:
        args.grpo_std_normalization = False
        logger.info("n_samples_per_prompt is set to 1, grpo_std_normalization will be set to False.")
        if getattr(args, "opd_advantage_group_normalization", False):
            args.opd_advantage_group_normalization = False
            logger.info(
                "n_samples_per_prompt is set to 1, opd_advantage_group_normalization will be set to False."
            )

    if args.over_sampling_batch_size is None:
        args.over_sampling_batch_size = args.rollout_batch_size

    assert args.over_sampling_batch_size >= args.rollout_batch_size, (
        f"over_sampling_batch_size {args.over_sampling_batch_size} should be greater than or equal to "
        f"rollout_batch_size {args.rollout_batch_size}"
    )

    if args.num_epoch is not None:
        if args.num_rollout is not None:
            logger.info("Both num_epoch and num_rollout are set, num_epoch will be ignored.")
        else:
            assert args.rollout_global_dataset, (
                "num_epoch is set, but rollout_global_dataset is not set, "
                "please remove --disable-rollout-global-dataset to use num_epoch"
            )
    else:
        # if num_epoch is not set, we should set num_rollout
        assert args.num_rollout is not None, (
            "num_epoch is not set, but num_rollout is not set, " "please set --num-rollout or --num-epoch"
        )

    if args.enable_mtp_training:
        assert args.mtp_num_layers, "mtp_num_layers must be set when enable_mtp_training is set"

    if args.use_rollout_routing_replay:
        args.use_routing_replay = True

    if args.custom_config_path:
        with open(args.custom_config_path) as f:
            data = yaml.safe_load(f) or {}
        for k, v in data.items():
            if hasattr(args, k):
                logger.info(f"Warning: Argument {k} is already set to {getattr(args, k)}, will override with {v}.")
            setattr(args, k, v)

    if args.eval_max_context_len is None:
        logger.info(
            f"args.eval_max_context_len is not set. Use args.rollout_max_context_len {args.rollout_max_context_len} as default value."
        )
        args.eval_max_context_len = args.rollout_max_context_len

    if args.rollout_max_context_len is not None:
        if args.rollout_max_prompt_len is None:
            args.rollout_max_prompt_len = args.rollout_max_context_len - 1
            logger.info(
                f"args.rollout_max_prompt_len is not set. Use args.rollout_max_context_len - 1 ({args.rollout_max_context_len} - 1) as default value so that there is at least one generated token to compute loss."
            )
        assert (
            args.rollout_max_prompt_len <= args.rollout_max_context_len - 1
        ), f"args.rollout_max_prompt_len ({args.rollout_max_prompt_len}) must be smaller than args.rollout_max_context_len ({args.rollout_max_context_len}) so that there is at least one generated token to compute loss."

    assert not (
        args.prefill_num_servers is not None and args.rollout_external
    ), "prefill_num_servers cannot be set when rollout_external is set."

    if args.qkv_format == "bshd":
        assert args.train_backend == "megatron", "bshd format is only supported for megatron backend."
        assert (
            args.use_dynamic_batch_size is False
        ), "Dynamic batch size is not supported for bshd format. Please specify --micro-batch-size instead."

    if args.only_train_params_name_list and args.freeze_params_name_list:
        raise ValueError("You can only specify ONE of: --only-train-params-name-list, or --freeze-params-name-list.")


def hf_validate_args(args, hf_config):
    def equal(x, y):
        return x == y

    errors = []

    # multimodal models have different config structure
    if hasattr(hf_config, "text_config"):
        hf_config = hf_config.text_config

    for hf_config_name, megatron_config_name, compare_fn in [
        ("hidden_size", "hidden_size", equal),
        ("num_attention_heads", "num_attention_heads", equal),
        ("num_hidden_layers", "num_layers", equal),
        ("intermediate_size", "ffn_hidden_size", equal),
        ("tie_word_embeddings", "untie_embeddings_and_output_weights", lambda x, y: not x == y),
        ("rms_norm_eps", "norm_epsilon", equal),
        ("rope_theta", "rotary_base", equal),
    ]:
        if hasattr(hf_config, hf_config_name):
            if not compare_fn(getattr(hf_config, hf_config_name), getattr(args, megatron_config_name)):
                errors.append(
                    f"{hf_config_name} in hf config {getattr(hf_config, hf_config_name)} is not equal to "
                    f"{megatron_config_name} {getattr(args, megatron_config_name)}, please check the config."
                )

    if len(errors) > 0:
        raise AssertionError("hf_validate_args failed: " + "; ".join(errors))
