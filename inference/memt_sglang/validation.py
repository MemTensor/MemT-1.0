"""Model configuration validation and post-parse server startup policy."""

import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from memt_sglang.models.common.hf_config import memt_model
from memt_sglang.runtime.config import RuntimeConfig

# Integration reasons and extension requirements are documented in
# docs/INTEGRATION_CONSTRAINTS.md; these are implementation boundaries, not
# benchmark qualification lists.
REQUIRED_SERVER_VALUES = {
    "disable_radix_cache": True,
    "pp_size": 1,
    "attn_cp_size": 1,
    "dcp_size": 1,
    "tokenizer_worker_num": 1,
    "nnodes": 1,
    "quantization": None,
    "disaggregation_mode": "null",
    "grpc_port": None,
}
SUPPORTED_SERVER_VALUES = {
    "dtype": ("auto", "bfloat16"),
    "load_format": ("auto", "safetensors"),
    "model_config_parser": ("auto", "hf"),
    "model_impl": ("auto", "sglang"),
    # NEXTN is the native MTP path. Validation runs after SGLang's arg hook,
    # which rewrites NEXTN -> EAGLE, so both spellings must be accepted.
    "speculative_algorithm": (None, "NEXTN", "EAGLE"),
}
DISALLOWED_SERVER_FLAGS = (
    "trust_remote_code",
    "use_ray",
    "encoder_only",
    "language_only",
    "is_embedding",
    "smg_grpc_mode",
    "grpc_mode",
    "skip_tokenizer_init",
    "enable_dp_lm_head",
    "enable_return_hidden_states",
    "enable_prefill_cp",
    "enable_dsa_prefill_context_parallel",
    "enable_two_batch_overlap",
    "enable_single_batch_overlap",
    "enable_torch_compile",
    "enable_lora",
    "enable_hierarchical_cache",
)
MODEL_SERVER_VALUES = {
    # Pro requires DP1 and FP32 Mamba SSM state; its memory integration has no
    # DP-attention path. Enforced before model load, like the Nano/Flash entries.
    "memt-pro": {
        "enable_dp_attention": (False,),
        "dp_size": (1,),
        "kv_cache_dtype": ("auto", "bfloat16"),
        "mamba_ssm_dtype": ("float32",),
    },
    "memt-nano": {
        "enable_dp_attention": (False,),
        "kv_cache_dtype": ("auto", "bfloat16"),
    },
    "memt-flash": {
        "enable_dp_attention": (True,),
        "kv_cache_dtype": ("auto", "fp8_e4m3"),
    },
}
DETERMINISTIC_SERVER_VALUES = {
    "disable_custom_all_reduce": True,
    "enforce_disable_flashinfer_allreduce_fusion": True,
    "moe_a2a_backend": "none",
    "enable_symm_mem": False,
}


def validate_model_config(config):
    """Return the MemT family and validated memory configuration."""
    model = memt_model(config)
    if model == "memt-nano":
        from memt_sglang.models.qwen.config import parse_memory_config
    elif model == "memt-flash":
        from memt_sglang.models.deepseek.config import parse_memory_config
    elif model == "memt-pro":
        from memt_sglang.models.nemotron.config import parse_memory_config
    else:
        raise ValueError(
            "Only MemT-1.0-Nano, MemT-1.0-Flash and MemT-1.0-Pro configs are supported"
        )
    return model, parse_memory_config(config)


def validate_runtime_config(config, override, capacity_overrides):
    if not isinstance(override, Mapping) or set(override) - {"memt_runtime"}:
        raise ValueError(
            "Model structure must come from config.json; only memt_runtime may be overridden"
        )
    declared = config.get("memt_runtime", {})
    updated = override.get("memt_runtime", {})
    if not isinstance(declared, Mapping) or not isinstance(updated, Mapping):
        raise ValueError("memt_runtime must be an object")
    runtime = {**asdict(RuntimeConfig()), **declared, **updated}
    runtime.update(
        {name: value for name, value in capacity_overrides.items() if value is not None}
    )
    return asdict(RuntimeConfig.from_hf_config({"memt_runtime": runtime}))


def _validate_query_coalescing_layout(args, model):
    """Coalescing layouts: hard limits plus the validated Flash MoE split.

    Nano: the TP leader broadcasts each decision on the attention-TP group, which
    needs no DP attention (already enforced for Nano) and works for any TP size.
    Flash: the DP path all-reduces one row per DP rank on the world group, so it
    needs DP attention with attention TP1 (tp == dp) and DP >= 2. ep == tp is
    not required by coalescing itself; it is kept so coalescing is only offered
    on the MoE split that was validated, not on ep != tp layouts.
    """
    tp, dp, ep = args.tp_size, args.dp_size, args.ep_size
    if model == "memt-nano":
        return
    if not (args.enable_dp_attention and dp >= 2 and tp == dp and ep == tp):
        raise ValueError(
            "Query coalescing requires DP attention with attention TP1 "
            f"(tp == dp == ep, dp >= 2); got tp={tp}, dp={dp}, ep={ep}"
        )


def _validate_rocm_shared_experts(args, model):
    """Refuse Nano on ROCm unless SGLang keeps the shared expert unfused.

    With aiter, SGLang 0.5.16 serves the Qwen3.5-MoE shared expert as an extra
    fused MoE slot, but the text-only Qwen3_5MoeForCausalLM loader that Nano
    wraps has no shared_expert -> experts.{num_experts} remap. Every
    shared-expert weight is then skipped with only a warning and the server
    still starts. Fixed upstream in sgl-project/sglang#40754 (v0.5.21); CUDA
    never fuses this shared expert.
    """
    if model != "memt-nano" or args.disable_shared_experts_fusion:
        return
    import torch

    if torch.version.hip is not None:
        raise ValueError(
            "MemT-1.0-Nano on ROCm requires --disable-shared-experts-fusion: "
            "SGLang 0.5.16 otherwise skips every shared-expert weight at load "
            "(sgl-project/sglang#40754)"
        )


def validate_server_args(
    args,
    model,
    *,
    chunk_tokens,
    model_path,
    runtime,
    config_file=None,
    deterministic_communication=False,
    environment=None,
):
    """Validate all policy-relevant arguments once, before server construction."""
    # SGLang consumes --config before constructing ServerArgs; it is not a field.
    if config_file is not None:
        raise ValueError("MemT does not support --config merging")
    _validate_rocm_shared_experts(args, model)
    from memt_sglang.runtime.features import (
        validate_graphs,
        validate_overlap,
        validate_query_chunks,
    )
    from memt_sglang.runtime.query_coalescing import config_from_env

    validate_graphs(args)
    validate_overlap(args)
    validate_query_chunks(args)
    if config_from_env() is not None:
        _validate_query_coalescing_layout(args, model)
        if args.enable_prefill_delayer:
            raise ValueError(
                "Query coalescing cannot be combined with native prefill delay"
            )
    for name, expected in REQUIRED_SERVER_VALUES.items():
        if getattr(args, name) != expected:
            raise ValueError(f"MemT requires {name}={expected!r}")
    for name, supported in SUPPORTED_SERVER_VALUES.items():
        if getattr(args, name) not in supported:
            raise ValueError(f"MemT requires {name} in {supported!r}")
    for name in DISALLOWED_SERVER_FLAGS:
        if getattr(args, name):
            raise ValueError(f"MemT does not support {name}")
    for name, supported in MODEL_SERVER_VALUES[model].items():
        if getattr(args, name) not in supported:
            raise ValueError(f"{model} requires {name} in {supported!r}")
    if model == "memt-flash" and args.tp_size != args.dp_size:
        raise ValueError(
            "MemT-1.0-Flash requires attention TP=1 (DP attention with tp_size == dp_size)"
        )
    minimum_prefill = chunk_tokens
    if args.max_prefill_tokens < minimum_prefill:
        raise ValueError(f"max_prefill_tokens must be at least {minimum_prefill}")
    if Path(args.model_path).expanduser().resolve() != Path(model_path).resolve():
        raise ValueError("Engine model path differs from the validated config.json")
    if json.loads(args.json_model_override_args) != {"memt_runtime": runtime}:
        raise ValueError("Engine overrides differ from the validated runtime config")
    environment = os.environ if environment is None else environment
    if model == "memt-pro":
        for key, expected in (
            ("SGLANG_MAMBA_SSM_DTYPE", "float32"),
            ("SGLANG_MAMBA_CONV_DTYPE", "bfloat16"),
        ):
            if environment.get(key, expected) != expected:
                raise ValueError(f"Pro requires {key}={expected}")
    if environment.get("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES", "0").lower() not in (
        "0",
        "false",
        "",
    ):
        raise ValueError("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES must be disabled")
    if deterministic_communication:
        for name, expected in DETERMINISTIC_SERVER_VALUES.items():
            if getattr(args, name) != expected:
                raise ValueError(
                    f"Deterministic communication requires {name}={expected!r}"
                )
