"""Configuration models for Fusion-Trainer.

Fusion-Trainer is a pure computation layer. It does NOT manage the
fusion-model-hub storage — the hub path is simply a configuration
string that tells the Trainer where to look for input data files.
"""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

# #80: single-point env/config resolution lives in fusion_core.config.
from fusion_core.config import get_env, service_port


class URLGuardError(ValueError):
    """Raised when a configured service URL fails the scheme/host allow-list."""


# S6 (round-3 audit): a tainted --config YAML could point hub_url / base_url
# at an attacker server and exfiltrate the Bearer key on publish. Defense in
# depth: reject any scheme other than http/https, and reject loopback
# addresses written as anything but the literal host "localhost" (so a
# rebinding alias like 127.0.0.1 / [::1] / 0.0.0.0 can't masquerade). Public
# hosts (a legitimately remote hub) are allowed — the threat is the *scheme*
# and the *loopback disguise*, not remote hubs themselves.
_LOOPBACK_HOSTS = {"localhost"}
_LOOPBACK_HOSTNAMES = {"localhost", "localhost.localdomain", "ip6-localhost"}


def validate_service_url(url: str, *, field_name: str = "url") -> str:
    """Allow-list a configured service URL. Returns the normalized URL.

    Rules (S6):
      - scheme must be http or https
      - host must be present
      - loopback IPs (127.0.0.0/8, ::1, 0.0.0.0) are rejected UNLESS the host
        is the literal string "localhost"
    """
    if not url or not url.strip():
        raise URLGuardError(f"{field_name} is empty")
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise URLGuardError(
            f"{field_name} scheme must be http or https, got {scheme!r}"
        )
    host = (parsed.hostname or "").lower()
    if not host:
        raise URLGuardError(f"{field_name} has no host: {url!r}")
    # Literal localhost (and its common aliases) is always allowed.
    if host in _LOOPBACK_HOSTNAMES:
        return url.strip()
    # Reject numeric loopback / wildcard written as anything but "localhost".
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (ip.is_loopback or ip.is_unspecified):
        raise URLGuardError(
            f"{field_name} loopback/wildcard host {host!r} must be written as "
            f"'localhost'"
        )
    return url.strip()


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _default_hub_path() -> str:
    """Return the default fusion-model-hub path (read-only reference)."""
    return os.environ.get(
        "FUSION_MODEL_HUB",
        str(Path.home() / "fusion-model-hub"),
    )


def _default_cache_path() -> str:
    return os.environ.get(
        "FUSION_TRAINER_CACHE",
        str(Path.cwd() / "runtime_cache"),
    )


def _default_mlx_port() -> int:
    # R16: default 11434 (fusion-mlx direct), not 11432 (fusion-gateway).
    # fusion-gateway v0.8.4+ proxies /admin/api/fine-tune/* 1:1 through :11432
    # (fusion-gateway#30 closed, incl. /jobs/models since fusion-mlx#397), so
    # the gateway path works — but the default stays 11434: one hop less and
    # the trainer's own admin key. FUSION_MLX_PORT=11432 routes everything
    # through the gateway (auth chain = gateway key, injected upstream).
    # Since fusion-gateway#721 (v0.9.196) the gateway is also the single
    # entry for model-management calls: /v1/merge-adapter and
    # /v1/convert/jobs* are proxied on the same :11432 path, gated on the
    # caller's X-Fusion-Source: model-hub declaration (trainer sends it by
    # default, #100).
    return service_port("MLX", default=11434)


def _default_hub_url() -> str:
    # fusion-gateway (:11432) proxies /api/v1/* to fusion-model-hub.
    return get_env("FUSION_MODEL_HUB_URL", "http://localhost:11432")


def _default_hub_api_key() -> str:
    return get_env("FUSION_MODEL_HUB_API_KEY", "")


# ---------------------------------------------------------------------------
# Dataset config
# ---------------------------------------------------------------------------


@dataclass
class DatasetConfig:
    """Configuration for dataset loading.

    The dataset is always read from an external source. Fusion-Trainer
    never writes to or manages the hub directory.
    """

    # Direct file path to the dataset
    path: str = ""
    """Path to the dataset file, e.g. '/path/to/data.jsonl'."""

    # Hub-based reference
    hub_dataset: str = ""
    """Dataset name within the model hub, e.g. 'sft/code_alpaca'.
    Resolved as: {model_hub_path}/datasets/{hub_dataset}.jsonl"""

    # Splits
    val_ratio: float = 0.05
    """Ratio of training data to hold out for validation."""

    # Filtering
    max_samples: int = 0
    """0 means use all samples."""

    max_seq_length: int = 4096
    """Truncate samples longer than this."""

    remove_duplicates: bool = True
    """Remove exact duplicate text entries."""

    # Field mapping
    input_field: str = "text"
    """Field name for input/prompt text."""

    output_field: str = "output"
    """Field name for target/completion text."""


# ---------------------------------------------------------------------------
# SFT config
# ---------------------------------------------------------------------------


@dataclass
class SFTConfig:
    """Supervised Fine-Tuning configuration."""

    # Model
    model: str = ""
    """Base model name or path (fusion-mlx alias or local path)."""

    model_type: Literal["lm", "vlm"] = "lm"
    """Model type: language model or vision-language model."""

    # Training method
    method: Literal["full", "lora", "dora", "qdora", "qlora"] = "lora"
    """Fine-tuning method: full / lora / dora / qdora / qlora.

    qdora = quantized DoRA (#63): fine_tune_type="dora" + quantize_base=True
    + quant_bits (frozen quantized base + DoRA adapters). PRD-prescribed
    for Qwen2.5-32B BNUP training. Supported by fusion-mlx (mlx_lm 0.31.3
    DoRALinear.from_base accepts QuantizedLinear).
    """

    # LoRA parameters
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # Quantization (for QLoRA / QDoRA)
    quant_bits: int = 4
    """Quantization bits for the frozen base (4 or 8; QLoRA + QDoRA)."""

    # Training hyperparameters
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    lr_scheduler: str = "cosine"
    warmup_steps: int = 100
    num_epochs: int = 3
    max_steps: int = 0
    """0 = compute from num_epochs and dataset size."""

    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # #1400: sequence packing for short-sample corpora — samples are
    # concatenated into rows of at most max_seq_length tokens with a
    # block-diagonal attention mask (no cross-sample attention). Off by
    # default: it changes batch composition, so results are not
    # byte-comparable with unpacked runs. Requires fusion-mlx >= 0.10.17.
    pack_sequences: bool = False

    # Precision
    use_mxfp8: bool = False
    gradient_checkpointing: bool = False
    """Gradient (activation) checkpointing. Recomputes activations during
    backward to slash peak memory at ~30% step-time cost — required for
    LoRA on very large 8-bit models (e.g. 27B-8bit + seq >= 2048) where
    activation memory without it can exceed the admission-gate budget and
    OOM. fusion-mlx FineTuneConfig.gradient_checkpointing (grad_checkpoint
    for VLM). Key sent to fusion-mlx only when True (older versions 400 on
    unknown keys)."""

    # Explicit training-memory budget (GB) passed to fusion-mlx's
    # FineTuneConfig.memory_limit_gb. 0 = upstream default (60% of physical,
    # tuned for dedicated training boxes — wrong when large models are
    # already resident, e.g. 27B serving + training on one Mac).
    memory_limit_gb: float = 0.0
    """Use MXFP8 mixed precision training (MLX-native). Upstream-blocked
    (fusion-mlx#402); default False. Explicit True fail-stops until upstream
    lands, so the user's intent is never silently downgraded (audit L2)."""

    # Checkpointing
    save_every: int = 500
    """Save checkpoint every N steps."""

    init_adapter_path: str = ""
    """Resume an interrupted SFT run from an adapter checkpoint dir
    (fusion-mlx #1182). Points at a dir containing adapters.safetensors
    (the run's own ~/.fusion-mlx/adapters/<model>/<name>/ holds numbered
    NNNNNN_adapters.safetensors checkpoints). Weights load into the freshly
    built LoRA layers before train(); the step counter restarts at 0
    upstream, so the trainer subtracts the checkpoint step from iters.
    Empty = fresh training (backward compat)."""

    output_dir: str = ""
    """Output directory for checkpoints and final weights (Trainer-local)."""

    # Warm-start identity expectations (issue #209): forwarded to fusion-mlx
    # FineTuneConfig only when set; empty = unsent key (legacy payloads
    # unchanged). The engine fail-closes on mismatch before training runs.
    expected_model_path: str = ""
    """Pin the resident base model path for warm starts (fail-closed on mismatch)."""

    expected_snapshot_revision: str = ""
    """Pin the base model snapshot revision for warm starts (fail-closed)."""

    expected_engine_generation: str = ""
    """Pin the engine generation so eviction/reload invalidates the warm start."""

    expected_init_adapter_sha256: str = ""
    """Pin the parent adapter weights digest for warm starts (fail-closed)."""

    # Logging
    log_every: int = 10
    """Log training metrics every N steps."""

    run_name: str = ""
    """Experiment run name for logging."""

    # Checkpoint eval / selection (issue #75)
    eval_select: bool = False
    """After training, benchmark every numbered checkpoint via fusion-bench
    and pick the winner (issue #75). Selection table persisted to
    checkpoint_selection.json next to the adapters. Bench outage or no
    bench configured: falls back to lowest val_loss, loudly, never silently."""

    bench_url: str = ""
    """fusion-bench base URL (default http://localhost:11467 / FUSION_BENCH_URL)."""

    bench_api_key: str = ""
    """Bearer token for fusion-bench (fusion-identity JWT; empty = unauthenticated)."""

    bench_tenant_id: str = ""
    """X-Tenant-Id for fusion-bench's fail-closed tenant middleware."""

    bench_executor: str = "speed"
    """fusion-bench executor key (speed / accuracy / …)."""

    bench_suite: str = ""
    """Optional bench suite name."""

    bench_params: dict = field(default_factory=dict)
    """Extra params forwarded to the bench task (e.g. max_tokens, judge config)."""

    bench_task_timeout: float = 1800.0
    """Per-bench-task wait timeout in seconds."""


# ---------------------------------------------------------------------------
# RLSL config
# ---------------------------------------------------------------------------


@dataclass
class RLSLConfig:
    """Reinforcement Learning from Supervised Learning configuration."""

    # Reward model
    reward_model: str = ""
    """Reward model name or path."""

    reward_learning_rate: float = 1e-5
    reward_batch_size: int = 1
    reward_num_epochs: int = 2

    # Alignment method
    method: Literal["dpo", "orpo", "rlsl", "grpo"] = "dpo"
    """Alignment method. 'grpo' = Group Relative Policy Optimization."""

    # DPO / ORPO parameters
    beta: float = 0.1
    """Temperature parameter for DPO/ORPO."""

    init_adapter_path: str = ""
    """Initial adapter path for DPO/ORPO/RFT (fusion-mlx #1149).

    When set, fusion-mlx loads the policy model with this adapter before
    DPO or RFT training — enabling chained adapter updates. The DPO
    reference model stays base-only. Empty = fresh LoRA (backward compat)."""

    resume: bool = False
    """Resume an interrupted RL run from the newest numbered checkpoint
    (capability plan T1). Resolves ~/.fusion-mlx/adapters/<model>/<run_name>/
    via find_latest_checkpoint, stages it to {output_dir}/resume_stage/
    adapters.safetensors, and sets init_adapter_path (DPO/ORPO/RFT). Weight
    resume only — optimizer state is not persisted upstream. True GRPO warns
    loudly and starts fresh."""

    gradient_checkpointing: bool = False
    """Activation recompute for DPO/ORPO. The DPO loss graph holds the chosen
    AND rejected forwards simultaneously (~2x an SFT step's activation memory
    at the same seq length), so large 8-bit bases that train SFT fine without
    checkpointing can OOM on DPO — live-verified on 27B-8bit + seq 1024
    (fusion-mlx memory_enforcer fatal_exit, issue #83). Maps to fusion-mlx
    DPOConfig.gradient_checkpointing (>= 0.10.34, #1460). Key sent only when
    True (older fusion-mlx 400s on unknown keys)."""

    keep_ref_resident: bool = False
    """Hold ONE reference model resident for the whole DPO job instead of
    fusion-mlx's per-pair load-and-evict (2 full base loads per pair — chosen
    + rejected). The repeated same-size Metal allocations churn phys_footprint
    until the memory_enforcer fatal-exits the engine — live-verified on
    27B-8bit at 165.9GB over the 120GB ceiling ~90s after job start
    (fusion-mlx #1472). Resident = steady policy+ref (~2x model bytes), no
    churn. Default False preserves load-and-evict for shared deployments.
    Key sent only when True (older fusion-mlx 400s on unknown keys)."""

    # RLSL (PPO-light) parameters
    clip_epsilon: float = 0.2
    ppo_epochs: int = 4

    # GRPO parameters
    group_size: int = 8
    """G: samples per prompt for group-relative advantage."""

    grpo_iterations: int = 1
    """Number of GRPO outer iterations (sample → score → SFT-update)."""

    sandbox_mode: Literal["off", "code", "math", "auto", "bench"] = "off"
    """Sandbox reward source. 'code' executes tests, 'math' compares answers,
    'auto' picks by dataset field. 'bench' (capability plan 3.1): fusion-bench
    task API scores each completion (bench-as-GRPO-verifier); bench outage
    degrades fail-visibly to the sandbox reward with a loud warning."""

    grpo_backend: Literal["rft", "grpo", "policy_gradient"] = "rft"
    """GRPO execution backend. NOTE (issue #75 honesty): the DEFAULT 'rft' is
    a reward-filtered SFT approximation (RFT/RAFT-style), not true GRPO —
    no per-token policy gradient, no importance ratio. Use 'policy_gradient'
    (alias of 'grpo', normalized in TrainerConfig.__post_init__) for real
    policy-gradient GRPO.
    'rft'             — reward-filtered SFT approximation (on-policy sample ->
                        sandbox score -> top-k -> SFT job via
                        /admin/api/fine-tune/jobs). Works today; converges
                        toward higher-reward outputs.
    'grpo' / 'policy_gradient' — real policy-gradient GRPO via fusion-mlx
                        /api/fine-tune/grpo/jobs (fusion-mlx #363). Trainer
                        hosts a local reward HTTP endpoint that fusion-mlx
                        calls back to score completions."""

    grpo_objective: Literal["grpo", "cispo"] = "grpo"
    """GRPO loss objective (fusion-mlx #1768, PR #1772, v0.10.81). 'grpo' =
    PPO-clipped sequence-level loss (pre-#1768 behavior, bit-identical);
    'cispo' = CISPO (MiniMax-M1, arXiv 2506.10985): stop-grad importance
    weight × per-token policy logprob — the #133 office-pilot objective.
    Requires fusion-mlx >= 0.10.81 (older engines 400 on the unknown key)."""

    cispo_epsilon: float = 1.0
    """CISPO IS-weight clamp max = 1 + epsilon (paper default 1.0). Only
    sent to the engine when grpo_objective == 'cispo'."""

    reward_top_k: int = 4
    """Keep top-k of G samples by reward for the SFT-style update (reward-filtered GRPO approximation)."""

    reward_scale: float = 1.0
    """Multiplier applied to raw sandbox reward before ranking."""

    reward_alpha: float = 0.05
    """Significance threshold for the RFT reward quality gate."""

    # Training
    batch_size: int = 1
    learning_rate: float = 5e-6
    num_epochs: int = 1
    max_steps: int = 0

    # Generation during RL
    response_length: int = 512
    """Max response length for on-policy generation."""

    temperature: float = 0.7
    top_p: float = 0.9

    request_timeout: float = 120.0
    """Per-request rollout HTTP timeout in seconds for trainer-side sampling."""

    on_rollout_failure: Literal["abort", "retry", "skip"] = "abort"
    """RFT rollout failure policy: abort (default), one retry, or majority-success skip."""

    # SeTPO-lite teacher anchor (trainer#128, arXiv 2611.18459)
    teacher_model: str = ""
    """Completion-level teacher anchor (SeTPO-lite). Empty = off (default).
    When set (a fusion-mlx model id), prompts whose group mean reward falls
    below the batch median get ONE teacher reference completion; student
    completions in those gated groups receive an advantage bonus of
    teacher_lambda * agreement(completion, teacher_reference) — agreement is
    deterministic (normalized edit similarity). This is NOT the paper's
    token-level reverse-KL (that needs engine logprobs); it selectively
    injects teacher signal into low-reward groups only, preserving pure
    group-relative advantage for high-reward groups (student exploration).
    Forward-KL anchoring is out of scope for the lite mode."""

    teacher_quantile: float = 0.5
    """Group-mean-reward quantile gate for teacher anchoring (0.5 = median)."""

    teacher_lambda: float = 0.3
    """Weight of the teacher-agreement advantage bonus on gated samples."""

    teacher_max_tokens: int = 512
    """Max tokens for the teacher reference completion."""

    teacher_demo_mix: bool = False
    """Forward-KL anchor (SeTPO arXiv 2611.18459), delegation equivalent.

    When teacher_model is set and this is on, the teacher reference
    completions already fetched for gated low-reward groups are ALSO staged
    as demonstration rows into the per-iteration SFT stage (mask_prompt=True
    trains on the teacher completion tokens) — the anchor that keeps the
    policy from collapsing away from teacher behavior. This is demo mixing,
    not an exact forward-KL loss (token-level weighting needs engine
    logprobs, fusion-mlx#1756). Off by default."""

    teacher_token_kl: bool = False
    """Token-level reverse-KL teacher term (SeTPO, fusion-mlx#1779).

    When teacher_model is set and this is on, the completion-level difflib
    agreement is REPLACED by a token-level teacher endorsement score: the
    engine's /v1/score endpoint scores each gated student completion under
    the teacher (per-token logprobs), and agreement = exp(mean per-token
    logprob) — the teacher's geometric-mean probability of the student's
    tokens, in (0, 1], same scale as the difflib bonus. Higher teacher
    probability = smaller KL(student||teacher) direction. Raw-text scoring
    (no chat template) applied identically to every sample, so the relative
    signal stays deterministic. Off by default."""

    # Logging
    log_every: int = 10
    save_every: int = 200
    run_name: str = ""
    output_dir: str = ""


# ---------------------------------------------------------------------------
# Top-level trainer config
# ---------------------------------------------------------------------------


@dataclass
class TrainerConfig:
    """Top-level Fusion-Trainer configuration.

    Fusion-Trainer is a pure computation layer. The model_hub_path is
    a read-only reference — the Trainer never creates or modifies
    directories inside the hub.
    """

    # Dataset
    dataset: DatasetConfig = field(default_factory=DatasetConfig)

    # SFT
    sft: SFTConfig = field(default_factory=SFTConfig)

    # RLSL
    rlsl: RLSLConfig = field(default_factory=RLSLConfig)

    # Hardware
    device: str = "gpu"
    """Device to use: 'gpu' (default) or 'cpu'."""

    seed: int = 42
    """Random seed for reproducibility."""

    # Paths
    model_hub_path: str = field(default_factory=_default_hub_path)
    """Read-only reference to the fusion-model-hub directory.
    Trainer reads datasets from here but never writes to it."""

    cache_path: str = field(default_factory=_default_cache_path)
    """Trainer-local cache directory for checkpoints and temp data."""

    mlx_port: int = field(default_factory=_default_mlx_port)
    """Port for MLX calls. Default 11434 (fusion-mlx direct). fusion-gateway
    v0.8.4+ (:11432) proxies /admin/api/fine-tune/* too (fusion-gateway#30
    closed), so FUSION_MLX_PORT=11432 routes fine-tune through the gateway;
    the default stays direct for one hop less and the trainer's own key."""

    # Memory lease (fusion-cli #168 contract): per-training max memory lease
    # (GB) requested from fusion-mlx when co-tenant inference shares the box.
    # 0 = no config knob (env FUSION_TRAINER_LEASE_GB / FUSION_TRAINER_MEMORY_LEASE
    # keep authority). When >0 and the env override is unset, the value is
    # applied via lease.apply_config_lease — the engine stays the memory
    # authority: a denied/queued lease fails open and training continues.
    max_lease_gb: float = 0.0

    # Model-hub publish (issue #49). After a successful LoRA run, the produced
    # adapter is registered to fusion-model-hub via POST /api/v1/models
    # (model_type=lora). Off by default — opt-in via publish_adapter=True.
    hub_url: str = field(default_factory=_default_hub_url)
    """fusion-model-hub API base URL. Default gateway :11432 (proxies /api/v1/*).
    Overridable via FUSION_MODEL_HUB_URL env var."""

    hub_api_key: str = field(default_factory=_default_hub_api_key)
    """API key for model-hub (Authorization: Bearer ...). Empty = no auth.
    Must be a hub-issued fmh-* key when talking to the hub directly —
    the gateway admin key is a different trust domain (401 by design).
    Overridable via FUSION_MODEL_HUB_API_KEY env var."""

    publish_adapter: bool = False
    """Publish the trained LoRA adapter to fusion-model-hub on completion.
    Off by default — set True (or via YAML) to enable. Failures warn loudly
    but do NOT block the training result (fail-visible, never silent)."""

    def __post_init__(self):
        # E2 (round-2 audit): two runs without --run-name both resolved to
        # checkpoints/sft_default, so the second overwrote the first's
        # adapter_config.json / staged_data / logs. Append a short uuid suffix
        # when no run_name is given so each unnamed run gets a unique dir.
        # (Real adapter weights live in fusion-mlx's adapters/<model>/<name>/
        # which A6 already uniquifies; this is the local pointer/staging dir.)
        import uuid

        if not self.sft.output_dir:
            base = self.sft.run_name or "sft_default"
            suffix = "" if self.sft.run_name else "_" + uuid.uuid4().hex[:8]
            self.sft.output_dir = os.path.join(
                self.cache_path, "checkpoints", f"{base}{suffix}"
            )
        if not self.rlsl.output_dir:
            base = self.rlsl.run_name or "rlsl_default"
            suffix = "" if self.rlsl.run_name else "_" + uuid.uuid4().hex[:8]
            self.rlsl.output_dir = os.path.join(
                self.cache_path, "checkpoints", f"{base}{suffix}"
            )
        # issue #75: "policy_gradient" is the honest alias for the GRPO
        # backend — normalize to the internal "grpo" value so every
        # backend dispatch stays single-sourced.
        if self.rlsl.grpo_backend == "policy_gradient":
            self.rlsl.grpo_backend = "grpo"
        if self.rlsl.request_timeout <= 0:
            raise ValueError("rlsl.request_timeout must be greater than zero")
        if self.rlsl.on_rollout_failure not in ("abort", "retry", "skip"):
            raise ValueError("rlsl.on_rollout_failure must be abort, retry, or skip")
