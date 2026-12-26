from __future__ import annotations

import hashlib
import json
import logging
from copy import deepcopy
from pathlib import Path
from typing import Any

from ..config import TrainerConfig
from ..mlx_client import MLXFineTuneClient
from ..rlsl.grpo import GRPOTrainer
from .evaluation import JointEvaluator, run_effect_smoke
from .prompt_stage import run_prompt_stage
from .spec import resolve_spec
from .state import (
    adapter_weight_sha256,
    validate_resume_state,
    validate_state,
    write_json_atomic,
)

logger = logging.getLogger(__name__)


class JointRunner:
    def __init__(
        self,
        spec_path: Path,
        output_dir: Path,
        *,
        client: MLXFineTuneClient | None = None,
    ):
        self.spec_path = Path(spec_path).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.client = client
        self._owns_client = client is None
        self._client_closed = False
        self.resolved: dict[str, Any] = {}

    def _resolve(self, *, allow_model_download: bool = False) -> dict:
        from .spec import load_spec

        return resolve_spec(
            load_spec(self.spec_path),
            spec_path=self.spec_path,
            allow_model_download=allow_model_download,
        )

    def validate(self, *, allow_model_download: bool = False) -> dict:
        return self._resolve(allow_model_download=allow_model_download)

    def run(
        self,
        *,
        resume: bool = False,
        approve_real_model: bool = False,
        expected_model_id: str = "",
        allow_model_download: bool = False,
    ) -> dict:
        if not approve_real_model:
            raise ValueError("real joint execution requires --approve-real-model")
        if not expected_model_id:
            raise ValueError("real joint execution requires --expected-model-id")
        try:
            self.resolved = self._resolve(allow_model_download=allow_model_download)
            if expected_model_id != self.resolved["base_model"]:
                raise ValueError("expected model id does not match the joint spec")
            state_path = self.output_dir / "state.json"
            if (
                self.output_dir.exists()
                and any(self.output_dir.iterdir())
                and not resume
            ):
                raise ValueError("nonempty joint output directory requires --resume")
            self.output_dir.mkdir(parents=True, exist_ok=True)
            if resume:
                if not state_path.is_file():
                    raise ValueError("resume requires an existing state.json")
                state = json.loads(state_path.read_text())
                first_round = state.get("rounds_completed", 0) + 1
                validate_resume_state(
                    state, self.resolved, expected_next_round=first_round
                )
                previous_status = state["status"]
            else:
                state = self._base_state()
                write_json_atomic(self.output_dir / "spec.resolved.json", self.resolved)
                write_json_atomic(state_path, state)
                first_round = 1
                previous_status = "completed_rejected"
            self._verify_model(expected_model_id)
            self._require_adapter_execution_identity(
                state["incumbent"].get("adapter_path", "")
            )
            accepted = state["committed_round"] > 0
            for round_number in range(first_round, self.resolved["rounds"] + 1):
                try:
                    outcome = self._run_round(round_number, state)
                except Exception as exc:
                    self._write_failed_summary(state, round_number, exc)
                    raise
                accepted = accepted or outcome["status"] == "completed_accepted"
                state["status"] = (
                    "completed_accepted" if accepted else "completed_rejected"
                )
                state["rounds_completed"] = round_number
                write_json_atomic(state_path, state)
            summary = {
                "status": "completed_accepted" if accepted else "completed_rejected",
                "committed_round": state["committed_round"],
                "rounds_completed": state["rounds_completed"],
                "final_incumbent": deepcopy(state["incumbent"]),
                "model": self.resolved["base_model"],
                "model_snapshot": self.resolved["model_snapshot"],
            }
            write_json_atomic(self.output_dir / "summary.json", summary)
            logger.info(
                "Joint run %s committed_round=%d rounds_completed=%d",
                summary["status"],
                state["committed_round"],
                state["rounds_completed"],
            )
            return summary
        finally:
            self.close()

    def close(self) -> None:
        if not self._owns_client or self._client_closed:
            return
        self._client_closed = True
        if self.client is not None:
            self.client.close()
            logger.info("Closed runner-owned MLX client")

    def _write_failed_summary(
        self, state: dict, round_number: int, error: Exception
    ) -> None:
        evidence_path = (
            self.output_dir / "rounds" / f"{round_number:04d}" / "round.json"
        )
        evidence = {}
        if evidence_path.is_file():
            evidence = json.loads(evidence_path.read_text())
        summary = {
            "status": "failed",
            "stage": evidence.get("stage", "unknown"),
            "error": str(error),
            "failed_round": round_number,
            "committed_round": state["committed_round"],
            "rounds_completed": state["rounds_completed"],
            "final_incumbent": deepcopy(state["incumbent"]),
            "model": self.resolved["base_model"],
            "model_snapshot": self.resolved["model_snapshot"],
        }
        write_json_atomic(self.output_dir / "summary.json", summary)
        state["status"] = "failed"
        state["failed_round"] = round_number
        write_json_atomic(self.output_dir / "state.json", state)
        logger.error(
            "Joint run failed at round=%d stage=%s; committed_round=%d",
            round_number,
            summary["stage"],
            state["committed_round"],
        )

    def _base_state(self) -> dict:
        prompt = self.resolved["incumbent_prompt"]
        initial_adapter_path = self.resolved.get("initial_adapter_path", "")
        if initial_adapter_path:
            raise ValueError(
                "initial_adapter_path requires upstream adapter content identity "
                "verification; see fusion-mlx#2018"
            )
        return {
            "schema_version": 1,
            "experiment_id": self.resolved["experiment_id"],
            "base_model": self.resolved["base_model"],
            "model_snapshot": self.resolved["model_snapshot"],
            "model_hashes": deepcopy(self.resolved["model_hashes"]),
            "source_spec_sha256": self.resolved["source_spec_sha256"],
            "split_sha256": deepcopy(self.resolved["split_sha256"]),
            "committed_round": 0,
            "rounds_completed": 0,
            "rounds": self.resolved["rounds"],
            "status": "completed_rejected",
            "anchor_levels": {},
            "incumbent": self._pair(prompt, ""),
        }

    @staticmethod
    def _pair(prompt: str, adapter_path: str) -> dict:
        return {
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "adapter_path": adapter_path,
            "adapter_weight_sha256": adapter_weight_sha256(adapter_path),
        }

    def _verify_model(self, model_id: str) -> None:
        if self.client is None:
            self.client = MLXFineTuneClient(port=self.resolved["mlx_port"])
        self.client.verify_model_loaded(model_id)
        logger.info("Verified loaded joint base model %s", model_id)

    def _require_adapter_execution_identity(self, adapter_path: str) -> None:
        if not adapter_path:
            return
        verifier = getattr(self.client, "verify_adapter_execution_identity", None)
        if not callable(verifier):
            raise RuntimeError(
                "adapter execution requires upstream content identity verification; "
                "loaded paths alone are insufficient (fusion-mlx#2018)"
            )
        expected = adapter_weight_sha256(adapter_path)
        try:
            identity = verifier(adapter_path, expected)
        except Exception as exc:
            raise RuntimeError(
                "adapter execution content identity verification failed "
                "(fusion-mlx#2018)"
            ) from exc
        if not isinstance(identity, dict) or not identity.get("verified"):
            raise RuntimeError(
                "adapter execution content identity was not verified (fusion-mlx#2018)"
            )
        if (
            Path(str(identity.get("adapter_path", ""))).resolve()
            != Path(adapter_path).resolve()
            or identity.get("adapter_weight_sha256") != expected
        ):
            raise RuntimeError(
                "adapter execution content identity does not match expected weights "
                "(fusion-mlx#2018)"
            )
        logger.info("Verified adapter execution content identity %s", adapter_path)

    def _run_round(self, round_number: int, state: dict) -> dict:
        round_dir = self.output_dir / "rounds" / f"{round_number:04d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        parent = deepcopy(state["incumbent"])
        evidence: dict[str, Any] = {
            "round": round_number,
            "parent": parent,
            "stage": "prompt",
            "status": "running",
        }
        write_json_atomic(round_dir / "round.json", evidence)
        try:
            selected = run_prompt_stage(self.client, self.resolved, parent)
            if selected["adapter_path"] != parent["adapter_path"]:
                raise RuntimeError("prompt stage changed the committed adapter")
            write_json_atomic(round_dir / "prompt.json", selected)
            evidence["prompt_stage"] = {
                "keeps": selected["keeps"],
                "retained_reason": selected.get("retained_reason", ""),
            }
            evidence["stage"] = "adapter"
            write_json_atomic(round_dir / "round.json", evidence)
            adapter_result = self._train_adapter(
                round_number, selected["prompt"], parent["adapter_path"], round_dir
            )
            evidence["adapter"] = adapter_result
            if adapter_result["status"] == "completed_rejected":
                evidence["status"] = "completed_rejected"
                evidence["reason"] = "RFT reward quality gate rejected the candidate"
                write_json_atomic(round_dir / "round.json", evidence)
                return evidence
            if adapter_result["status"] != "completed":
                raise RuntimeError(f"adapter job failed: {adapter_result['status']}")
            adapter_path = adapter_result.get("adapter_path", "")
            if not adapter_path:
                raise RuntimeError("adapter weights missing from completed RFT result")
            self._require_adapter_execution_identity(adapter_path)
            candidate = self._pair(selected["prompt"], adapter_path)
            validate_state(state, candidate=candidate)
            if self.resolved.get("effect_probe"):
                evidence["stage"] = "effect_smoke"
                write_json_atomic(round_dir / "round.json", evidence)
                smoke = run_effect_smoke(self.client, self.resolved, parent, candidate)
                write_json_atomic(round_dir / "effect_probe.json", smoke)
                evidence["effect_probe"] = {
                    "n": smoke["n"],
                    "min_differing": smoke["min_differing"],
                    "differing": smoke["differing"],
                    "passed": smoke["passed"],
                }
                if not smoke["passed"]:
                    evidence["status"] = "completed_rejected"
                    evidence["reason"] = (
                        "adapter-effect smoke rejected inert candidate: "
                        f"{smoke['differing']}/{smoke['n']} probe completions "
                        f"differ, minimum {smoke['min_differing']}"
                    )
                    evidence["stage"] = "complete"
                    write_json_atomic(round_dir / "round.json", evidence)
                    logger.info(
                        "Joint round %d rejected by effect smoke (%d/%d differ)",
                        round_number,
                        smoke["differing"],
                        smoke["n"],
                    )
                    return evidence
            evidence["stage"] = "anchor"
            write_json_atomic(round_dir / "round.json", evidence)
            if not state["anchor_levels"]:
                incumbent_anchor = JointEvaluator(
                    self.client, self.resolved
                ).score_pair(
                    parent["prompt"], parent["adapter_path"], self.resolved["anchor"]
                )
                write_json_atomic(round_dir / "incumbent_anchor.json", incumbent_anchor)
                state["anchor_levels"] = deepcopy(incumbent_anchor["by_domain"])
            evidence["stage"] = "joint"
            write_json_atomic(round_dir / "round.json", evidence)
            evaluation = JointEvaluator(self.client, self.resolved).evaluate_round(
                parent, candidate, state["anchor_levels"]
            )
            write_json_atomic(round_dir / "evaluation.json", evaluation)
            evidence["evaluation"] = {
                "decision": evaluation["decision"],
                "p": evaluation["p"],
                "delta": evaluation["delta"],
                "gate": evaluation["gate"],
                "anchor": evaluation["anchor"],
            }
            evidence["candidate"] = candidate
            if not evaluation["promoted"]:
                evidence["status"] = "completed_rejected"
                evidence["reason"] = evaluation["gate"]["reason"]
            else:
                state["incumbent"] = candidate
                state["committed_round"] = round_number
                for domain, value in evaluation["candidate_anchor"][
                    "by_domain"
                ].items():
                    state["anchor_levels"][domain] = max(
                        state["anchor_levels"].get(domain, value), value
                    )
                evidence["status"] = "completed_accepted"
                evidence["reason"] = "paired joint gate and anchor accepted candidate"
            evidence["stage"] = "complete"
            write_json_atomic(round_dir / "round.json", evidence)
            validate_state(state)
            return evidence
        except Exception as exc:
            evidence["status"] = "failed"
            evidence["error"] = str(exc)
            write_json_atomic(round_dir / "round.json", evidence)
            logger.exception(
                "Joint round %d failed without incumbent replacement", round_number
            )
            raise

    def _train_adapter(
        self, round_number: int, prompt: str, adapter_path: str, round_dir: Path
    ) -> dict:
        settings = self.resolved["adapter"]
        if adapter_path:
            self._require_adapter_execution_identity(adapter_path)
        elif settings["iterations"] > 1 and not callable(
            getattr(self.client, "verify_adapter_execution_identity", None)
        ):
            raise RuntimeError(
                "multi-iteration RFT requires prospective child execution identity "
                "verification (fusion-mlx#2018); refusing a partial child chain"
            )
        config = TrainerConfig(
            seed=self.resolved["seed"], mlx_port=self.resolved["mlx_port"]
        )
        config.sft.model = self.resolved["base_model"]
        config.sft.lora_rank = settings["lora_rank"]
        config.sft.lora_alpha = settings["lora_alpha"]
        config.dataset.max_seq_length = settings["max_seq_length"]
        config.rlsl.method = "grpo"
        config.rlsl.grpo_backend = "rft"
        config.rlsl.grpo_iterations = settings["iterations"]
        config.rlsl.group_size = settings["group_size"]
        config.rlsl.reward_top_k = settings["top_k"]
        config.rlsl.ppo_epochs = settings["ppo_epochs"]
        config.rlsl.batch_size = settings["batch_size"]
        config.rlsl.learning_rate = settings["learning_rate"]
        config.rlsl.response_length = settings["response_length"]
        config.rlsl.temperature = settings["temperature"]
        config.rlsl.top_p = settings["top_p"]
        config.rlsl.sandbox_mode = settings["reward_mode"]
        config.rlsl.reward_scale = settings["reward_scale"]
        config.rlsl.reward_alpha = settings["reward_alpha"]
        config.rlsl.init_adapter_path = adapter_path
        config.rlsl.run_name = f"{self.resolved['experiment_id']}-r{round_number:04d}"
        config.rlsl.output_dir = str(round_dir / "rft")
        dataset = [
            {
                "id": item["id"],
                "prompt": prompt + "\n\n" + item["question"],
                "answer": item["answer"],
            }
            for item in self.resolved["adapter_train"]
        ]
        trainer = GRPOTrainer(config)
        try:
            result = trainer.train(dataset)
        finally:
            trainer.close()
        write_json_atomic(round_dir / "adapter.json", result)
        if result["status"] in {"completed", "completed_rejected"}:
            counts = result.get("sample_counts", [])
            expected_counts = result.get("expected_sample_counts", [])
            failures = result.get("rollout_failures", [])
            gates = result.get("reward_gates", [])
            minimum_iterations = settings["iterations"]
            if result["status"] == "completed_rejected":
                if result.get("adapter_path") or any(
                    item.get("status") == "completed"
                    for item in result.get("iteration_adapters", [])
                ):
                    raise RuntimeError(
                        "partial child chain rejected before atomic joint promotion"
                    )
                if len(gates) != 1 or gates[0].get("promoted", True):
                    raise RuntimeError(
                        "normal RFT reward rejection must occur before the first child adapter"
                    )
                minimum_iterations = 1
            expected_by_iteration = [
                len(dataset) * settings["group_size"]
            ] * minimum_iterations
            complete = (
                len(counts) == minimum_iterations
                and counts == expected_counts == expected_by_iteration
                and failures == [0] * minimum_iterations
            )
            if not complete:
                raise RuntimeError(
                    f"incomplete RFT rollout: counts={counts}, "
                    f"expected_counts={expected_counts}, failures={failures}"
                )
        if result["status"] == "completed" and not result.get("adapter_path"):
            raise RuntimeError("adapter weights missing from completed RFT result")
        return result
