# RFC-012 stages 3a/3b (issue #170): ROI veto + qualified episode ingest.
# Negative fixtures from the acceptance list: same task different file
# versions, post-error new-file dependency, withdrawn consent, unredacted
# fields — all rejected on export.

import json

import pytest

from fusion_trainer.dataset.episode_ingest import (
    EpisodeIngestError,
    build_dpo_pairs,
    export_batch,
    load_episode_manifest,
    prefix_key,
    qualified_sft,
    split_train_holdout,
    verify_episode,
)
from fusion_trainer.promotion import gate_promotion, roi_veto


def _ep(**over):
    base = {
        "schema_version": 1,
        "episode_id": "e1",
        "task_id": "t1",
        "task_family": "xlsx",
        "domain": "office",
        "outcome": "pass",
        "prompt": "do the thing",
        "messages": [
            {"role": "user", "content": "do the thing"},
            {"role": "assistant", "content": "done"},
        ],
        "final_diff": "+fixed",
        "test_exit": 0,
        "protocol_clean": True,
        "waste": 0.05,
        "degraded": False,
        "tainted": False,
        "permission_denied": False,
        "redaction_confirmed": True,
        "consent_withdrawn": False,
        "trimmed": False,
        "tools": [{"name": "office_execute"}],
        "file_versions": {"sales.xlsx": "h1"},
        "permission_context": "rw:workdir",
        "files_read": ["sales.xlsx"],
        "pair_group_id": "g1",
    }
    base.update(over)
    return base


def _write_manifest(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


class TestVerifyEpisode:
    def test_clean_pass_verifiable(self):
        ok, reason = verify_episode(_ep())
        assert ok and reason == ""

    def test_pass_requires_real_diff(self):
        ok, reason = verify_episode(_ep(final_diff=""))
        assert not ok and reason == "missing_diff"

    def test_pass_requires_test_exit_zero(self):
        ok, reason = verify_episode(_ep(test_exit=1))
        assert not ok and reason == "test_not_passing"

    def test_waste_over_budget(self):
        ok, reason = verify_episode(_ep(waste=0.20))
        assert not ok and reason == "waste_over_budget"

    def test_degraded_rejected(self):
        ok, reason = verify_episode(_ep(degraded=True))
        assert not ok and reason == "degraded"

    def test_unredacted_rejected(self):
        ok, reason = verify_episode(_ep(redaction_confirmed=False))
        assert not ok and reason == "redaction_not_confirmed"

    def test_withdrawn_consent_rejected(self):
        ok, reason = verify_episode(_ep(consent_withdrawn=True))
        assert not ok and reason == "consent_withdrawn"

    def test_tainted_rejected(self):
        ok, reason = verify_episode(_ep(tainted=True))
        assert not ok and reason == "tainted"

    def test_trim_without_replay_keeps_original_evidence(self):
        # Trimmed episode without a verified pre-cut snapshot replay never
        # exports — no synthesized "did it right the first time".
        ok, reason = verify_episode(_ep(trimmed=True, replay_verified=False))
        assert not ok and reason == "trim_not_replayed"

    def test_trim_with_replay_verified_ok(self):
        ok, _ = verify_episode(_ep(trimmed=True, replay_verified=True))
        assert ok


class TestDpoPairing:
    def test_same_group_different_prefix_not_paired(self):
        # Same pair_group_id does NOT imply same prefix — byte-identical
        # normalized prefixes required (same task, different file versions).
        chosen = _ep()
        rejected = _ep(outcome="fail", file_versions={"sales.xlsx": "h2"})
        pairs = build_dpo_pairs([chosen, rejected])
        assert pairs == []

    def test_same_prefix_pairs(self):
        chosen = _ep()
        rejected = _ep(outcome="fail", final_diff="", test_exit=1)
        pairs = build_dpo_pairs([chosen, rejected])
        assert len(pairs) == 1
        assert pairs[0]["prefix_key"] == prefix_key(chosen)

    def test_post_error_new_file_dependency_excluded(self):
        chosen = _ep()
        rejected = _ep(
            outcome="fail",
            final_diff="",
            test_exit=1,
            files_read=["sales.xlsx", "new_config.json"],
        )
        pairs = build_dpo_pairs([chosen, rejected])
        assert pairs == []

    def test_length_ratio_over_three_excluded(self):
        chosen = _ep()
        rejected = _ep(
            outcome="fail",
            final_diff="",
            test_exit=1,
            messages=[
                {"role": "user", "content": "do the thing"},
                {"role": "assistant", "content": "x" * 900},
            ],
        )
        pairs = build_dpo_pairs([chosen, rejected])
        assert pairs == []

    def test_duplicate_pairs_deduped(self):
        chosen = _ep()
        rejected = _ep(outcome="fail", final_diff="", test_exit=1)
        rejected2 = _ep(episode_id="e3", outcome="fail", final_diff="", test_exit=1)
        pairs = build_dpo_pairs([chosen, rejected, rejected2])
        assert len(pairs) == 1

    def test_family_deduped(self):
        chosen = _ep()
        rejected = _ep(outcome="fail", final_diff="", test_exit=1)
        chosen2 = _ep(episode_id="e3", task_id="t2", pair_group_id="g2")
        rejected2 = _ep(
            episode_id="e4",
            task_id="t2",
            outcome="fail",
            final_diff="",
            test_exit=1,
            pair_group_id="g2",
        )
        pairs = build_dpo_pairs([chosen, rejected, chosen2, rejected2])
        assert len(pairs) == 1

    def test_over_target_length_excluded(self):
        long_text = "x" * 6000
        chosen = _ep(
            messages=[
                {"role": "user", "content": long_text},
                {"role": "assistant", "content": "done"},
            ],
        )
        rejected = _ep(
            outcome="fail",
            final_diff="",
            test_exit=1,
            messages=[
                {"role": "user", "content": long_text},
                {"role": "assistant", "content": "y" * 6000},
            ],
        )
        pairs = build_dpo_pairs([chosen, rejected], max_pair_tokens=1024)
        assert pairs == []


class TestSplit:
    def test_same_family_never_crosses(self):
        items = [{"task_family": "xlsx", "task_id": f"t{i}", "v": i} for i in range(10)]
        train, holdout = split_train_holdout(items)
        fams_train = {i["task_family"] for i in train}
        fams_hold = {i["task_family"] for i in holdout}
        assert not (fams_train & fams_hold)
        assert len(train) + len(holdout) == 10

    def test_split_deterministic(self):
        items = [{"task_family": f"f{i}", "task_id": f"t{i}"} for i in range(20)]
        a = split_train_holdout(items)
        b = split_train_holdout(list(reversed(items)))
        assert [i["task_id"] for i in a[0]] == [i["task_id"] for i in b[0]]


class TestExportBatch:
    def _qualified_volume(self, n_sft=200, n_dpo=100):
        sft = [
            _ep(
                episode_id=f"s{i}",
                task_id=f"st{i}",
                task_family=f"sft-fam-{i}",
                domain="office",
            )
            for i in range(n_sft)
        ]
        dpo = []
        for i in range(n_dpo):
            # 100 distinct task families inside ONE domain: family dedupe
            # keeps one pair per family, thresholds are per domain.
            chosen = _ep(
                episode_id=f"c{i}",
                task_id=f"dt{i}",
                task_family=f"dpo-fam-{i}",
                domain="office",
                prompt=f"office task variant {i}",
                pair_group_id=f"gp{i}",
            )
            rejected = _ep(
                episode_id=f"r{i}",
                task_id=f"dt{i}",
                task_family=f"dpo-fam-{i}",
                domain="office",
                prompt=f"office task variant {i}",
                outcome="fail",
                final_diff="",
                test_exit=1,
                pair_group_id=f"gp{i}",
            )
            dpo.extend([chosen, rejected])
        return sft, dpo

    def test_batch_export_gates_and_hashes(self, tmp_path):
        sft, dpo = self._qualified_volume()
        recs = sft + dpo
        samples = qualified_sft(recs)
        pairs = build_dpo_pairs(recs)
        manifest = export_batch(samples, pairs, tmp_path / "batch")
        assert manifest["gates"]["passed"] is True
        # ~75% of each qualified set lands in train (family-level split).
        assert manifest["splits"]["sft_train"] >= 120
        assert manifest["splits"]["dpo_train"] >= 60

    def test_below_threshold_blocked(self, tmp_path):
        sft = [_ep(episode_id=f"s{i}", task_id=f"st{i}") for i in range(10)]
        manifest_records = sft
        with pytest.raises(EpisodeIngestError, match="export blocked"):
            export_batch(qualified_sft(manifest_records), [], tmp_path / "b2")

    def test_replay_reproduces_identical_manifest(self, tmp_path):
        sft, dpo = self._qualified_volume()
        recs = sft + dpo
        samples = qualified_sft(recs)
        pairs = build_dpo_pairs(recs)
        m1 = export_batch(samples, pairs, tmp_path / "run1")
        # Replay into a clean directory from the same inputs.
        m2 = export_batch(samples, pairs, tmp_path / "run2")
        assert (
            m1["files"]["sft_batch.jsonl"]["sha256"]
            == m2["files"]["sft_batch.jsonl"]["sha256"]
        )
        assert (
            m1["files"]["dpo_batch.jsonl"]["sha256"]
            == m2["files"]["dpo_batch.jsonl"]["sha256"]
        )
        assert m1 == m2

    def test_anchor_mixing_75_25(self, tmp_path):
        sft, dpo = self._qualified_volume()
        recs = sft + dpo
        samples = qualified_sft(recs)
        pairs = build_dpo_pairs(recs)
        anchor = [
            {
                "messages": [{"role": "user", "content": "anchor"}],
                "task_id": f"a{i}",
                "task_family": f"adom{i}",
            }
            for i in range(50)
        ]
        manifest = export_batch(samples, pairs, tmp_path / "b3", anchor_sft=anchor)
        sft_train = manifest["splits"]["sft_train"]
        assert manifest["splits"]["sft_final"] == sft_train + min(
            50, int(sft_train * 0.25 / 0.75)
        )


class TestLoadManifest:
    def test_load_and_digest(self, tmp_path):
        p = _write_manifest(
            tmp_path / "eps.jsonl", [_ep(), _ep(episode_id="e2", outcome="fail")]
        )
        records, digest = load_episode_manifest(p)
        assert len(records) == 2
        assert len(digest) == 64

    def test_bad_schema_skipped(self, tmp_path):
        p = tmp_path / "eps.jsonl"
        p.write_text(
            json.dumps(_ep())
            + "\n"
            + json.dumps({"schema_version": 99})
            + "\n"
            + "not json\n",
            encoding="utf-8",
        )
        records, _ = load_episode_manifest(p)
        assert len(records) == 1

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(EpisodeIngestError, match="not found"):
            load_episode_manifest(tmp_path / "nope.jsonl")


class TestRoiVeto:
    def _cand(self, passed=30, total=30):
        return {"passed": passed, "total": total}

    def test_inconclusive_blocks_statistical_pass(self):
        # Acceptance: ROI INCONCLUSIVE blocks promotion even when the
        # statistical gate alone would pass.
        decision = gate_promotion(
            self._cand(),
            {"passed": 10, "total": 30},
            min_n=30,
            roi={"verdict": "INCONCLUSIVE"},
        )
        assert decision["promoted"] is False
        assert decision["roi_veto"]["verdict"] == "INCONCLUSIVE"

    def test_reject_blocks(self):
        decision = gate_promotion(
            self._cand(),
            {"passed": 10, "total": 30},
            min_n=30,
            roi={"verdict": "REJECT"},
        )
        assert decision["promoted"] is False

    def test_promote_with_in_band_metrics_allows(self):
        roi = {
            "verdict": "PROMOTE",
            "pass_rate_delta_pp": 5.0,
            "tprt_compute_regression": 0.02,
            "anchor_ppl_delta": 0.05,
            "waste": 0.10,
        }
        decision = gate_promotion(
            self._cand(), {"passed": 10, "total": 30}, min_n=30, roi=roi
        )
        assert decision["promoted"] is True
        assert "roi_veto" not in decision

    def test_promote_with_out_of_band_metrics_fails_closed(self):
        roi = {"verdict": "PROMOTE", "pass_rate_delta_pp": 0.5}
        veto = roi_veto(roi)
        assert veto is not None and "pass_rate_delta_pp" in veto["reason"]

    def test_missing_roi_does_not_block_legacy_callers(self):
        decision = gate_promotion(self._cand(), {"passed": 10, "total": 30}, min_n=30)
        assert decision["promoted"] is True
