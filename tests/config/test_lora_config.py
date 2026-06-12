from types import SimpleNamespace

import pytest

from vllm import envs
from vllm.config.lora import LoRAConfig


def test_dual_stream_allows_fully_sharded_lora_for_tp1(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_LORA_ENABLE_DUAL_STREAM", True)
    lora_config = LoRAConfig(fully_sharded_loras=True)
    parallel_config = SimpleNamespace(tensor_parallel_size=1)

    lora_config.verify_with_parallel_config(parallel_config)

    assert envs.VLLM_LORA_ENABLE_DUAL_STREAM is True


def test_dual_stream_disables_fully_sharded_lora_for_tp_gt_one(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_LORA_ENABLE_DUAL_STREAM", True)
    lora_config = LoRAConfig(fully_sharded_loras=True)
    parallel_config = SimpleNamespace(tensor_parallel_size=2)

    lora_config.verify_with_parallel_config(parallel_config)

    assert envs.VLLM_LORA_ENABLE_DUAL_STREAM is False


def test_live_materialized_lora_requires_single_lora():
    with pytest.raises(ValueError, match="live_materialized_lora requires max_loras=1"):
        LoRAConfig(live_materialized_lora=True, max_loras=2)


def test_live_materialized_lora_rejects_tp_gt_one():
    lora_config = LoRAConfig(live_materialized_lora=True, max_loras=1)
    parallel_config = SimpleNamespace(tensor_parallel_size=2)

    with pytest.raises(ValueError, match="live_materialized_lora currently requires TP=1"):
        lora_config.verify_with_parallel_config(parallel_config)


def test_live_materialized_lora_affects_hash():
    regular_config = LoRAConfig(max_loras=1)
    live_config = LoRAConfig(max_loras=1, live_materialized_lora=True)

    assert regular_config.compute_hash() != live_config.compute_hash()


def test_live_materialized_lora_disables_dual_stream(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_LORA_ENABLE_DUAL_STREAM", True)

    LoRAConfig(max_loras=1, live_materialized_lora=True)

    assert envs.VLLM_LORA_ENABLE_DUAL_STREAM is False
