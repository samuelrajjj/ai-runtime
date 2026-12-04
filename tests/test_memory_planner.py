import unittest

from ai_runtime.planning.memory import (
    MIB,
    GIB,
    MemoryBudget,
    estimate_memory,
    assess_compatibility,
)


SUMMARY = {
    "architecture": "qwen35",
    "context_length": 262144,
    "layer_count": 32,
    "full_attention_interval": 4,
    "kv_heads": 4,
    "key_length": 256,
    "value_length": 256,
    "ssm_conv_kernel": 4,
    "ssm_state_size": 128,
    "ssm_group_count": 16,
    "ssm_inner_size": 4096,
    "tensor_data_bytes": 2729969664,
}


class TestMemoryPlanner(unittest.TestCase):

    def test_attention_layers(self):
        result = estimate_memory(SUMMARY, 4096)

        self.assertEqual(result.attention_layers, 8)
        self.assertEqual(result.recurrent_layers, 24)

    def test_kv_cache(self):
        result = estimate_memory(SUMMARY, 4096)

        self.assertEqual(
            result.kv_cache_bytes,
            128 * MIB,
        )

    def test_recurrent_state(self):
        result = estimate_memory(SUMMARY, 4096)

        self.assertEqual(
            result.recurrent_state_bytes,
            52690944,
        )

    def test_context_scaling(self):
        first = estimate_memory(SUMMARY, 4096)
        second = estimate_memory(SUMMARY, 8192)

        self.assertEqual(
            second.kv_cache_bytes,
            first.kv_cache_bytes * 2,
        )

        self.assertEqual(
            first.recurrent_state_bytes,
            second.recurrent_state_bytes,
        )

    def test_invalid_context(self):
        with self.assertRaises(ValueError):
            estimate_memory(SUMMARY, 300000)

    def test_unsupported_architecture(self):
        summary = {
            **SUMMARY,
            "architecture": "unknown",
        }

        with self.assertRaises(ValueError):
            estimate_memory(summary, 4096)

    def test_within_budget(self):
        estimate = estimate_memory(SUMMARY, 4096)

        budget = MemoryBudget(
            device="Vulkan0",
            available_bytes=7 * GIB,
            reserve_bytes=GIB,
            usable_bytes=6 * GIB,
        )

        result = assess_compatibility(
            estimate, budget
        )

        self.assertEqual(
            result.status,
            "within_estimated_budget",
        )

    def test_exceeds_budget(self):
        estimate = estimate_memory(SUMMARY, 4096)

        budget = MemoryBudget(
            device="CPU",
            available_bytes=2 * GIB,
            reserve_bytes=GIB,
            usable_bytes=GIB,
        )

        result = assess_compatibility(
            estimate, budget
        )

        self.assertEqual(
            result.status,
            "exceeds_budget",
        )


if __name__ == "__main__":
    unittest.main()