import unittest

from ai_runtime.hardware.gpu import (
    parse_vulkan_devices,
)


class TestGPUDiscovery(unittest.TestCase):

    def test_vulkan_device(self):
        output = """
ggml_vulkan: 0 = AMD Radeon Graphics (radv) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 0 | matrix cores: none

Available devices:
  Vulkan0: AMD Radeon Graphics (8423 MiB, 6937 MiB free)
"""

        devices = parse_vulkan_devices(output)

        self.assertEqual(len(devices), 1)

        gpu = devices[0]

        self.assertEqual(gpu.device_id, "Vulkan0")

        self.assertEqual(
            gpu.total_memory_bytes,
            8423 * 1024 ** 2,
        )

        self.assertIsNotNone(gpu.capabilities)

        self.assertTrue(
            gpu.capabilities.unified_memory
        )

        self.assertTrue(
            gpu.capabilities.fp16
        )

        self.assertFalse(
            gpu.capabilities.bf16
        )

        self.assertEqual(
            gpu.capabilities.subgroup_size,
            64,
        )

    def test_no_devices(self):
        self.assertEqual(
            parse_vulkan_devices("Available devices:\n"),
            [],
        )

    def test_missing_capabilities(self):
        output = """
Available devices:
  Vulkan0: Test GPU (4096 MiB, 2048 MiB free)
"""

        devices = parse_vulkan_devices(output)

        self.assertEqual(len(devices), 1)
        self.assertIsNone(devices[0].capabilities)


if __name__ == "__main__":
    unittest.main()