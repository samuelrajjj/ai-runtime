import unittest

from pathlib import Path

from ai_runtime.planning.native import (
    ProjectionConfig,
    parse_memory_projection,
    build_projection_args,
)


class TestNativeProjection(unittest.TestCase):

    def test_parse_projection(self):
        # Synthetic memory values
        output = """
Vulkan0 2500 180 300
Host 200 0 50
"""

        devices = parse_memory_projection(output)

        self.assertEqual(len(devices), 2)

        self.assertEqual(
            devices[0].total_mib,
            2980,
        )

        self.assertEqual(
            devices[1].total_mib,
            250,
        )

    def test_missing_host(self):
        with self.assertRaises(ValueError):
            parse_memory_projection(
                "Vulkan0 2500 180 300"
            )

    def test_invalid_output(self):
        with self.assertRaises(ValueError):
            parse_memory_projection(
                "Invalid memory output"
            )

    def test_duplicate_device(self):
        with self.assertRaises(ValueError):
            parse_memory_projection(
                "Host 100 0 20\n"
                "Host 100 0 20\n"
            )

    def test_command_arguments(self):
        config = ProjectionConfig(
            context_length=8192,
            gpu_layers=16,
        )

        args = build_projection_args(
            Path("model.gguf"),
            config,
        )

        self.assertEqual(
            args[args.index("-c") + 1],
            "8192",
        )

        self.assertEqual(
            args[args.index("-ngl") + 1],
            "16",
        )

    def test_invalid_micro_batch(self):
        config = ProjectionConfig(
            batch_size=128,
            micro_batch_size=512,
        )

        with self.assertRaises(ValueError):
            build_projection_args(
                Path("model.gguf"),
                config,
            )


if __name__ == "__main__":
    unittest.main()