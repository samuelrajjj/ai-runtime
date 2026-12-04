import unittest

from pathlib import Path

from ai_runtime.inference.server import (
    InferenceConfig,
    build_server_args,
    find_available_port,
)

from ai_runtime.planning.native import (
    ProjectionConfig,
)


class TestInferenceServer(unittest.TestCase):

    def test_server_arguments(self):
        config = InferenceConfig()

        args = build_server_args(
            Path("model.gguf"),
            config,
            port=12345,
            alias="test-model",
        )

        self.assertEqual(
            args[args.index("--host") + 1],
            "127.0.0.1",
        )

        self.assertEqual(
            args[args.index("--port") + 1],
            "12345",
        )

        self.assertEqual(
            args[args.index("--fit") + 1],
            "off",
        )

    def test_cpu_only(self):
        config = InferenceConfig(
            projection=ProjectionConfig(
                gpu_layers=0
            ),
            device="none",
        )

        args = build_server_args(
            Path("model.gguf"),
            config,
            port=12345,
            alias="test-model",
        )

        self.assertEqual(
            args[args.index("--device") + 1],
            "none",
        )

        self.assertIn(
            "--no-op-offload",
            args,
        )

    def test_invalid_threads(self):
        config = InferenceConfig(
            threads=0
        )

        with self.assertRaises(ValueError):
            build_server_args(
                Path("model.gguf"),
                config,
                port=12345,
                alias="test-model",
            )

    def test_available_port(self):
        port = find_available_port()

        self.assertGreater(port, 0)
        self.assertLessEqual(port, 65535)


if __name__ == "__main__":
    unittest.main()