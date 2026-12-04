import json
import unittest

from pathlib import Path

from ai_runtime.benchmarking.native import (
    BenchmarkConfig,
    build_benchmark_args,
    parse_benchmark_results,
)


class TestBenchmarking(unittest.TestCase):

    def setUp(self):

        self.config = BenchmarkConfig()

        self.data = [
            {
                "n_prompt": 512,
                "n_gen": 0,
                "avg_ts": 100.0,
                "stddev_ts": 2.0,
                "samples_ts": [
                    98.0, 100.0, 102.0
                ],
            },
            {
                "n_prompt": 0,
                "n_gen": 128,
                "avg_ts": 10.0,
                "stddev_ts": 0.5,
                "samples_ts": [
                    9.5, 10.0, 10.5
                ],
            },
        ]

    def test_parse_results(self):

        measurements, raw = (
            parse_benchmark_results(
                json.dumps(self.data),
                self.config,
            )
        )

        self.assertEqual(len(measurements), 2)

        self.assertEqual(
            measurements[0].workload,
            "pp",
        )

        self.assertEqual(
            measurements[1].workload,
            "tg",
        )

        self.assertEqual(
            measurements[0]
            .average_tokens_per_second,
            100.0,
        )

    def test_variation(self):

        measurements, _ = (
            parse_benchmark_results(
                json.dumps(self.data),
                self.config,
            )
        )

        self.assertAlmostEqual(
            measurements[0]
            .coefficient_of_variation,
            0.02,
        )

    def test_incomplete_results(self):

        with self.assertRaises(ValueError):

            parse_benchmark_results(
                json.dumps(self.data[:1]),
                self.config,
            )

    def test_invalid_throughput(self):

        self.data[0]["avg_ts"] = 0

        with self.assertRaises(ValueError):

            parse_benchmark_results(
                json.dumps(self.data),
                self.config,
            )

    def test_cpu_only_arguments(self):

        config = BenchmarkConfig(
            cpu_only=True,
            gpu_layers=0,
        )

        args = build_benchmark_args(
            Path("model.gguf"),
            config,
        )

        self.assertEqual(
            args[args.index("--device") + 1],
            "none",
        )

        self.assertEqual(
            args[args.index("--no-op-offload") + 1],
            "1",
        )

    def test_invalid_batch(self):

        config = BenchmarkConfig(
            batch_size=128,
            micro_batch_size=512,
        )

        with self.assertRaises(ValueError):

            build_benchmark_args(
                Path("model.gguf"),
                config,
            )


if __name__ == "__main__":
    unittest.main()