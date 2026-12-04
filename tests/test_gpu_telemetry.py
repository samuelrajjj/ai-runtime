import tempfile
import unittest

from pathlib import Path

from ai_runtime.monitoring.gpu import (
    AMDGPULinuxProvider,
    MetricAccumulator,
    read_optional_int,
    read_optional_percent,
)


class TestGPUTelemetry(unittest.TestCase):

    def test_missing_metric(self):

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / "missing"

            self.assertIsNone(
                read_optional_int(path)
            )

    def test_invalid_metric(self):

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / "metric"

            path.write_text("invalid")

            self.assertIsNone(
                read_optional_int(path)
            )

            path.write_text("101")

            self.assertIsNone(
                read_optional_percent(path)
            )

    def test_amd_provider(self):

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp)

            (path / "gpu_busy_percent").write_text(
                "75"
            )

            (path / "mem_info_vram_used").write_text(
                "1048576"
            )

            provider = AMDGPULinuxProvider(
                path
            )

            sample = provider.sample()

            self.assertEqual(
                sample.utilization_percent,
                75,
            )

            self.assertEqual(
                sample.vram_used_bytes,
                1048576,
            )

            self.assertIsNone(
                sample.gtt_used_bytes
            )

    def test_metric_accumulator(self):

        accumulator = MetricAccumulator()

        for value in (None, 20, 80, 50):
            accumulator.add(value)

        result = accumulator.summarize()

        self.assertEqual(result.sample_count, 3)

        self.assertEqual(result.initial, 20)

        self.assertEqual(result.final, 50)

        self.assertEqual(result.peak, 80)

        self.assertEqual(result.average, 50)

    def test_empty_accumulator(self):

        result = MetricAccumulator().summarize()

        self.assertEqual(result.sample_count, 0)

        self.assertIsNone(result.average)

        self.assertIsNone(result.peak)


if __name__ == "__main__":
    unittest.main()