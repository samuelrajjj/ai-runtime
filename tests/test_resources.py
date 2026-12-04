import os
import time
import unittest

from ai_runtime.monitoring.resources import (
    ResourceSample,
    ResourceAccumulator,
    ResourceMonitor,
    calculate_cpu_utilization,
    counter_difference,
)


def make_sample(
    timestamp: float,
    cpu_seconds: float,
    rss: int,
    available: int,
) -> ResourceSample:

    return ResourceSample(
        timestamp=timestamp,
        process_cpu_seconds=cpu_seconds,
        process_rss_bytes=rss,
        system_available_bytes=available,
        per_cpu_percent=(20.0, 50.0),
        swap_in_bytes=0,
        swap_out_bytes=0,
    )


class TestResources(unittest.TestCase):

    def test_cpu_utilization(self):

        first = make_sample(
            0, 0, 100, 1000
        )

        last = make_sample(
            2, 6, 200, 900
        )

        self.assertEqual(
            calculate_cpu_utilization(
                first, last
            ),
            300.0,
        )

    def test_peak_memory(self):

        accumulator = ResourceAccumulator()

        accumulator.add(
            make_sample(0, 0, 100, 1000)
        )

        accumulator.add(
            make_sample(1, 2, 500, 600)
        )

        accumulator.add(
            make_sample(2, 4, 300, 800)
        )

        summary = accumulator.summarize()

        self.assertEqual(
            summary.peak_rss_bytes,
            500,
        )

        self.assertEqual(
            summary.final_rss_bytes,
            300,
        )

        self.assertEqual(
            summary.minimum_available_ram_bytes,
            600,
        )

        self.assertEqual(
            summary.sample_count,
            3,
        )

    def test_empty_accumulator(self):

        accumulator = ResourceAccumulator()

        self.assertIsNone(
            accumulator.summarize()
        )

    def test_counter_difference(self):

        self.assertEqual(
            counter_difference(100, 200),
            100,
        )

        self.assertIsNone(
            counter_difference(None, 200)
        )

        self.assertIsNone(
            counter_difference(200, 100)
        )

    def test_invalid_interval(self):

        with self.assertRaises(ValueError):
            ResourceMonitor(
                os.getpid(),
                interval=0,
            )

    def test_live_monitor(self):

        with ResourceMonitor(
            os.getpid(),
            interval=0.05,
        ) as monitor:

            time.sleep(0.15)

        self.assertIsNone(monitor.error)

        self.assertIsNotNone(
            monitor.summary
        )

        self.assertGreater(
            monitor.summary.sample_count,
            0,
        )

        self.assertGreater(
            monitor.summary.peak_rss_bytes,
            0,
        )


if __name__ == "__main__":
    unittest.main()