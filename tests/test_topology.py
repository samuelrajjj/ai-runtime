import struct
import unittest

from ai_runtime.hardware.topology import (
    parse_cpu_list,
    parse_cache_size,
    parse_windows_cpu_sets,
    detect_linux_instructions,
)


class TestCPUTopology(unittest.TestCase):

    def test_cpu_list(self):
        self.assertEqual(
            parse_cpu_list("0-3,6,8-10"),
            (0, 1, 2, 3, 6, 8, 9, 10),
        )

    def test_cpu_list_duplicates(self):
        self.assertEqual(
            parse_cpu_list("0-2,1,2"),
            (0, 1, 2),
        )

    def test_cache_size(self):
        self.assertEqual(
            parse_cache_size("32K"),
            32768,
        )

        self.assertEqual(
            parse_cache_size("16M"),
            16777216,
        )

    def test_common_instructions(self):
        processors = [
            {"flags": "avx avx2 fma"},
            {"flags": "avx avx2"},
        ]

        features = detect_linux_instructions(
            processors
        )

        self.assertTrue(features["avx2"])
        self.assertFalse(features["fma"])

    def test_windows_smt(self):
        def record(logical_index):
            return struct.pack(
                "<IIIHBBBBBBIQ",
                32,             # Record size
                0,              # Record type
                logical_index,  # CPU Set ID
                0,              # Group
                logical_index,
                0,              # Core index
                0,              # Cache index
                0,              # NUMA index
                0,              # Efficiency
                0,              # Flags
                0,              # Reserved
                0,              # Allocation tag
            )

        cores = parse_windows_cpu_sets(
            record(0) + record(1)
        )

        self.assertEqual(len(cores), 1)

        self.assertEqual(
            cores[0].logical_cpus,
            (0, 1),
        )


if __name__ == "__main__":
    unittest.main()