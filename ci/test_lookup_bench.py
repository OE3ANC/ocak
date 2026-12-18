import unittest

from lookup_bench import intervals


class CacheIntervals(unittest.TestCase):
    def test_prefill_is_subtracted_and_layer_totals_are_independent(self):
        log = """
[expert-profile] generated=0 layer=5 slots=28 hits=60 misses=14 bytes_per_miss=16
[expert-profile] generated=0 layer=8 slots=28 hits=72 misses=22 bytes_per_miss=32
[speed] decode
[expert-profile] generated=129 layer=5 slots=28 hits=91 misses=16 bytes_per_miss=16
[expert-profile] generated=129 layer=8 slots=28 hits=79 misses=25 bytes_per_miss=32
"""
        first, second = intervals(log)
        self.assertEqual((first['hits'], first['misses'], first['fill_bytes']), (31, 2, 32))
        self.assertEqual((second['start'], second['end'], second['fill_bytes']), (0, 129, 96))

    def test_reject_broken_counter(self):
        log = """
[expert-profile] generated=0 layer=5 slots=28 hits=60 misses=14 bytes_per_miss=16
[expert-profile] generated=128 layer=5 slots=28 hits=0 misses=0 bytes_per_miss=16
"""
        with self.assertRaises(ValueError):
            list(intervals(log))
