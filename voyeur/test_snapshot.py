import unittest
from snapshot import Schedule


class SnapshotTests(unittest.TestCase):
    def test_single_workers_have_independent_45s_clocks(self):
        s = Schedule()
        y = ("yuri-container", ("99",))
        t = ("triad-container", ("99",))
        s.configure({"yuri": y}, 0)
        self.assertEqual(list(s.due(0)), [("yuri", y, "99")])
        s.configure({"yuri": y, "triad": t}, 10)
        self.assertEqual(list(s.due(10)), [("triad", t, "99")])
        self.assertEqual(list(s.due(44)), [])
        self.assertEqual(list(s.due(45)), [("yuri", y, "99")])
        self.assertEqual(list(s.due(55)), [("triad", t, "99")])

    def test_two_and_three_workers_use_independent_15s_slots(self):
        s = Schedule()
        y = ("yuri-container", ("99", "100"))
        t = ("triad-container", ("99", "100", "101"))
        s.configure({"yuri": y, "triad": t}, 0)
        for now, expected_y, expected_t in [(0, "99", "99"), (15, "100", "100"),
                                            (30, "99", "101"), (45, "100", "99")]:
            self.assertEqual(list(s.due(now)), [("yuri", y, expected_y), ("triad", t, expected_t)])
            self.assertEqual(list(s.due(now + 14)), [])

    def test_slow_camera_does_not_block_other_bot(self):
        s = Schedule()
        y = ("yuri-container", ("99", "100"))
        t = ("triad-container", ("99", "100"))
        s.configure({"yuri": y, "triad": t}, 0)
        list(s.due(0))
        self.assertEqual(list(s.due(15, busy={"triad"})), [("yuri", y, "100")])
        self.assertEqual(list(s.due(17)), [("triad", t, "100")])

    def test_removing_and_replacing_one_bot_leaves_other_timer(self):
        s = Schedule()
        y = ("yuri-container", ("99", "100"))
        t = ("triad-container", ("99",))
        s.configure({"yuri": y, "triad": t}, 0)
        list(s.due(0))
        s.configure({"yuri": y}, 5)
        t = ("new-triad", ("99", "100", "101"))
        s.configure({"yuri": y, "triad": t}, 8)
        self.assertEqual(list(s.due(8)), [("triad", t, "99")])
        self.assertEqual(list(s.due(15)), [("yuri", y, "100")])
        self.assertEqual(list(s.due(23)), [("triad", t, "100")])

if __name__ == "__main__":
    unittest.main()
