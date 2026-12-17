import unittest
from collector import new_state, ingest

def log(n, text):
    return f"2026-12-17T10:00:{n:02d}.000000000Z {text}"

class TelemetryTests(unittest.TestCase):
    def test_split_table_and_retention(self):
        s = new_state("test")
        ingest(s, "\n".join([log(1, "-------------------"), log(2, "| total_timesteps | 347764 |"), log(3, "| n_updates | 13570 |")]))
        self.assertEqual(s["metrics"], {})
        ingest(s, "\n".join([log(3, "| n_updates | 13570 |"), log(4, "| explained_variance | nan |"), log(5, "-------------------")]))
        self.assertEqual(s["metrics"]["total_timesteps"], 347764)
        self.assertIsNone(s["metrics"]["explained_variance"])
        ingest(s, log(6, "[Env 99] step 100: GAMEPLAY"))
        self.assertEqual(s["metrics"]["n_updates"], 13570)

    def test_deaths_and_replay(self):
        s = new_state("test")
        lines = "\n".join([
            log(1, "[Env :99] new floor 2 (+25)"),
            log(2, "[VOYEUR] event=descent worker=:99 depth=2 previous_depth=1"),
            log(3, "[VOYEUR] event=death worker=:99 depth=2"),
            log(4, "[VOYEUR] event=terminal_unknown worker=:99 depth=3"),
            log(5, "[VOYEUR] event=death worker=:99 depth=1"),
            log(5, "[VOYEUR] event=start worker=:99 depth=1"),
        ])
        ingest(s, lines)
        ingest(s, lines)
        self.assertEqual(s["progression"]["deaths"], 2)
        self.assertEqual(s["progression"]["death_depth_sum"], 3)
        self.assertEqual(s["progression"]["descents"], 1)
        self.assertEqual(s["progression"]["deepest"], 3)
        self.assertEqual(s["progression"]["inferred_ends"], 1)
        self.assertEqual(s["progression"]["starts"], 1)

    def test_partial_next_table_keeps_last(self):
        s = new_state("test")
        ingest(s, "\n".join([log(1, "| total_timesteps | 10 |"), log(2, "| n_updates | 2 |"), log(3, "-------------------"), log(4, "| total_timesteps | 20 |")]))
        self.assertEqual(s["metrics"]["total_timesteps"], 10)
        self.assertEqual(s["pending"]["total_timesteps"], 20)

if __name__ == "__main__":
    unittest.main()
