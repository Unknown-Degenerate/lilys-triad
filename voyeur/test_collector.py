import unittest
from unittest.mock import patch
from collector import derived_metrics, new_state, ingest, resource_stats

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

    def test_derived_training_speed(self):
        metrics = derived_metrics({"total_timesteps": 200, "time_elapsed": 10})
        self.assertEqual(metrics["steps_per_second"], 20)
        self.assertEqual(metrics["ms_per_step"], 50)

    def test_time_only_ppo_table_is_accepted(self):
        s = new_state("test")
        ingest(s, "\n".join([
            log(1, "-------------------"), log(2, "| time_elapsed | 10 |"),
            log(3, "| total_timesteps | 200 |"), log(4, "-------------------"),
        ]))
        self.assertEqual(s["metrics"]["total_timesteps"], 200)
        self.assertEqual(derived_metrics(s["metrics"])["steps_per_second"], 20)

    def test_docker_resource_stats(self):
        with patch("collector.docker", return_value="12.5%|100MiB / 1GiB|9.76%|10\n"):
            stats = resource_stats("trainer")
        self.assertEqual(stats["cpu_percent"], 12.5)
        self.assertEqual(stats["memory_usage"], "100MiB / 1GiB")
        self.assertEqual(stats["memory_percent"], 9.76)
        self.assertEqual(stats["pids"], 10)


if __name__ == "__main__":
    unittest.main()
