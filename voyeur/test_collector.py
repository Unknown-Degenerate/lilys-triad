import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from collector import (new_state, ingest, collect, load_cache, research_snapshot,
                       write_json, CACHE_VERSION)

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

def table(n, steps, updates=10, reward=-100):
    return "\n".join([
        log(n, f"| total_timesteps | {steps} |"),
        log(n+1, f"| n_updates | {updates} |"),
        log(n+2, f"| ep_rew_mean | {reward} |"),
        log(n+3, "| ep_len_mean | 20 |"),
        log(n+4, "| fps | 1 |"),
        log(n+5, "-------------------"),
    ])


class ResearchTests(unittest.TestCase):
    def test_valid_tables_no_missing_counter_or_nonfinite(self):
        s = new_state("C")
        ingest(s, log(1, "| total_timesteps | 7 |") + "\n" + log(2,"-------------------"))
        self.assertEqual(s["runs"], [])
        ingest(s, table(3, "nan"))
        self.assertEqual(s["runs"], [])
        ingest(s, table(9, 256))
        self.assertEqual(s["runs"][0]["points"][0]["metrics"]["ep_rew_mean"], -100)
        self.assertEqual(s["metrics"]["fps"], 1)
        ingest(s, log(15,"| total_timesteps | 512 |"))
        self.assertEqual(len(s["runs"][0]["points"]),1)

    def test_cache_resume_and_same_stamp_replay(self):
        s = new_state("C")
        lines = table(1, 256) + "\n" + log(7,"[VOYEUR] event=death worker=:99 depth=2 step=400")
        ingest(s,lines)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/".voyeur-state-v5.json"
            write_json(path,dict(version=CACHE_VERSION,bots={"yuri":s}),0o600)
            loaded=load_cache(path)["yuri"]
            self.assertEqual(path.stat().st_mode & 0o777,0o600)
            ingest(loaded,lines + "\n" + log(7,"[VOYEUR] event=start worker=:99 depth=1 step=0") + "\n" + table(8,512))
            ingest(loaded, log(13,"-------------------"))
            self.assertEqual(len(loaded["runs"][0]["points"]),2)
            self.assertEqual(len(loaded["runs"][0]["outcomes"]),2)
            self.assertEqual(loaded["progression"]["deaths"],1)

    def test_restart_and_counter_regression_split(self):
        s = new_state("C")
        s["started"] = "2026-12-17T10:00:10Z"
        ingest(s, table(1,1024))
        self.assertEqual(s["metrics"], {})  # pre-start history is not current
        ingest(s, table(11,2048))
        ingest(s, table(17,256))
        self.assertEqual([len(r["points"]) for r in s["runs"]],[1,1,1])
        self.assertIsNone(s["runs"][0]["container_started"])
        self.assertEqual(s["runs"][1]["container_started"],s["started"])
        self.assertEqual(s["metrics"]["total_timesteps"],256)

    def test_legacy_provenance_stays_separate(self):
        s = new_state("C")
        ingest(s,"\n".join([
            log(1,"[Env :99] new floor 2 (+25)"),
            log(2,"[VOYEUR] event=descent worker=:99 depth=2 step=777"),
            log(3,"[Env :99] Episode ended on PRESS_ANY_KEY (step 170, after EQUIP_BEST) - treating as death."),
            log(4,"[VOYEUR] event=terminal_unknown worker=:99 depth=2 step=170"),
            log(5,"[Env :100] no stairs found on floor 1 after 4000 steps; discarding this game and starting a new one"),
        ]))
        events=s["runs"][0]["outcomes"]
        self.assertEqual([(e["source"],e["kind"]) for e in events],[
            ("legacy","floor_marker"),("structured","descent"),("legacy","terminal_unknown"),
            ("structured","terminal_unknown"),("legacy","stair_timeout")])
        self.assertEqual(events[-1]["step"],4000)
        self.assertEqual(s["progression"]["descents"],1)
        self.assertEqual(s["progression"]["deaths"],0)

    def test_full_backfill_incremental_and_replacement(self):
        s = new_state("")
        calls=[]
        identity={"id":"A"}
        def docker(*args):
            calls.append(args)
            if args[0]=="inspect": return identity["id"]+" 2026-12-17T10:00:00Z"
            return log(6,"-------------------")+"\n"+table(7,512)
        def replay(args,stdout,stderr,timeout):
            calls.append(tuple(args))
            stdout.write(table(1,256)+"\n")
            return type("Result",(),{"returncode":0})()
        with patch("collector.docker",side_effect=docker), patch("collector.subprocess.run",side_effect=replay):
            s,data=collect("yuri",s,"monster-yuri")
            self.assertIsNone(data["error"])
            self.assertIn(("docker","logs","--timestamps","A"),calls)
            self.assertEqual(len(s["runs"][0]["points"]),1)
            s,data=collect("yuri",s,"monster-yuri")
            self.assertTrue(any("--since" in x for x in calls))
            self.assertEqual(len(s["runs"][0]["points"]),2)
            identity["id"]="B"
            s,data=collect("yuri",s,"monster-yuri")
            self.assertEqual([r["container_id"] for r in s["runs"]],["A","B"])
            identity["id"]="A"
            s,data=collect("yuri",s,"monster-yuri")
            self.assertEqual(sum(len(r["points"]) for r in s["runs"]),3)
            public=research_snapshot({"yuri":s},{}, {})
            self.assertFalse(public["bots"]["yuri"]["registered"])
            self.assertEqual(len(public["bots"]["yuri"]["runs"]),2)

    def test_failed_backfill_does_not_advance_state(self):
        s=new_state("C")
        with patch("collector.docker",return_value="C 2026-12-17T10:00:00Z"), patch("collector.subprocess.run") as run:
            def failure(args,stdout,**kwargs):
                stdout.write(table(1,256))
                return type("Result",(),{"returncode":1})()
            run.side_effect=failure
            s,data=collect("yuri",s,"C")
            self.assertIsNotNone(data["error"])
            self.assertFalse(s["backfilled"])
            self.assertEqual(s["runs"],[])
            self.assertFalse(s["cursor"])

    def test_corrupted_cache_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/".voyeur-state-v5.json"
            path.write_text("invalid data")
            self.assertEqual(load_cache(path),{})
            self.assertEqual(len(list(Path(tmp).glob("*.invalid.*"))),1)


if __name__ == "__main__":
    unittest.main()
