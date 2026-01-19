from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ai_pacman.checkpoints import CheckpointPaths, load_checkpoint, save_checkpoint


class CheckpointsTest(unittest.TestCase):
    def test_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = CheckpointPaths(dir=Path(d))
            payload = {"agent": {"step": 123}, "best_return": 1.25, "episodes": 3, "env_steps": 9}
            save_checkpoint(p.latest, payload)
            loaded = load_checkpoint(p.latest, map_location="cpu")
            self.assertEqual(loaded["agent"]["step"], 123)
            self.assertAlmostEqual(float(loaded["best_return"]), 1.25)


if __name__ == "__main__":
    unittest.main()
