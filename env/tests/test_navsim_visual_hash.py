"""Regression: Agent initialization accepts canonical visual identity and rejects altered SHA."""
import copy
import unittest
from unittest.mock import patch

from env.navsim.agent import DirectE2EAgent
from env.navsim.visual_config import visual_identity, validate_visual_checkpoint


class VisualHashTest(unittest.TestCase):
    def test_new_v1_identity_carries_architecture_without_invalidating_legacy(self):
        path = 'configs/bev_next/bev_planner.py'
        legacy, legacy_sha = visual_identity(path)
        resolved, digest = visual_identity(path, 'v1')
        self.assertNotIn('arch_version', legacy)
        self.assertEqual(resolved['arch_version'], 'v1')
        self.assertNotEqual(legacy_sha, digest)
        checkpoint = dict(config=dict(visual_config=path, arch_version='v1'),
                          resolved_visual_config=resolved, visual_config_sha256=digest)
        self.assertEqual(validate_visual_checkpoint(checkpoint), (resolved, digest))

    def test_agent_accepts_valid_and_rejects_tampered_hash(self):
        cfg = dict(visual_config="configs/bev_next/bev_planner.py")
        resolved, sha = visual_identity(cfg["visual_config"])
        checkpoint = dict(config=cfg, resolved_visual_config=resolved,
                          visual_config_sha256=sha, ema={})
        with patch("env.navsim.agent.torch.load", return_value=checkpoint), \
             patch("env.navsim.agent.NavsimPlanner") as planner:
            DirectE2EAgent("unused.pth", device="cpu").initialize()
            planner.assert_called_once_with(cfg["visual_config"])
            planner.return_value.load_state_dict.assert_called_once_with({}, strict=True)
        altered = copy.deepcopy(checkpoint)
        altered["visual_config_sha256"] = "0" * 64
        with patch("env.navsim.agent.torch.load", return_value=altered), \
             patch("env.navsim.agent.NavsimPlanner") as planner:
            with self.assertRaisesRegex(ValueError, "visual_config_sha256 mismatch"):
                DirectE2EAgent("unused.pth", device="cpu").initialize()
            planner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
