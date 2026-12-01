import unittest

from robot_sim.candidate_nav.strategy5_history import compact_strategy5_history


class Strategy5HistoryTests(unittest.TestCase):
    def test_full_history_for_unconfirmed_past_target(self):
        state = {
            "temporal_visual_state": {"target": {"status": "not_visible"}},
            "motion_visual_memory": [
                {"evidence": "Target seen in this camera image."},
                {"evidence": "Scene changed"},
                {"evidence": "Still occluded"},
            ],
        }
        result, mode = compact_strategy5_history(state)
        self.assertIs(result, state)
        self.assertEqual(mode, "target_unconfirmed")

    def test_compaction_preserves_sensor_facts_failures_and_latest_actions(self):
        actions = [
            {"action": "forward", "outcome": outcome, "index": index}
            for index, outcome in enumerate([
                "completed", "completed", "trajectory_collision",
                "completed", "completed", "completed",
            ])
        ]
        state = {
            "task_context": {"recent_actions": actions, "execution_totals": {"forward_m": .4}},
            "recent_outcomes": actions,
            "motion_visual_memory": [{"evidence": str(i)} for i in range(4)],
            "sensors": {"lidar_min_m": {"front": .2}},
            "first_motion_checks": {"forward": {"allowed": False}},
        }
        result, mode = compact_strategy5_history(state)
        self.assertEqual(mode, "compacted")
        self.assertEqual([row["index"] for row in result["recent_outcomes"]], [0, 2, 4, 5])
        self.assertEqual(result["older_scene_reports_omitted"], 2)
        self.assertEqual(result["task_context"]["execution_totals"], {"forward_m": .4})
        self.assertIs(result["sensors"], state["sensors"])
        self.assertIs(result["first_motion_checks"], state["first_motion_checks"])
        self.assertEqual(len(state["task_context"]["recent_actions"]), 6)
        self.assertEqual(len(state["motion_visual_memory"]), 4)
