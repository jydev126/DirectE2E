import unittest
from unittest.mock import patch

from env.e2e.v4a_devices import exclusive_idle
from env.e2e.v4a_policy import A, B, check_selection, decide, reviewed_frozen


class TestPolicy(unittest.TestCase):
    def test_exclusive_uses_only_four_idle_devices(self):
        devices = [dict(physical=i, pids=[], free_bytes=101, total_bytes=100) for i in range(4, 8)]
        self.assertTrue(exclusive_idle(devices, []))
        self.assertFalse(exclusive_idle(devices, [dict(pid=42)]))
        self.assertFalse(exclusive_idle(devices[:-1], []))
        devices[1]['free_bytes'] = 99
        self.assertFalse(exclusive_idle(devices, []))

    def test_manual_approval_is_narrow(self):
        approved = dict(selected=A, manual_override=dict(condition=4, approved=True))
        with patch('env.e2e.v4a_policy.reviewed_frozen', return_value=approved), \
                patch('env.e2e.v4a_policy.read', return_value=approved) as reader:
            self.assertEqual(check_selection(A), approved)
            with self.assertRaises(RuntimeError):
                check_selection(B)
            reader.return_value = dict(approved, selected=B)
            with self.assertRaises(RuntimeError):
                check_selection(A)
        with patch('env.e2e.v4a_policy.evidence', return_value={'summary_sha256': 'changed'}):
            with self.assertRaises(ValueError):
                reviewed_frozen()

    def setUp(self):
        self.rows = [dict(update=i, finite=True, total=41. if i <= 80 else 40.70,
                          losses={'depth': 6.15 if i <= 80 else 6.14}) for i in range(1, 101)]
        self.ranks = [dict(blind=dict(front=dict(max_l2_m=float(i == 1)),
                                      all=dict(max_l2_m=5.*(i == 3)))) for i in range(4)]

    def test_equal_caps_pass_and_blind_uses_global_max(self):
        for mode in (A, B):
            self.assertEqual(decide(mode, self.rows, self.ranks)['action'], 'train')

    def test_only_loss_criteria_permit_retry(self):
        for fail_total, fail_depth in [(True, False), (False, True), (True, True)]:
            self.rows[-1].update(total=40.71 if fail_total else 40.70,
                                 losses={'depth': 6.141 if fail_depth else 6.14})
            self.assertEqual(decide(A, self.rows, self.ranks)['action'], 'try_stage4')
            self.assertEqual(decide(B, self.rows, self.ranks)['action'], 'stop')
        for row in self.rows:
            row.update(total=39., losses={'depth': 5.})
        self.assertEqual(decide(A, self.rows, self.ranks)['failed'], [2, 3])

    def test_unsafe_stops_even_with_loss_failure(self):
        self.rows[95]['total'] = 100.
        self.ranks[1]['blind']['front']['max_l2_m'] = .999
        self.assertEqual(decide(A, self.rows, self.ranks)['action'], 'stop')
        self.assertEqual(decide(A, self.rows, self.ranks)['failed'], [2, 4])
        self.assertEqual(decide(A, self.rows[:-1], self.ranks)['failed'], [1])
        self.assertEqual(decide(A, self.rows, self.ranks, oom=True)['failed'], [1])
        for bad in [float('nan'), float('inf'), -float('inf')]:
            self.rows[30]['grads'] = {'scorer': bad}
            self.assertEqual(decide(A, self.rows, self.ranks)['failed'], [1])


if __name__ == '__main__':
    unittest.main()
