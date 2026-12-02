import unittest

from transport import BOOT, CLEAR, DATA, HEARTBEAT, KEEPALIVE, Node, ObservationView, Receiver, ZERO


class TransportTests(unittest.TestCase):
    def test_stateless_heartbeat_and_trigger_coalesce(self):
        node = Node(0, changed=False)
        self.assertEqual(node.close(0, ZERO)[0], BOOT)
        self.assertIsNone(node.close(1, ZERO))
        self.assertEqual(node.close(2, (0, 1))[0], DATA)
        self.assertEqual(node.close(HEARTBEAT, (0, 1))[0], KEEPALIVE)
        self.assertEqual(len(node.close(HEARTBEAT, (0, 1))), 6)

    def test_changed_sender_clears_receiver_and_unchanged_nonzero_is_reconstructed(self):
        node, receiver = Node(0, changed=True), Receiver(0, changed=True)
        self.assertEqual(receiver.close(0, node.close(0, (2, 1))), (2, 1))
        self.assertIsNone(node.close(1, (2, 1)))
        self.assertEqual(receiver.close(1, None), (2, 1))
        clear = node.close(2, ZERO)
        self.assertEqual(clear[0], CLEAR)
        self.assertEqual(receiver.close(2, clear), ZERO)

    def test_lost_clear_can_leave_stale_state_and_heartbeat_repairs_it(self):
        node, receiver = Node(0, changed=True), Receiver(0, changed=True)
        self.assertIsNone(receiver.close(0, None))
        receiver.close(0, node.close(0, (1, 0)))
        self.assertEqual(node.close(1, ZERO)[0], CLEAR)
        self.assertEqual(receiver.close(1, None), (1, 0))
        self.assertIsNone(receiver.close(HEARTBEAT, None))
        restored = node.close(2 * HEARTBEAT, ZERO)
        self.assertEqual(receiver.close(2 * HEARTBEAT, restored), ZERO)

    def test_stateless_receive_silence_is_zero_only_when_live(self):
        node, receiver = Node(4, changed=False), Receiver(4, changed=False)
        self.assertIsNone(receiver.close(0, None))
        self.assertEqual(receiver.close(1, node.close(1, (1, 0))), (1, 0))
        self.assertEqual(receiver.close(2, None), ZERO)
        self.assertIsNone(receiver.close(HEARTBEAT + 1, None))

    def test_observation_interface_rejects_labels_and_nonlocal_oracle(self):
        view = ObservationView({"on_counts": "local on", "target_ids": "trap", "scored_mask": "trap",
                                "raw_counts": "oracle"})
        self.assertEqual(view["on_counts"], "local on")
        for private in ("target_ids", "scored_mask", "raw_counts"):
            with self.assertRaisesRegex(PermissionError, "private field outside scorer"):
                view[private]

    def test_future_suffix_cannot_change_emitted_prefix(self):
        prefix = [(0, 0), (1, 0), (1, 0)]
        for changed in (False, True):
            traces = []
            for suffix in ([(1, 0), (2, 3)], [(0, 0), (65535, 0)]):
                node = Node(0, changed=changed)
                traces.append([node.close(tick, counts) for tick, counts in enumerate(prefix + suffix)])
            self.assertEqual(traces[0][:len(prefix)], traces[1][:len(prefix)])
            self.assertNotEqual(traces[0][len(prefix):], traces[1][len(prefix):])


if __name__ == "__main__":
    unittest.main()
