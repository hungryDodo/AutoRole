"""Independent small exhaustive checks for the fixed capture opportunity bound."""
import itertools
import unittest
import numpy as np
from autorole.models import casas_capture as c


class CaptureTests(unittest.TestCase):
    def test_plurality_ties(self):
        x = np.array(list(itertools.product(range(4), repeat=3)), np.uint8)
        expected = [min(range(4), key=lambda v: (-list(row).count(v), v)) for row in x]
        np.testing.assert_array_equal(c.vote(x), expected)

    def test_bound_exhaustive(self):
        current = np.array([[0, 2, 1], [2, 1, 0], [1, 0, 2], [2, 2, 1]], np.uint8)
        target, scored = np.array([2, 0, 1, 2]), np.array([True, False, True, True])
        for k in range(4):
            cp = c.bound(current, target, scored, k, classes=3, stride=2)
            for index, initial in enumerate(itertools.product(range(3), repeat=3)):
                best = 5
                for actions in itertools.product(c.masks(k), repeat=4):
                    state, mistakes = list(initial), 0
                    for t, selected in enumerate(actions):
                        for j in selected:
                            state[j] = int(current[t, j])
                        pred = min(range(3), key=lambda v: (-state.count(v), v))
                        mistakes += int(scored[t] and pred != target[t])
                    best = min(best, mistakes)
                self.assertEqual(cp[0][index], best)

    def test_causal_boundary_and_compilation(self):
        for k in range(4):
            calls = []
            potential = np.arange(33, dtype=np.uint8).reshape(11, 3) % 11
            def capture(t, selected):
                calls.append((t, selected))
                return potential[t, list(selected)]
            pred, cache, action = c.causal_replay(11, k, [4]*3, capture)
            np.testing.assert_array_equal(action, c.compiled_actions(11, k))
            p2, s2 = c.replay(potential, action, [4]*3)
            np.testing.assert_array_equal(pred, p2)
            np.testing.assert_array_equal(cache, s2)
            self.assertEqual(len(calls), 11)
            self.assertEqual(sum(len(s) for _, s in calls), 11*k)
            for j in range(3):
                altered = potential.copy()
                altered[~action[:, j], j] = 10
                np.testing.assert_array_equal(c.replay(altered, action, [4]*3)[1], cache)

    def test_full_range_and_static_contains_direct(self):
        for k in range(4):
            self.assertEqual(len(c.schedules(k)), sum(len(c.masks(k))**p for p in (1, 2, 3)))
            direct = c.compiled_actions(12, k)
            self.assertTrue(any(np.array_equal(c.scheduled_actions(12,k,s),direct) for s in c.schedules(k)))
            costs = c.costs(direct, np.zeros((12,3),np.uint16), np.ones((12,3),np.uint16), True)
            self.assertEqual(costs['capture_attempts'], 12*k)
            self.assertEqual(costs['native_event_counter_increments'],12*k)
            self.assertEqual(costs['report_TX_bytes'],24*k)

    def test_new_integer_reference(self):
        import importlib.util
        from pathlib import Path
        p = Path(__file__).resolve().parents[1]/'scripts/experiments/casas_capture_reference.py'
        spec=importlib.util.spec_from_file_location('capture_reference',p)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        codes=np.array([[0,2,1],[1,0,2],[2,1,0]],np.uint8)
        y=np.array([2,-1,0]); scored=y>=0
        for k in range(4):
            got=c.bound(codes,y,scored,k,classes=3,stride=1)
            expected=module.optimistic_values(codes,scored,y,k=k,classes=3,checkpoint_stride=1)
            self.assertEqual(set(got),set(expected))
            for t in got:
                np.testing.assert_array_equal(got[t],expected[t])
            rp=module.replay_policy(codes,scored,y,[1]*3,k=k,oldest=True,classes=3)
            actions=c.compiled_actions(len(codes),k)
            pred,cache=c.replay(codes,actions,[1]*3)
            np.testing.assert_array_equal(rp['actions'],actions)
            np.testing.assert_array_equal(rp['predictions'],pred)
            np.testing.assert_array_equal(rp['cache'],cache)
            for schedule in module.schedules_exactly_k(k):
                sr=module.replay_policy(codes,scored,y,[1]*3,k=k,action_schedule=schedule,classes=3)
                pp,cc=c.replay(codes,sr['actions'],[1]*3)
                np.testing.assert_array_equal(pp,sr['predictions'])
                np.testing.assert_array_equal(cc,sr['cache'])


if __name__ == '__main__':
    unittest.main()
