"""Checkpoint reuse preserves the old per-record native replay exactly."""
import gzip
import json
import unittest
from pathlib import Path

from puzzle_snapshots import _count, build_points, checkpoint_plan


class Pool:
    def __init__(self):
        import antezero_sim
        self._p = antezero_sim.StartPool()

    def add(self, script, counts):
        return self._p.add(script, counts)

    def error(self):
        return ''


def apply_edit(state, edit):
    import antezero_sim
    if edit['sell']:
        g = antezero_sim.Game('LAB', 'b_red', 8, False)
        g.load_state(state)
        for code in edit['sell']:
            g.step(code)
        state = g.state_json()
    if edit['boss']:
        d = json.loads(state)
        d['blind_choices']['Boss'] = edit['boss']
        state = json.dumps(d)
    return state


class TestSnapshots(unittest.TestCase):
    def test_divergence_and_full_line_boundary(self):
        src = 'seed ABC deck b_red stake 8\n'
        recs = [{'script': src + s} for s in ('play 1', 'play 10\n', 'select\n',
                                              'select\ndiscard 1\n', 'select\n')]
        got = list(checkpoint_plan(recs))
        self.assertEqual(len(got), 3)
        self.assertEqual(sorted(i for _, req in got for i, _ in req), list(range(len(recs))))

    def test_native_shared_base_and_edit(self):
        src = 'seed PUZZLE deck b_red stake 8\n'
        records = [{'script': src}, {'script': src + 'select\n'},
                   {'script': src + 'select\n', 'edit': {'sell': [], 'boss': None, 'inject': ['inject_joker 0 0 0']}},
                   {'script': src + 'select\n'}]
        self.compare(records)

    def compare(self, records):
        old, new = Pool(), Pool()
        ids = build_points(new, records, apply_edit)
        for r, q in zip(records, ids, strict=True):
            p = old.add(r['script'], [_count(r['script'])])[0]
            if 'edit' in r:
                e = r['edit']
                p = old._p.add_state(apply_edit(old._p.state_json(p), e), e['inject'])
            self.assertEqual(json.loads(old._p.state_json(p)), json.loads(new._p.state_json(q)))

    def test_real_bank_sample(self):
        path = Path(__file__).parents[1] / 'artifacts/lab/bank.jsonl.gz'
        if not path.exists():
            self.skipTest('real bank not present')
        with gzip.open(path, 'rt') as f:
            all_records = [json.loads(line) for line in f]
        groups = list(dict.fromkeys((r['deck'], r['seed']) for r in all_records))[:20]
        records = [r for r in all_records if (r['deck'], r['seed']) in groups]
        self.assertTrue(any('edit' in r for r in records))
        self.compare(records)


if __name__ == '__main__':
    unittest.main()
