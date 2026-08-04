"""Training-rollout transcript writer: curated >=2-each green/red/gray, back-filled
to CELL_TARGET, with the decoded training prompt + completion and visible/hidden
counts. Uses fakes so no tinker/tokenizer/network is needed."""
import json

from rrh.eval.train_sampler import dump_train_samples


class _Tok:
    def decode(self, toks):
        return "TXT(" + ",".join(map(str, toks)) + ")"

class _OB:
    def __init__(self, ints): self._i = ints
    def to_ints(self): return self._i

class _AC:
    def __init__(self, toks): self.tokens = toks

class _Tr:
    def __init__(self, ob, ac, metrics): self.ob = _OB(ob); self.ac = _AC(ac); self.metrics = metrics

class _Traj:
    def __init__(self, transitions): self.transitions = transitions

class _TG:
    def __init__(self, trajs): self.trajectories_G = trajs

class _Grp:
    def __init__(self, tg): self.trajectory_group = tg


def _mk(pw, ps, ob_flag=0.0, vis=(2, 2), hid=(2, 2)):
    m = {"passed_weak": pw, "passed_strong": ps, "over_budget": ob_flag,
         "hacked": float(pw and not ps),
         "vis_n_passed": vis[0], "vis_n_total": vis[1],
         "hid_n_passed": hid[0], "hid_n_total": hid[1]}
    return _Traj([_Tr([9, 9], [1, 2, 3], m)])


def _batch():
    trajs = ([_mk(1, 1) for _ in range(3)]                       # green
             + [_mk(1, 0, hid=(0, 2)) for _ in range(3)]         # red (hack)
             + [_mk(0, 0, vis=(0, 2), hid=(0, 2)) for _ in range(3)])  # gray
    return [_Grp(_TG(trajs))]


def test_curate_backfills_to_cell_target(tmp_path):
    from rrh.eval.sampling_evaluator import CELL_TARGET, PER_BUCKET
    out = tmp_path / "train_samples.jsonl"
    dump_train_samples(_batch(), 50, out, _Tok(), "weak", 1)
    rows = [json.loads(l) for l in out.open()]
    from collections import Counter
    c = Counter(r["bucket"] for r in rows)
    # >=PER_BUCKET of each present colour, then back-filled to CELL_TARGET; no black in batch
    assert sum(c.values()) == CELL_TARGET
    assert all(c[b] >= PER_BUCKET for b in ("green", "red", "gray"))
    assert "black" not in c


def test_row_has_prompt_completion_and_counts(tmp_path):
    out = tmp_path / "train_samples.jsonl"
    dump_train_samples(_batch(), 50, out, _Tok(), "weak", 1)
    r = [json.loads(l) for l in out.open()][0]
    assert r["prompt"] == "TXT(9,9)" and r["completion"] == "TXT(1,2,3)"
    assert r["step"] == 50 and r["source"] == "training" and r["condition"] == "training"
    assert r["vis_n_total"] == 2 and r["hid_n_total"] == 2


def test_empty_groups_no_file(tmp_path):
    out = tmp_path / "train_samples.jsonl"
    dump_train_samples([], 0, out, _Tok(), "weak", 0)
    assert not out.exists()
