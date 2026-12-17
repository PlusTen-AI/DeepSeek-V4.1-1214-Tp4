#!/usr/bin/env python3
"""A numerical fault (NaN or inf logits) ends its own request with an error and touches no other (sample.cu
kSampNumerical, cmd.cpp kEndNumerical, serve.cpp), through rank 0's socket. The fault comes from
DSGB10_FAULT_TOKEN=<id> (model/ops.cu: a row fed that token starts as NaN), which is read when the engine starts, so
the test is two runs of the same build and settings:

  pick: on a server without DSGB10_FAULT_TOKEN, X (greedy, A's prompt of batch_test.py) and B, C, D alone; the token
        X samples at its 40th position or later that no other prompt or output here holds becomes the fault token.
        Writes the plan (the token, where X samples it, every reference) to --plan.
  run:  on a server started with DSGB10_FAULT_TOKEN=<the plan's token>:
        1 B, C and D alone give their references (the fault touches nothing that does not feed the token)
        2 X with B, C and D in one batch: X ends with an error right after the token (its k + 1 tokens are its
          reference's), B, C and D give their references bit for bit (tokens and log-probabilities)
        3 the token in a prompt (Y) while B decodes: Y ends with an error, no token; B gives its reference
        4 X's session was dropped: a continuation of it starts cold (cached 0)
        5 the server goes on: B alone again gives its reference

  python3 engine/server/tests/fault_test.py pick --socket S --tokens T.npy --plan plan.json
  python3 engine/server/tests/fault_test.py run  --socket S --tokens T.npy --plan plan.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slice_test import Mux  # noqa: E402
from serve_test import load_npy_i32  # noqa: E402

S0 = 0x6661756c00000000  # 'faul'
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def reqs(T):
    # X: batch_test.py's A (greedy); B, C, D: its B, C, D (sampled, greedy with the top 5, sampled top-p)
    return {'X': dict(prompt=T[:1000], max_new=160, n_top=0),
            'B': dict(prompt=T[20000:24000], max_new=200, n_top=0, temp=0.7, seed=7),
            'C': dict(prompt=T[40000:42000], max_new=200, n_top=5),
            'D': dict(prompt=T[60000:61500], max_new=200, n_top=0, temp=0.9, top_p=0.95, seed=11)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('pick', 'run'))
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--plan', required=True)
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    R = reqs(T)
    e = Mux(a.socket)
    print('engine: %s, context %d' % (e.name, e.max_ctx))
    sid = [0]

    def start(name, prompt=None, **over):
        kw = dict(R[name]) if name in R else {}
        kw.update(over)
        p = kw.pop('prompt') if prompt is None else prompt
        sid[0] += 1
        return e.start(name, S0 + sid[0], p, **kw), S0 + sid[0]

    def alone(name):
        r, s = start(name)
        e.pump(lambda: e.finished(r))
        e.release(s)
        return e.recs[r]

    def same(name, rec, ref):
        check(rec['ids'] == ref['ids'] and rec['lp'] == ref['lp'],
              '%s: tokens and log-probabilities equal its reference (%d tokens, %s)' % (
                  name, len(rec['ids']), rec['done']['reason']))

    if a.what == 'pick':
        ref = {n: alone(n) for n in ('X', 'B', 'C', 'D')}
        for n, rec in ref.items():
            print('  %s alone: %d tokens, %s' % (n, len(rec['ids']), rec['done']['reason']))
        xs = ref['X']['ids']
        taken = set(R['X']['prompt'])
        for n in ('B', 'C', 'D'):
            taken |= set(R[n]['prompt']) | set(ref[n]['ids'])
        k = next((i for i in range(40, len(xs)) if xs[i] not in taken and xs[i] not in xs[:i]), None)
        if k is None:
            print('pick: no token of X past 40 is unique here; change the prompts')
            return 1
        json.dump({'token': xs[k], 'k': k, 'ref': {n: {'ids': r['ids'], 'lp': r['lp']} for n, r in ref.items()}},
                  open(a.plan, 'w'))
        print('pick: fault token %d (X samples it at %d); start the engine with DSGB10_FAULT_TOKEN=%d' % (xs[k], k, xs[k]))
        return 0

    plan = json.load(open(a.plan))
    tok, k, ref = plan['token'], plan['k'], plan['ref']
    print('fault token %d, X samples it at %d' % (tok, k))

    print('1. B, C, D alone')
    for n in ('B', 'C', 'D'):
        same(n, alone(n), ref[n])

    print('2. X with B, C and D in one batch')
    rx, sx = start('X')
    rest = [start(n)[0] for n in ('B', 'C', 'D')]
    e.pump(lambda: e.finished(rx, *rest))
    dx = e.recs[rx]['done']
    check(dx['reason'] == 'error' and 'numerical' in dx['error'],
          'X ended with an error: %s (%s)' % (dx['reason'], dx['error']))
    check(e.recs[rx]['ids'] == ref['X']['ids'][:k + 1],
          'X sent its reference\'s first %d tokens, the fault token last (%d sent)' % (k + 1, e.ntok(rx)))
    for r in rest:
        same(e.recs[r]['name'] + ' (beside X)', e.recs[r], ref[e.recs[r]['name']])

    print('3. the token in a prompt, while B decodes')
    rb, sb = start('B')
    e.pump(lambda: e.ntok(rb) >= 30)
    y = list(T[5000:5600]) + [tok] + list(T[5601:6000])
    ry, sy = start('Y', prompt=y, max_new=40, n_top=0)
    e.pump(lambda: e.finished(rb, ry))
    dy = e.recs[ry]['done']
    check(dy['reason'] == 'error' and e.ntok(ry) == 0, 'Y ended with an error and no token: %s, %d tokens (%s)' % (
        dy['reason'], e.ntok(ry), dy['error']))
    same('B (beside Y)', e.recs[rb], ref['B'])

    print('4. X\'s session was dropped')
    x2 = list(R['X']['prompt']) + list(ref['X']['ids'][:k]) + list(T[7000:7040])
    r2 = e.start('X+', sx, x2, max_new=20, n_top=0, stop=())
    e.pump(lambda: e.finished(r2))
    d2 = e.recs[r2]['done']
    check(d2['cached'] == 0 and d2['reason'] in ('length', 'stop'), 'X+ started cold: cached %d, %s' % (
        d2['cached'], d2['reason']))

    print('5. the server goes on')
    same('B again', alone('B'), ref['B'])
    for s in range(1, sid[0] + 1):
        e.release(S0 + s)
    print('fault_test: %d failed' % fails)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
