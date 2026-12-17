#!/usr/bin/env python3
"""A prompt left between its chunks leaves no Engram lookups behind (serve.cpp kCmdPfDrop, Model::prefill_drop_lookups).

A prefill chunk starts the next chunk's Engram lookups (kCmdPrefill's next) before that chunk runs. When the prompt is
left first (cancelled, or a numerical fault), those lookups were kept and a later chunk of another sequence at the same
positions and rows took them: Engram rows of the other prompt's tokens. Run on an engine started with
DSGB10_FAULT_TOKEN=<--fault> (model/ops.cu), the deterministic way to leave a prompt after its first chunk; the
default --prefill-rows (8192 with CED):

  1 the reference: session R, Q + X (max_new 1, kept), then Q + Y, which restarts at Q's end (8192, a window
    snapshot) and runs the chunk [8192, 16384)
  2 the same on session S, with F between its two requests: a 24,576-token prompt whose first chunk holds the fault
    token, so F ends with the numerical fault after that chunk, which started the lookups of [8192, 16384) for F's
    tokens
  3 S's Q + Y gives R's tokens and log-probabilities bit for bit (and the same reuse, 8192)

  python3 engine/server/tests/engram_cut_test.py --socket S --tokens T.npy --fault ID
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slice_test import Mux  # noqa: E402
from serve_test import load_npy_i32  # noqa: E402

S0 = 0x656e6763757400  # 'engcut'
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--fault', type=int, required=True, help='the engine\'s DSGB10_FAULT_TOKEN')
    a = ap.parse_args()
    T = [int(t) for t in load_npy_i32(a.tokens)]
    Q, X, Y = T[0:8192], T[9000:9100], T[20000:36384]
    F = T[50000:50100] + [a.fault] + T[50101:74576]
    for name, p in (('Q', Q), ('X', X), ('Y', Y)):
        if a.fault in p:
            print('engram_cut_test: the fault token is in %s; pick another' % name)
            return 2
    e = Mux(a.socket)
    print('engine: %s, context %d' % (e.name, e.max_ctx))

    def run(name, sid, prompt, max_new):
        r = e.start(name, sid, prompt, max_new=max_new, n_top=0)
        e.pump(lambda: e.finished(r), timeout=900)
        return e.recs[r]

    print('1. the reference (session R)')
    run('R1', S0 + 1, Q + X, 1)
    ref = run('R2', S0 + 1, Q + Y, 24)
    print('  R2: cached %d, %d tokens, %s' % (ref['done']['cached'], len(ref['ids']), ref['done']['reason']))
    print('2. session S, the prompt F left after its first chunk between its requests')
    run('S1', S0 + 2, Q + X, 1)
    f = run('F', S0 + 3, F, 8)
    check(f['done']['reason'] == 'error' and not f['ids'], 'F ended with the numerical fault after its first chunk: %s, %d tokens' % (
        f['done']['reason'], len(f['ids'])))
    got = run('S2', S0 + 2, Q + Y, 24)
    print('3. S\'s second request against R\'s')
    check(got['done']['cached'] == ref['done']['cached'] == 8192, 'both restart at 8192: cached %d and %d' % (
        got['done']['cached'], ref['done']['cached']))
    check(a.fault not in ref['ids'], 'the fault token is not in the reference\'s tokens')
    first = next((i for i, (x, y) in enumerate(zip(got['ids'], ref['ids'])) if x != y), None)
    check(got['ids'] == ref['ids'] and got['lp'] == ref['lp'],
          'S2 equals R2, tokens and log-probabilities (%d tokens; first different token %s)' % (len(got['ids']), first))
    for s in (1, 2, 3):
        e.release(S0 + s)
    print('engram_cut_test: %d failed' % fails)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
