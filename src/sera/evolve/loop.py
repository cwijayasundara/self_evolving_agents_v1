# src/sera/evolve/loop.py
from sera.eval.evaluate import evaluate
from sera.evolve.mine import build_evidence_bundle
from sera.evolve.propose import apply_edit, parallel_propose
from sera.evolve.validate import accept, merge_accepted
from sera.harness.registry import append_audit, save_harness
from sera.harness.schema import Harness


def self_harness_loop(h0, in_tasks, out_tasks, *, model, tools, cache_dir, runs_dir,
                      threshold, rounds, k, runner=None, extra_records=()) -> Harness:
    harness = h0
    save_harness(harness, 0, runs_dir)
    for t in range(rounds):
        base_in = evaluate(harness, in_tasks, model=model, tools=tools,
                           cache_dir=cache_dir, threshold=threshold, runner=runner)
        base_ho = evaluate(harness, out_tasks, model=model, tools=tools,
                           cache_dir=cache_dir, threshold=threshold, runner=runner)
        # Mine held-in eval failures plus any real `sera run` failures (the bridge):
        # both inform WHAT to fix; the held-out delta below still gates what is kept.
        bundle = build_evidence_bundle(list(base_in.records) + list(extra_records))
        if not bundle:
            append_audit({"round": t, "decision": "stop", "reason": "no failures"}, runs_dir)
            break
        proposals = parallel_propose(harness, bundle, model=model, k=k)
        accepted = []
        for edit in proposals:
            candidate = apply_edit(harness, edit)
            cand_in = evaluate(candidate, in_tasks, model=model, tools=tools,
                               cache_dir=cache_dir, threshold=threshold, runner=runner)
            cand_ho = evaluate(candidate, out_tasks, model=model, tools=tools,
                               cache_dir=cache_dir, threshold=threshold, runner=runner)
            d_in = cand_in.passed - base_in.passed
            d_ho = cand_ho.passed - base_ho.passed
            decision = accept(d_in, d_ho)
            append_audit({"round": t, "surface": edit.surface, "delta_in": d_in,
                          "delta_ho": d_ho, "decision": "accept" if decision else "reject",
                          "audit": edit.audit}, runs_dir)
            if decision:
                accepted.append(edit)
        harness = merge_accepted(harness, accepted) if accepted else harness
        save_harness(harness, t + 1, runs_dir)
    return harness
