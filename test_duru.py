import math
import unittest

from duru import DuruScheduler
from scheduler import Rejected, Request, Scheduler
from simulate import Workflow, record_arm as original_arm
from simulate_duru import MODES, StepSimulation, SyntheticCosts, record_arm
from test_simulate import scenario
from simulate import Turn


def turn(root, label="only", *, prompt=100, output=10, after=(), gap=0,
         agent="leader", cancel_after=None):
    cost = 0.08 + prompt / 80_000 + output / 180
    req = Request(f"{root}/{label}", root, f"{root}/{agent}", cost, prompt * 4 + 256)
    return Turn(req, tuple(f"{root}/{p}" for p in after), gap, prompt, output, cancel_after)


class CostTest(unittest.TestCase):
    def test_step_costs_conserve_original_total_at_chunk_boundaries(self):
        costs = SyntheticCosts()
        for prompt in (1, 8191, 8192, 8193, 40_000, 120_000):
            for output in (1, 190, 540):
                t = turn("root", prompt=prompt, output=output)
                self.assertAlmostEqual(math.fsum(costs.step_cost(prompt, i)
                                                for i in range(costs.steps(t))), t.request.solo_work)

    def test_five_step_lookahead_uses_chunks_then_decode_not_full_output_length(self):
        costs = SyntheticCosts(prefill_chunk=100)
        self.assertAlmostEqual(costs.lookahead(250), 0.08 + 250 / 80_000 + 2 / 180)
        # A long prompt's prediction does not include all future prefill chunks.
        self.assertAlmostEqual(costs.lookahead(10000), 0.08 + 500 / 80_000)
        self.assertEqual(costs.lookahead(turn("a", output=1).input_tokens),
                         costs.lookahead(turn("b", output=1000).input_tokens))


class AccountingTest(unittest.TestCase):

    def test_bootstrap_does_not_prioritize_short_output_for_the_same_prompt(self):
        costs = SyntheticCosts()
        a, b = turn("a", output=10), turn("b", output=1000)
        scheduler = DuruScheduler(1)
        scheduler.submit(a.request, 0, lookahead_s=costs.lookahead(a.input_tokens))
        scheduler.submit(b.request, 0, lookahead_s=costs.lookahead(b.input_tokens))
        scheduler.advance(1)
        self.assertEqual(scheduler.request_score(a.request.id), scheduler.request_score(b.request.id))
        original = Scheduler("fair", 1)
        original.submit(a.request, 0)
        original.submit(b.request, 0)
        self.assertGreater(original.score("a", 1), original.score("b", 1))

    def test_completed_steps_change_score_before_turn_completion_and_survive_cancel(self):
        scheduler = DuruScheduler(1)
        t = turn("a")
        scheduler.submit(t.request, 0, lookahead_s=0.5)
        scheduler.accepted(t.request.id, 1, 0.25)
        self.assertEqual(scheduler.request_score(t.request.id), 4)
        scheduler.cancel(t.request.id, 2)
        scheduler.advance(10)  # no entitlement during the tool-only gap
        self.assertEqual(scheduler.roots["a"].work, 0.25)
        self.assertEqual(scheduler.roots["a"].entitlement, 2)
        next_turn = turn("a", "next")
        scheduler.submit(next_turn.request, 10, lookahead_s=100)
        self.assertEqual(scheduler.request_score(next_turn.request.id), 8)

    def test_completion_never_credits_the_whole_turn_again(self):
        scheduler = DuruScheduler(1)
        t = turn("a")
        scheduler.submit(t.request, 0, lookahead_s=1)
        scheduler.accepted(t.request.id, 1, t.request.solo_work)
        with self.assertRaisesRegex(ValueError, "whole-turn"):
            scheduler.finish(t.request.id, 1, t.request.solo_work)
        scheduler.finish(t.request.id, 1)
        self.assertAlmostEqual(scheduler.roots["a"].work, t.request.solo_work)
        self.assertFalse(scheduler.lookahead)
        self.assertEqual(scheduler.stats["completed"], 1)

    def test_request_specific_bootstrap_with_shared_root_and_strict_cap(self):
        scheduler = DuruScheduler(1, queue_timeout=100)
        blocker, big, small = turn("blocker"), turn("r", "big", agent="a"), turn("r", "small", agent="b")
        scheduler.submit(blocker.request, 0, lookahead_s=1)
        scheduler.submit(big.request, 0, lookahead_s=10)
        scheduler.submit(small.request, 0, lookahead_s=1)
        scheduler.advance(50)
        self.assertEqual(len(scheduler.running), 1)  # strict admission cap
        self.assertEqual(scheduler.roots["r"].entitlement, 25)
        self.assertEqual(scheduler.request_score(small.request.id), 25)
        self.assertEqual(scheduler.request_score(big.request.id), 2.5)
        events = scheduler.finish(blocker.request.id, 50)
        self.assertEqual(events[0].id, small.request.id)

    def test_rejection_does_not_overwrite_prediction_and_expiry_cleans_it(self):
        scheduler = DuruScheduler(1, queue_timeout=1)
        a, b = turn("a"), turn("b")
        scheduler.submit(a.request, 0, lookahead_s=1)
        with self.assertRaises(Rejected):
            scheduler.submit(a.request, 0, lookahead_s=99)
        self.assertEqual(scheduler.lookahead[a.request.id], 1)
        scheduler.submit(b.request, 0, lookahead_s=2)
        self.assertEqual(scheduler.advance(1)[0].status, "expired")
        self.assertNotIn(b.request.id, scheduler.lookahead)


class WaitingThresholdTest(unittest.TestCase):
    def scheduler(self, **kwargs):
        s = DuruScheduler(1, wait_threshold=5, queue_timeout=100, **kwargs)
        s.submit(turn("block").request, 0, lookahead_s=1)
        s.submit(turn("old").request, 0, lookahead_s=10)
        s.submit(turn("young").request, 2, lookahead_s=1)
        return s

    def test_highest_score_before_threshold_and_oldest_at_threshold(self):
        s = self.scheduler()
        s.advance(4)
        self.assertEqual(s.choose_waiting(s.pending, 4), "young/only")
        s.advance(5)
        self.assertGreater(s.request_score("young/only"), s.request_score("old/only"))
        self.assertEqual(s.choose_waiting(s.pending, 5), "old/only")
        self.assertEqual(len(s.running), 1)  # overdue does not bypass the cap
        self.assertEqual(s.finish("block/only", 5)[0].id, "old/only")
        self.assertEqual(s.stats["router_overdue_admissions"], 1)

    def test_multiple_overdue_requests_use_oldest_not_largest_score(self):
        s = self.scheduler()
        s.advance(10)
        self.assertEqual(s.choose_waiting(s.pending, 10), "old/only")
        s.finish("block/only", 10)
        self.assertEqual(s.finish("old/only", 10)[0].id, "young/only")

    def test_equal_arrival_overdue_requests_keep_insertion_order(self):
        s = DuruScheduler(1, wait_threshold=1)
        s.submit(turn("block").request, 0, lookahead_s=1)
        s.submit(turn("z").request, 0, lookahead_s=100)
        s.submit(turn("a").request, 0, lookahead_s=1)
        self.assertEqual(s.finish("block/only", 1)[0].id, "z/only")

    def test_threshold_is_not_expiration_or_an_execution_preemption(self):
        trace = (Workflow("a", 0, (turn("a", output=100),)),
                 Workflow("b", 0, (turn("b"),)))
        stats, rows, _ = record_arm(scenario(), trace, "duru", engine_capacity=1, wait_threshold=0.01)
        self.assertEqual(stats["root_outcomes"]["completed"], 2)
        self.assertAlmostEqual(rows[0]["ended_s"], trace[0].turns[0].request.solo_work)
        self.assertGreater(rows[1]["total_wait_s"], 0.01)
        self.assertEqual(stats["peak_admitted_requests"], 1)
        self.assertEqual(stats["peak_engine_active"], 1)

    def test_age_is_carried_from_router_to_engine_and_overrides_engine_score(self):
        trace = (Workflow("old", 0, (turn("old", prompt=100000),)),
                 Workflow("young", 4, (turn("young", prompt=100),)))
        winners = {}
        for threshold in (None, 5):
            sim = StepSimulation(scenario(capacity=2), trace, "duru",
                                 engine_capacity=1, wait_threshold=threshold)
            sim.offer("old/only")
            sim.now = 4
            sim.offer("young/only")
            sim.now = 6
            sim.scheduler.advance(6)
            sim.dispatch_engine()
            winners[threshold] = next(iter(sim.remaining))
        self.assertEqual(winners, {None: "young/only", 5: "old/only"})

    def test_zero_threshold_reproduces_fcfs_at_both_queues(self):
        trace = (Workflow("a", 0, (turn("a", output=30), turn("a", "next", after=("only",)))),
                 Workflow("b", .03, (turn("b", prompt=10000),)),
                 Workflow("c", .1, (turn("c"),)))
        config = scenario(capacity=2)
        _, fifo, _ = record_arm(config, trace, "fifo", engine_capacity=1)
        _, aged, _ = record_arm(config, trace, "duru", engine_capacity=1, wait_threshold=0)
        for a, b in zip(fifo, aged):
            for key in ("submitted_s", "admitted_s", "engine_started_s", "ended_s", "total_wait_s"):
                self.assertAlmostEqual(a[key], b[key])

    def test_invalid_threshold_is_rejected(self):
        for threshold in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                DuruScheduler(1, wait_threshold=threshold)

    def test_expiry_and_cancellation_clean_arrival_state(self):
        s = DuruScheduler(1, wait_threshold=0.1, queue_timeout=1)
        s.submit(turn("a").request, 0, lookahead_s=1)
        s.submit(turn("b").request, 0, lookahead_s=1)
        self.assertEqual(s.advance(1)[0].status, "expired")
        self.assertNotIn("b/only", s.arrivals)
        s.cancel("a/only", 1)
        self.assertFalse(s.arrivals)


class EngineTest(unittest.TestCase):

    def test_engine_fifo_uses_forwarding_order_not_original_router_arrival(self):
        trace = (Workflow("a", 0, (turn("a"),)), Workflow("b", 0, (turn("b"),)))
        simulation = StepSimulation(scenario(capacity=2), trace, "fifo", engine_capacity=1)
        simulation.attempts["a/only"].submitted = 0
        simulation.attempts["b/only"].submitted = 1
        simulation.now = 2
        simulation.start("b/only")
        simulation.start("a/only")
        simulation.dispatch_engine()
        self.assertEqual(list(simulation.remaining), ["b/only"])

    def test_engine_priority_changes_waiting_order_without_preempting_active_request(self):
        trace = (Workflow("a", 0, (turn("a", output=100),)),
                 Workflow("b", 0, (turn("b", prompt=100000),)),
                 Workflow("c", 0, (turn("c", prompt=100),)))
        runs = {}
        for mode in ("fifo", "duru"):
            simulation = StepSimulation(scenario(capacity=3), trace, mode, engine_capacity=1)
            simulation.run()
            rows = {r["root"]: r for r in simulation.request_rows()}
            runs[mode] = rows
            self.assertAlmostEqual(rows["a"]["ended_s"], trace[0].turns[0].request.solo_work)
            self.assertEqual(rows["a"]["engine_started_s"], 0)
            self.assertEqual(simulation.peak_engine_active, 1)
            self.assertEqual(simulation.scheduler.stats["peak_running"], 3)
            self.assertTrue(all(r["wait_s"] == 0 for r in rows.values()))
        self.assertLess(runs["fifo"]["b"]["engine_started_s"], runs["fifo"]["c"]["engine_started_s"])
        self.assertLess(runs["duru"]["c"]["engine_started_s"], runs["duru"]["b"]["engine_started_s"])

    def test_no_engine_queue_matches_original_fifo_service_model(self):
        trace = (Workflow("a", 0, (turn("a", output=30),)),
                 Workflow("b", 0.03, (turn("b", prompt=10000),)),
                 Workflow("c", 0.1, (turn("c"),)))
        config = scenario(capacity=2)
        _, original, _ = original_arm(config, trace, "fifo")
        stats, stepped, _ = record_arm(config, trace, "fifo", engine_capacity=2)
        for old, new in zip(original, stepped):
            for key in ("submitted_s", "admitted_s", "ended_s", "wait_s"):
                self.assertAlmostEqual(old[key], new[key])
            self.assertEqual(new["engine_wait_s"], 0)
            self.assertAlmostEqual(new["accepted_work_s"], new["solo_work_s"])
        self.assertLessEqual(stats["peak_admitted_requests"], 2)

    def test_cancellation_keeps_accepted_prefill_but_discards_partial_decode(self):
        prefill = 0.08 + 100 / 80000
        trace = (Workflow("a", 0, (turn("a", cancel_after=prefill + 0.5 / 180),
                                    turn("a", "next", after=("only",)))),)
        simulation = StepSimulation(scenario(), trace, "duru", engine_capacity=1)
        simulation.run()
        rows = simulation.request_rows()
        self.assertEqual([r["status"] for r in rows], ["canceled", "blocked"])
        self.assertAlmostEqual(rows[0]["accepted_work_s"], prefill)
        self.assertAlmostEqual(simulation.scheduler.roots["a"].work, prefill)
        self.assertFalse(simulation.remaining)
        self.assertFalse(simulation.engine_waiting)

    def test_engine_wait_cancellation_and_router_expiry_do_not_get_work_credit(self):
        trace = (Workflow("a", 0, (turn("a", output=1000),)),
                 Workflow("b", 0, (turn("b", cancel_after=0.05),)),
                 Workflow("c", 0, (turn("c"),)))
        config = scenario(capacity=2, queue_timeout=0.01)
        simulation = StepSimulation(config, trace, "duru", engine_capacity=1)
        simulation.run()
        rows = simulation.request_rows()
        self.assertEqual([r["status"] for r in rows], ["completed", "canceled", "expired"])
        self.assertEqual(rows[1]["accepted_work_s"], 0)
        self.assertEqual(rows[1]["engine_wait_s"], 0.05)
        self.assertEqual(rows[2]["accepted_work_s"], 0)
        self.assertEqual(rows[2]["router_wait_observed_s"], 0.01)

    def test_fork_join_and_tool_gaps_use_the_same_online_offline_entitlement(self):
        trace = (Workflow("a", 0, (turn("a", "start"),
                                    turn("a", "child1", after=("start",), gap=3, agent="c1"),
                                    turn("a", "child2", after=("start",), gap=3, agent="c2"),
                                    turn("a", "join", after=("child1", "child2"), gap=5))),)
        for mode in MODES:
            _, requests, roots = record_arm(scenario(capacity=3), trace, mode, engine_capacity=2)
            self.assertTrue(all(r["status"] == "completed" for r in requests))
            self.assertAlmostEqual(roots[0]["normalized_slowdown"], 1)
            self.assertGreaterEqual(requests[3]["submitted_s"], max(requests[1]["ended_s"], requests[2]["ended_s"]) + 5)

    def test_horizon_counts_wait_but_only_completed_steps_as_work(self):
        trace = (Workflow("a", 0, (turn("a", output=10000),)),)
        stats, requests, roots = record_arm(scenario(), trace, "duru", engine_capacity=1)
        self.assertEqual(stats["root_outcomes"]["incomplete"], 1)
        self.assertEqual(requests[0]["ended_s"], 20)
        self.assertLessEqual(requests[0]["accepted_work_s"], 20)
        self.assertGreater(requests[0]["accepted_work_s"], 20 - 1 / 180)
        self.assertEqual(roots[0]["entitled_work_s"], 20)


if __name__ == "__main__":
    unittest.main()
