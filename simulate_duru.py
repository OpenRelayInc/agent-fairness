#!/usr/bin/env python3
"""Compare Duru and original policies on a shared synthetic step engine.

The original simulate.py, workloads, cost totals, and HTTP router are untouched.
This separate engine has an explicit non-preemptive execution-slot limit below
the router admission cap. Active requests share workers exactly as in the old
processor-sharing model. There is no KV-memory, prefix cache, or GPU model.
"""

import argparse
import heapq
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from duru import DuruScheduler
from scheduler import Rejected
from simulate import (DEFAULT_WORKLOADS, MODEL, ROOT_OUTCOMES, Simulation,
                      fair_entitlement, load_scenarios, make_trace, p99,
                      root_rows, trace_fingerprint, write_rows)


MODES = ("fifo", "duru")


@dataclass(frozen=True)
class SyntheticCosts:
    """A decomposition of the original formula, not a measured cost predictor.

    Startup belongs to the first prefill chunk. Decode steps each generate one
    token after prefill. This is intentionally an abstract cost decomposition,
    not vLLM's exact prefill/first-token execution semantics. Context/cache state
    does not affect cost here, just as it does not in the original simulator.
    """

    prefill_chunk: int = 8192

    def __post_init__(self):
        if type(self.prefill_chunk) is not int or self.prefill_chunk <= 0:
            raise ValueError("prefill_chunk must be a positive integer")

    def prefill_steps(self, prompt_tokens):
        if type(prompt_tokens) is not int or prompt_tokens <= 0:
            raise ValueError("prompt_tokens must be a positive integer")
        return (prompt_tokens + self.prefill_chunk - 1) // self.prefill_chunk

    def step_cost(self, prompt_tokens, index):
        if type(index) is not int or index < 0:
            raise ValueError("step index must be a nonnegative integer")
        if index < self.prefill_steps(prompt_tokens):
            count = min(self.prefill_chunk, prompt_tokens - index * self.prefill_chunk)
            return count / 80_000 + (0.08 if index == 0 else 0)
        return 1 / 180

    def lookahead(self, prompt_tokens):
        # No output length or total request cost is passed to the predictor.
        return math.fsum(self.step_cost(prompt_tokens, i) for i in range(5))

    def steps(self, turn):
        if type(turn.output_tokens) is not int or turn.output_tokens <= 0:
            raise ValueError("output_tokens must be a positive integer")
        return self.prefill_steps(turn.input_tokens) + turn.output_tokens

    def total(self, turn):
        self.steps(turn)
        return 0.08 + turn.input_tokens / 80_000 + turn.output_tokens / 180


class StepSimulation(Simulation):
    """One accounting owner, bounded admission, and a distinct engine queue.

    Duru ranks waiting requests; active requests are never preempted for fairness.
    All accepted steps at a timestamp are credited before completion-driven
    admission. Queue expiry and cancellation win ties with step completion.
    """

    def __init__(self, scenario, trace, mode, *, engine_capacity=4, prefill_chunk=8192,
                 wait_threshold=None):
        if mode not in MODES:
            raise ValueError("unknown policy")
        if type(engine_capacity) is not int or not scenario.workers <= engine_capacity:
            raise ValueError("engine_capacity must be an integer >= workers")
        if wait_threshold is not None and (not math.isfinite(wait_threshold) or wait_threshold < 0):
            raise ValueError("wait_threshold must be finite and nonnegative")
        self.costs = SyntheticCosts(prefill_chunk)
        for workflow in trace:
            for turn in workflow.turns:
                if not math.isclose(turn.request.solo_work, self.costs.total(turn),
                                    rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("trace cost does not match the original synthetic formula")
        self.mode = mode
        self.is_duru = mode == "duru"
        self.wait_threshold = wait_threshold if self.is_duru else None
        super().__init__(scenario, trace, "fair" if self.is_duru else mode)
        if self.is_duru:
            self.scheduler = DuruScheduler(scenario.capacity, workers=scenario.workers,
                                           wait_threshold=self.wait_threshold,
                                           queue_timeout=scenario.queue_timeout,
                                           root_ttl=max(600, scenario.horizon))
        self.engine_capacity = engine_capacity
        self.engine_waiting = {}
        self.engine_started = {}
        self.step_index = {}
        self.accepted_work = {}
        self.accepted_steps = 0
        self.peak_engine_active = 0
        self.engine_overdue_starts = 0

    def start(self, request_id):
        # Router's 'running' means forwarded, not executing inside the engine.
        attempt = self.attempts[request_id]
        attempt.status, attempt.admitted = "running", self.now
        self.engine_waiting[request_id] = None
        self.step_index[request_id] = 0
        self.accepted_work[request_id] = 0.0

    def offer(self, request_id):
        if not self.is_duru:
            return super().offer(request_id)
        attempt = self.attempts[request_id]
        attempt.submitted = self.now
        try:
            status = self.scheduler.submit(attempt.turn.request, self.now,
                                           lookahead_s=self.costs.lookahead(attempt.turn.input_tokens))
        except Rejected as refused:
            self.terminal(request_id, "rejected", refused.code)
            return
        if status == "running":
            self.start(request_id)
        else:
            attempt.status = "queued"
        if attempt.turn.cancel_after is not None:
            heapq.heappush(self.cancels, (self.now + attempt.turn.cancel_after, request_id))

    def dispatch_engine(self):
        while self.engine_waiting and len(self.remaining) < self.engine_capacity:
            # Engine arrival is router admission in this zero-transport model.
            # Preserve insertion order on ties; router submission order may have
            # changed at admission and must not silently replace engine FCFS.
            request_id = (self.scheduler.choose_waiting(self.engine_waiting, self.now)
                          if self.mode == "duru" else next(iter(self.engine_waiting)))
            if self.mode == "duru" and self.scheduler.is_overdue(request_id, self.now):
                self.engine_overdue_starts += 1
            del self.engine_waiting[request_id]
            self.engine_started[request_id] = self.now
            turn = self.attempts[request_id].turn
            self.remaining[request_id] = self.costs.step_cost(turn.input_tokens, 0)
            self.peak_engine_active = max(self.peak_engine_active, len(self.remaining))

    def run(self):
        horizon = self.scenario.horizon
        while (at := self.next_event()) <= horizon:
            work = (at - self.now) * self.service_rate()
            for request_id in self.remaining:
                self.remaining[request_id] -= work
            self.now = at
            step_done = sorted(key for key, left in self.remaining.items() if left <= 1e-10)
            self.apply(self.scheduler.advance(at))
            while self.cancels and self.cancels[0][0] <= at:
                _, request_id = heapq.heappop(self.cancels)
                if self.attempts[request_id].status in ("queued", "running"):
                    self.remaining.pop(request_id, None)
                    self.engine_waiting.pop(request_id, None)
                    self.terminal(request_id, "canceled", "client_deadline")
                    self.apply(self.scheduler.cancel(request_id, at))
            completed = []
            for request_id in step_done:
                if request_id not in self.remaining:
                    continue
                turn = self.attempts[request_id].turn
                index = self.step_index[request_id]
                cost = self.costs.step_cost(turn.input_tokens, index)
                self.accepted_work[request_id] += cost
                self.accepted_steps += 1
                if self.is_duru:
                    self.scheduler.accepted(request_id, at, cost)
                self.step_index[request_id] += 1
                if self.step_index[request_id] == self.costs.steps(turn):
                    completed.append(request_id)
                else:
                    self.remaining[request_id] = self.costs.step_cost(turn.input_tokens, index + 1)
            for request_id in completed:
                del self.remaining[request_id]
                self.terminal(request_id, "completed", "")
                cost = 0 if self.is_duru else self.attempts[request_id].turn.request.solo_work
                self.apply(self.scheduler.finish(request_id, at, cost))
            while self.releases and self.releases[0][0] <= at:
                _, request_id = heapq.heappop(self.releases)
                self.offer(request_id)
            self.dispatch_engine()
        # Integrate entitlement, but do not credit a partially executed step.
        self.scheduler._tick(horizon)
        for attempt in self.attempts.values():
            if attempt.status in ("queued", "running", "unreleased"):
                attempt.status, attempt.ended, attempt.reason = "incomplete", horizon, "horizon"
        return list(self.attempts.values())

    def request_rows(self):
        rows = []
        for attempt in self.attempts.values():
            row = attempt.row()
            request_id = attempt.turn.request.id
            began = self.engine_started.get(request_id)
            engine_wait = ((began if began is not None else attempt.ended) - attempt.admitted
                           if attempt.admitted is not None else None)
            router_wait = ((attempt.admitted if attempt.admitted is not None else attempt.ended) - attempt.submitted
                           if attempt.submitted is not None else None)
            row.update(engine_started_s=began, engine_wait_s=engine_wait,
                       router_wait_observed_s=router_wait,
                       total_wait_s=(router_wait + (engine_wait or 0) if router_wait is not None else None),
                       accepted_work_s=self.accepted_work.get(request_id, 0.0))
            rows.append(row)
        return rows


def record_arm(scenario, trace, mode, *, engine_capacity=4, prefill_chunk=8192,
               wait_threshold=None):
    simulation = StepSimulation(scenario, trace, mode, engine_capacity=engine_capacity,
                                prefill_chunk=prefill_chunk, wait_threshold=wait_threshold)
    attempts = simulation.run()
    roots = root_rows(trace, attempts, scenario)
    requests = simulation.request_rows()
    # Independently reconstructed entitlement must agree with the online ledger.
    entitlement = fair_entitlement(((r["root"], r["agent"], r["submitted_s"], r["ended_s"])
                                    for r in requests if r["submitted_s"] is not None), scenario.workers)
    if simulation.is_duru:
        for root in roots:
            state = simulation.scheduler.roots.get(root["root"])
            if state is not None and not math.isclose(state.entitlement, entitlement[root["root"]], abs_tol=1e-8):
                raise AssertionError("online and offline entitlement disagree")
    completed = [r for r in roots if r["status"] == "completed"]
    successful_requests = [r for r in requests if r["status"] == "completed"]
    elapsed = max(r["arrival_s"] + r["elapsed_s"] for r in roots) - min(r["arrival_s"] for r in roots)
    stats = {
        "assigned_roots": len(roots),
        "root_outcomes": {s: sum(r["status"] == s for r in roots) for s in ROOT_OUTCOMES},
        "completed_by_deadline": sum(r["by_deadline"] for r in roots),
        "root_deadline_s": scenario.root_deadline,
        "simulated_elapsed_s": elapsed,
        "p99_raw_slowdown_completed_roots": p99(r["raw_slowdown"] for r in completed),
        "p99_normalized_slowdown_completed_roots": p99(r["normalized_slowdown"] for r in completed),
        "p99_elapsed_s_completed_roots": p99(r["elapsed_s"] for r in completed),
        "p99_wait_s_completed_requests": p99(r["wait_s"] for r in successful_requests),
        "p99_engine_wait_s_completed_requests": p99(r["engine_wait_s"] for r in successful_requests),
        "p99_total_wait_s_completed_requests": p99(r["total_wait_s"] for r in successful_requests),
        "mean_wait_s_completed_requests": (sum(r["wait_s"] for r in successful_requests) / len(successful_requests)
                                           if successful_requests else None),
        "completed_roots_per_s": len(completed) / elapsed if elapsed else 0,
        "successful_output_tokens_per_s": (sum(r["target_output_tokens"] for r in successful_requests) / elapsed
                                           if elapsed else 0),
        "accepted_steps": simulation.accepted_steps,
        "peak_admitted_requests": simulation.scheduler.stats["peak_running"],
        "peak_engine_active": simulation.peak_engine_active,
        "wait_threshold_s": simulation.wait_threshold,
        "router_overdue_admissions": simulation.scheduler.stats["router_overdue_admissions"],
        "engine_overdue_starts": simulation.engine_overdue_starts,
        "max_total_wait_s_completed_requests": max((r["total_wait_s"] for r in successful_requests), default=None),
    }
    return stats, requests, roots


def compare(scenarios, seed, out, *, engine_capacity=4, prefill_chunk=8192, modes=None,
            wait_threshold=None):
    if modes is None:
        modes = MODES
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": MODEL, "engine": "synthetic_steps_processor_sharing", "seed": seed,
               "engine_capacity": engine_capacity, "prefill_chunk": prefill_chunk,
               "cost_model": "0.08 + input_tokens/80000 + output_tokens/180",
               "cost_estimator": "simulator_oracle_no_measurement_or_prediction_error",
               "duru_reference": "selectriclee/dynamo@81aeb38d7a",
               "wait_threshold_s": wait_threshold,
               "verdict": "synthetic_only_no_deployment_decision", "scenarios": {}}
    for scenario in scenarios:
        trace = make_trace(scenario, seed)
        result = {"config": asdict(scenario), "trace_sha256": trace_fingerprint(trace), "arms": {}}
        for mode in modes:
            stats, requests, roots = record_arm(scenario, trace, mode, engine_capacity=engine_capacity,
                                               prefill_chunk=prefill_chunk, wait_threshold=wait_threshold)
            arm_dir = out / scenario.name / mode
            arm_dir.mkdir(parents=True, exist_ok=True)
            write_rows(arm_dir / "requests.csv", requests)
            write_rows(arm_dir / "roots.csv", roots)
            result["arms"][mode] = stats
        summary["scenarios"][scenario.name] = result
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def print_summary(summary):
    print("Synthetic step engine; successful-completion percentiles. No GPU/KV model. Strict router cap.")
    if summary["wait_threshold_s"] is not None:
        print(f"Duru oldest-overdue override at {summary['wait_threshold_s']:g}s total waiting; not a hard latency bound.")
    print(f"{'scenario':<10} {'mode':<12} {'done/all':>9} {'deadline':>8} {'p99 U':>8} "
          f"{'router wait':>12} {'engine wait':>12} {'total wait':>12}")
    for name, data in summary["scenarios"].items():
        for mode, arm in data["arms"].items():
            def fmt(key):
                value = arm[key]
                return f"{value:.2f}" if value is not None else "n/a"
            print(f"{name:<10} {mode:<12} {arm['root_outcomes']['completed']:>4}/{arm['assigned_roots']:<4} "
                  f"{arm['completed_by_deadline']:>8} {fmt('p99_normalized_slowdown_completed_roots'):>8} "
                  f"{fmt('p99_wait_s_completed_requests'):>12} {fmt('p99_engine_wait_s_completed_requests'):>12} "
                  f"{fmt('p99_total_wait_s_completed_requests'):>12}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workloads", type=Path, default=DEFAULT_WORKLOADS)
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--engine-capacity", type=int, default=4,
                        help="non-preemptive execution slots, independent of the router cap (default: 4)")
    parser.add_argument("--prefill-chunk", type=int, default=8192)
    parser.add_argument("--wait-threshold", type=float, default=50,
                        help="Duru only: oldest request waiting this many seconds goes first (default: 50)")
    parser.add_argument("--mode", choices=MODES, action="append", help="repeat to select policies; default: all compatible modes")
    args = parser.parse_args()
    try:
        scenarios = load_scenarios(args.workloads)
        chosen = [scenarios[name] for name in args.scenario] if args.scenario else scenarios.values()
        print_summary(compare(chosen, args.seed, args.out, engine_capacity=args.engine_capacity,
                              prefill_chunk=args.prefill_chunk, modes=args.mode or MODES,
                              wait_threshold=args.wait_threshold))
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
