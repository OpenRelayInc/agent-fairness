"""Simulator adapter for Duru's accepted-work / next-five-step policy.

Policy reference: selectriclee/dynamo@81aeb38d7a, duru_router/scoring.py.
The request-count cap is always strict. Waiting age can override score priority.
This adapter has no IPC or real-engine integration. The simulator supplies accepted
step costs and a request-specific lookahead prediction; total turn cost is not
used for scheduling. The host still enforces one outstanding request per agent.
"""

import math

from scheduler import Event, Scheduler


class DuruScheduler(Scheduler):
    """Reuse the bounded admission queue with live accepted-work accounting."""

    def __init__(self, capacity, *, wait_threshold=None, **kwargs):
        if wait_threshold is not None and (not math.isfinite(wait_threshold) or wait_threshold < 0):
            raise ValueError("wait_threshold must be finite and nonnegative")
        super().__init__("fair", capacity, **kwargs)
        self.mode = "duru"
        self.lookahead = {}
        self.arrivals = {}
        self.wait_threshold = wait_threshold

    def submit(self, request, now, *, lookahead_s):
        if not math.isfinite(lookahead_s) or lookahead_s <= 0:
            raise ValueError("lookahead_s must be finite and positive")
        # Install only after successful admission validation: a duplicate request
        # must not replace the prediction for the original request.
        status = super().submit(request, now)
        self.lookahead[request.id] = lookahead_s
        self.arrivals[request.id] = now
        return status

    def is_overdue(self, request_id, now):
        return self.wait_threshold is not None and now - self.arrivals[request_id] >= self.wait_threshold

    def choose_waiting(self, request_ids, now):
        """Oldest overdue first, otherwise highest U; input order breaks ties.

        Age starts at router submission and is not reset on engine admission.
        Only waiting candidates call this; active execution is not preempted.
        This priority override cannot guarantee a wall-clock waiting bound.
        """
        candidates = tuple(request_ids)
        overdue = [key for key in candidates if self.is_overdue(key, now)]
        if overdue:
            return min(overdue, key=self.arrivals.__getitem__)
        return max(candidates, key=self.request_score)

    def request_score(self, request_id):
        request = self.running.get(request_id) or self.pending[request_id]
        state = self.roots[request.root]
        denominator = state.work if state.work > 0 else self.lookahead[request_id]
        return state.entitlement / denominator

    def _score(self, root):
        """Root diagnostic; queue decisions always use request-specific scores."""
        state = self.roots[root]
        if state.work > 0:
            return state.entitlement / state.work
        return max((self.request_score(r.id)
                    for r in (*self.running.values(), *self.pending.values())
                    if r.root == root), default=0.0)

    def accepted(self, request_id, now, solo_cost):
        """Credit one completed, accepted step, before making new decisions.

        The simulation owns exactly-once step delivery. Partial execution and
        output from a request cancelled at this timestamp must not call this.
        """
        if not math.isfinite(solo_cost) or solo_cost <= 0:
            raise ValueError("accepted step cost must be finite and positive")
        request = self.running[request_id]
        self._tick(now)
        self.roots[request.root].work += solo_cost
        self.stats["accepted_steps"] += 1

    def _drain(self, now):
        events = []
        for request_id in list(self.pending):
            if now >= self._enqueued[request_id] + self.queue_timeout:
                request = self._pop_pending(request_id)
                self.lookahead.pop(request_id)
                self.arrivals.pop(request_id)
                self.roots[request.root].last_seen = now
                self.stats["expired"] += 1
                events.append(Event(request_id, "expired"))
        while self.pending and len(self.running) < self.capacity:
            # Stable dictionary order gives FCFS ties, as in the host scheduler.
            request_id = self.choose_waiting(self.pending, now)
            if self.is_overdue(request_id, now):
                self.stats["router_overdue_admissions"] += 1
            self.running[request_id] = self._pop_pending(request_id)
            self.stats["admitted"] += 1
            self.stats["peak_running"] = max(self.stats["peak_running"], len(self.running))
            events.append(Event(request_id, "admitted"))
        return events

    def finish(self, request_id, now, completed_work=0.0):
        if completed_work != 0:
            raise ValueError("Duru credits accepted steps, not whole-turn completion")
        self._tick(now)
        request = self.running.pop(request_id, None)
        if request is not None:
            self.roots[request.root].last_seen = now
            self.stats["completed"] += 1
            self.lookahead.pop(request_id)
            self.arrivals.pop(request_id)
        return self._drain(now)

    def cancel(self, request_id, now):
        # Earned work remains in the root's history through later tool gaps/calls.
        events = super().cancel(request_id, now)
        self.lookahead.pop(request_id, None)
        self.arrivals.pop(request_id, None)
        return events
