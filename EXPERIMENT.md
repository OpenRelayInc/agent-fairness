# Comparing workflow admission policies

A workflow has a root ID and one or more agents. The replay uses causal
dependencies between model calls and represents subagent forks and joins.
The scheduler allocates a reference share of capacity to each workflow with
outstanding inference, split among its outstanding agents. Tool-only gaps earn no
entitlement. The fairness score divides accumulated entitlement by completed
standalone-equivalent work. Before the first completion, the scheduler uses the
smallest estimated cost among the workflow’s outstanding turns as the denominator.

| Policy | Admission at a shared concurrency limit |
| --- | --- |
| Bypass | Admit into a free slot or return a capacity rejection. |
| FIFO | Queue excess work and admit by arrival order when a slot opens. |
| Fair | Use the same queue bounds and admit from the workflow furthest behind its share. |

The router uses one scheduler and one engine target. It changes admission order
when a slot opens. Engine batching, preemption, KV placement, and GPU capacity
remain under the engine’s control. The scheduler uses per-turn costs rather than
the per-iteration estimates described in the [Duru paper, §5](https://arxiv.org/abs/2611.23558).
Replay clients send workflow, agent, and cost information in experiment headers,
which the router consumes before forwarding the request.

## Compare three policies on a private GPU

Use an engine that supports streaming Chat Completions, usage reports, fixed output
lengths via `max_tokens` with `ignore_eos`, and the vLLM `cache_salt` parameter.
Run the router, engine, and driver on the same machine. Record your engine image,
weights, flags and resource limits in an `engine.json` file. The driver checks the
manifest digest across arms. Inspect and verify the actual engine configuration
separately.

1. Start the router in bypass mode. Set the upstream, served model, and desired
   capacity, and carry the same settings through the scored arms.

   ```sh
   .venv/bin/python router.py --upstream http://127.0.0.1:8001 --port 8088 \
     --served-model local-model --capacity 8 --queue-timeout 180 \
     --request-timeout 300 --mode bypass
   ```

2. From another terminal, measure each generated turn in isolation. The driver
   includes each turn’s causal prompt history and reuses these costs across arms.

   ```sh
   .venv/bin/python gpu_replay.py calibrate \
     --url http://127.0.0.1:8088 --engine-url http://127.0.0.1:8001 \
     --workloads workloads.json --scenario mixed --seed 42 \
     --engine-manifest engine.json --capacity 8 --request-timeout 300 \
     --out results/calibration
   ```

3. Score bypass first. For FIFO and fair, restart only the local router using the
   corresponding mode, keeping every other setting fixed. Set the shell variable
   `mode` to match the running router for each invocation.

   ```sh
   mode=bypass
   .venv/bin/python gpu_replay.py run-arm \
     --url http://127.0.0.1:8088 --engine-url http://127.0.0.1:8001 \
     --workloads workloads.json --scenario mixed --seed 42 \
     --engine-manifest engine.json --calibration results/calibration \
     --capacity 8 --request-timeout 300 --root-timeout 600 --time-scale 0.01 \
     --mode "$mode" --out "results/$mode"
   ```

4. Verify the paired inputs and compare outputs.

   ```sh
   .venv/bin/python gpu_replay.py compare --out results/comparison.json \
     results/bypass results/fifo results/fair
   ```

Each scored arm writes request and workflow CSVs, a JSON summary, and engine
metrics captured before and after the arm. Fresh salts separate prefix reuse
across roots and arms while retaining reuse within each root. Cache contents from
previous arms can still occupy memory. Repeat arm orderings for consequential
comparisons.

## Read the results

- Count outcomes across all assigned workflows first. Rejections and failures
  change the mix of work included in successful percentiles.
- Compare FIFO and fairness on shared completed workflows for normalized
  slowdown. When successful request sets differ, use the same successful request
  IDs from both CSVs for queue wait and time to first token. The driver checks
  that successful responses match their fixed output-token targets.
- Check router queue wait and engine wait independently. A better workflow
  fairness score can coexist with higher request latency.
- A small time scale compresses arrivals and tool gaps to raise offered load.
  Measure realistic arrival rates separately before making serving decisions.


## Duru with a waiting-time threshold

The separate step simulator adapts Duru's accepted-work accounting from
`selectriclee/dynamo@81aeb38d7a` and adds an oldest-overdue priority rule to both
router and engine waiting queues. Admission always respects the router cap.
At each available slot, the oldest candidate whose total waiting age has reached
`--wait-threshold` goes first; otherwise the highest Duru score goes first.
Age starts at router submission and carries into the engine queue. Equal ages
retain queue insertion order. Running requests are never preempted, and existing
queue timeouts still apply. The threshold is not a hard latency bound: occupied
slots or older overdue requests can delay a request beyond it.

Group entitlement grows at `min(active_agents, workers / active_groups)` while
requests wait or execute. Tool-only gaps earn no entitlement. The score is `E/W`
after the group has accepted work; before that it uses `E / predicted_next_five_steps`.
Only completed accepted steps add work, including work accepted before cancellation.
Partial steps do not add work, and completion does not credit the whole turn again.

The synthetic cost remains `0.08 + input_tokens / 80000 + output_tokens / 180`.
Prefill chunks cost `new_tokens / 80000`, with the startup cost on the first chunk;
decode steps cost `1 / 180`. The lookahead uses input length, never target output
length. Both execution and prediction use the same synthetic costs, so this is
an oracle estimator with no calibration error. Engine slots are non-preemptive
and share worker capacity. This model does not capture GPU execution, batching,
KV pressure, prefix reuse, or context-dependent decode cost.

### Simulation results

The November 26 run compared FCFS against Duru with a
50-second threshold on mixed-workload seeds 42 to 51: strict router cap 8,
4 engine slots, 144 workflows per seed, and a 60-second workflow deadline.

| Metric | FCFS | Duru with 50-second threshold |
| --- | ---: | ---: |
| Completed workflows | 1,440 | 1,440 |
| Completed by deadline | 552 | 716 |
| Mean of per-seed p99 normalized slowdown | 2.780 | 1.683 |
| Mean of per-seed p99 total waiting (s) | 44.63 | 54.66 |

The mean paired slowdown reduction was 39.4%, with improvement in all ten seeds.
The mean paired waiting increase was 27.7%, ranging from 0.5% to 76.0%; waiting
increased in every seed. Seeds 42 to 44 had been explored previously. On the new
seeds 45 to 51, the mean paired slowdown reduction was 39.8% and waiting increased
by 34.6%. These are per-seed comparisons, not pooled percentiles. Percentiles
cover successful completions only. The threshold does not guarantee a wait bound.

### Reproduction

`experiments/simulation-20261126/wait50-multiseed.csv` preserves the saved
per-seed results and trace fingerprints. Its `ours` columns mean Duru with the
50-second threshold. The reproduction script checks these results against the
scoped implementation, including completion counts, deadlines, slowdown, waiting,
and both capacity limits. The accompanying source hashes identify this PR's
simulation files, which omit the other experimental policies.

From the repository root, with `requirements.txt` installed:

```sh
python3.12 -W error -m unittest discover -p 'test_*.py' -v
python3.12 experiments/simulation-20261126/reproduce.py \
  --out results/wait50-reproduced
shasum -a 256 -c experiments/simulation-20261126/source-sha256.txt
```

Output request CSVs separate router waiting, engine waiting, total waiting, and
accepted work. For unfinished requests, waiting is observed through termination
or the simulation horizon. Summaries use successful-completion percentiles, so
inspect outcome counts alongside latency. These synthetic results do not
establish deployment performance.
