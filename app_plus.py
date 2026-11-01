"""
ML-Enhanced Real-Time Task Scheduler
------------------------------------
A self-contained Streamlit app that simulates a single-CPU real-time system and
compares three scheduling policies on the same workload:

    FIFO    first come, first served
    EDF     earliest absolute deadline first (never uses ML predictions)
    ML-EDF  EDF-inspired policy that uses ML-predicted execution time and
            ML-predicted deadline-miss probability

Run with:   streamlit run app_plus.py

app_plus.py = app.py (unchanged) + blueprint gaps + RTOS lab. app.py itself is never modified.
"""

from __future__ import annotations

import hashlib
import json
import math
from io import BytesIO, StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
SCHEDULERS = ["FIFO", "EDF", "ML-EDF"]
EXTRA_POLICIES = ["RTOS-FP"]  # optional FreeRTOS-style scheduler
ALL_POLICIES = SCHEDULERS + EXTRA_POLICIES
COLORS = {"FIFO": "#64748B", "EDF": "#2563EB", "ML-EDF": "#7C3AED", "RTOS-FP": "#0F766E"}
INK, MUTED, LINE = "#14213D", "#5A6785", "#E2E8F2"
GOOD, BAD, IDLE_C, SWITCH_C = "#1F9D63", "#E5484D", "#CBD5E1", "#F59F00"
DEFS = {
    "FIFO": "First come, first served. It ignores deadlines.",
    "EDF": "Always runs the task whose deadline is nearest.",
    "ML-EDF": "EDF plus machine-learning guesses of run time and lateness risk.",
    "RTOS-FP": "Fixed priorities with round-robin time slices, like FreeRTOS by default.",
}
SCENARIOS = {
    "Relaxed": ("Light", "Tasks arrive slowly and deadlines are generous. Most schedulers cope."),
    "Busy": ("Moderate", "The processor stays busy and deadlines are tight."),
    "Overloaded": ("Overloaded", "More work arrives than fits, so some deadlines must be missed."),
}
SCENARIO_OF = {v[0]: k for k, v in SCENARIOS.items()}

# Task types are workload LABELS. IO tasks are NOT simulated as blocking on I/O.
TASK_TYPES = ["CPU", "IO", "PERIODIC", "APERIODIC"]
TYPE_COST = {"CPU": 0.8, "IO": 0.4, "PERIODIC": 0.5, "APERIODIC": 1.2}
TYPE_CODE = {t: i for i, t in enumerate(TASK_TYPES)}

REQUIRED_COLS = ["task_id", "arrival_time", "execution_time", "deadline"]
WORKLOAD_COLS = REQUIRED_COLS + ["priority", "task_type", "input_size"]
REG_FEATURES = ["input_size", "type_code", "priority"]
CLF_FEATURES = REG_FEATURES + ["rel_deadline", "local_load"]

# (offered load, slack factor min, slack factor max)
DIFFICULTY = {
    "Light": (0.5, 2.5, 4.0),
    "Moderate": (0.85, 1.5, 3.0),
    "Overloaded": (1.25, 1.2, 2.0),
}

ML_VARIANTS = {
    "slack_risk": "Slack - risk (original ML-EDF formula)",
    "risk_deadline": "Risk-adjusted deadline (static key, EDF-like)",
    "tiebreak": "Advisory tie-break (blueprint design)",
}

# (key, label, which direction is better)
METRICS = [
    ("completed_tasks", "Completed tasks", "equal"),
    ("total_simulation_time", "Total simulation time", "lower"),
    ("deadline_misses", "Deadline misses", "lower"),
    ("deadline_miss_rate_pct", "Deadline-miss rate (%)", "lower"),
    ("avg_waiting_time", "Avg waiting time", "lower"),
    ("avg_turnaround_time", "Avg turnaround time", "lower"),
    ("avg_response_time", "Avg response time", "lower"),
    ("avg_tardiness", "Avg tardiness", "lower"),
    ("max_tardiness", "Max tardiness", "lower"),
    ("cpu_utilization_pct", "CPU utilization (%)", "context"),
    ("throughput", "Throughput (tasks / time unit)", "higher"),
    ("context_switches", "Context switches", "lower"),
    ("context_switch_time", "Context-switch time", "lower"),
    ("preemptions", "Preemptions", "context"),
    ("idle_time", "Idle time", "context"),
]
LABELS = {k: l for k, l, _ in METRICS}


# --------------------------------------------------------------------------- #
# Custom Min-Heap (used as the ready queue)
# --------------------------------------------------------------------------- #
class MinHeap:
    """Binary min-heap.

    Complexity: push O(log n), pop O(log n), peek O(1), size O(1),
    is_empty O(1), clear O(1), heapify O(n).
    Items are compared with `<`, so tuples work as (key, payload).
    """

    def __init__(self, items=None):
        self._a: list = []
        if items:
            self.heapify(items)

    def __len__(self) -> int:
        return len(self._a)

    def size(self) -> int:
        return len(self._a)

    def is_empty(self) -> bool:
        return not self._a

    def clear(self) -> None:
        self._a = []

    def peek(self):
        if not self._a:
            raise IndexError("peek from an empty heap")
        return self._a[0]

    def push(self, item) -> None:
        a = self._a
        a.append(item)
        i = len(a) - 1
        while i > 0:
            p = (i - 1) // 2
            if a[i] < a[p]:
                a[i], a[p] = a[p], a[i]
                i = p
            else:
                break

    def pop(self):
        a = self._a
        if not a:
            raise IndexError("pop from an empty heap")
        top = a[0]
        last = a.pop()
        if a:
            a[0] = last
            self._sift_down(0)
        return top

    def heapify(self, items) -> None:
        self._a = list(items)
        for i in range(len(self._a) // 2 - 1, -1, -1):
            self._sift_down(i)

    def _sift_down(self, i: int) -> None:
        a = self._a
        n = len(a)
        while True:
            left, right, m = 2 * i + 1, 2 * i + 2, i
            if left < n and a[left] < a[m]:
                m = left
            if right < n and a[right] < a[m]:
                m = right
            if m == i:
                break
            a[i], a[m] = a[m], a[i]
            i = m


# --------------------------------------------------------------------------- #
# Workload generation, features and CSV validation
# --------------------------------------------------------------------------- #
def generate_workload(n_tasks: int, load: float, slack_min: float, slack_max: float, seed: int) -> pd.DataFrame:
    """Reproducible synthetic workload. Execution time is hidden truth that
    depends on input_size and task_type (plus noise)."""
    rng = np.random.default_rng(seed)
    input_size = rng.uniform(10, 100, n_tasks).round(1)
    task_type = rng.choice(TASK_TYPES, n_tasks)
    priority = rng.integers(1, 6, n_tasks)  # 1 = most important

    cost = np.array([TYPE_COST[t] for t in task_type])
    base = input_size * cost / 8.0
    execution = np.maximum(1, np.round(base * rng.normal(1.0, 0.15, n_tasks))).astype(int)

    gaps = rng.exponential(execution.mean() / load, n_tasks)
    arrival = np.floor(np.cumsum(gaps)).astype(int)
    arrival -= arrival[0]

    slack_factor = rng.uniform(slack_min, slack_max, n_tasks)
    deadline = arrival + np.ceil(execution * slack_factor).astype(int)

    return pd.DataFrame(
        {
            "task_id": np.arange(1, n_tasks + 1),  # starts at 1 so it differs from the row index
            "arrival_time": arrival,
            "execution_time": execution,
            "deadline": deadline,
            "priority": priority,
            "task_type": task_type,
            "input_size": input_size,
        }
    )[WORKLOAD_COLS]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["type_code"] = out["task_type"].map(TYPE_CODE)
    out["rel_deadline"] = out["deadline"] - out["arrival_time"]
    a = np.sort(out["arrival_time"].to_numpy())
    x = out["arrival_time"].to_numpy()
    # tasks that arrived in the 15 time units up to and including this arrival
    out["local_load"] = np.searchsorted(a, x, side="right") - np.searchsorted(a, x - 15, side="left")
    return out


def workload_fingerprint(df: pd.DataFrame) -> str:
    text = df[WORKLOAD_COLS].to_csv(index=False)
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def _rows(mask) -> str:
    idx = np.flatnonzero(np.asarray(mask))
    shown = ", ".join(str(i) for i in idx[:5])
    return shown + (" ..." if len(idx) > 5 else "")


def validate_workload(raw: pd.DataFrame | None):
    """Return (clean_df | None, errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    if raw is None or len(raw) == 0:
        return None, ["The file contains no rows."], []

    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return None, [f"Missing required column(s): {', '.join(missing)}. Required: {', '.join(REQUIRED_COLS)}."], []

    for c in REQUIRED_COLS:
        num = pd.to_numeric(df[c], errors="coerce")
        if num.isna().any():
            errors.append(f"Column '{c}' has empty or non-numeric values at row index {_rows(num.isna())}.")
        elif (num != np.floor(num)).any():
            errors.append(f"Column '{c}' must hold whole numbers because the simulator uses integer time units.")
        df[c] = num
    if errors:
        return None, errors, warnings

    for c in REQUIRED_COLS:
        df[c] = df[c].astype(int)

    if df["task_id"].duplicated().any():
        errors.append(f"task_id values must be unique; duplicates at row index {_rows(df['task_id'].duplicated())}.")
    if (df["arrival_time"] < 0).any():
        errors.append(f"arrival_time must be >= 0; invalid at row index {_rows(df['arrival_time'] < 0)}.")
    if (df["execution_time"] <= 0).any():
        errors.append(f"execution_time must be > 0; invalid at row index {_rows(df['execution_time'] <= 0)}.")
    if (df["deadline"] <= df["arrival_time"]).any():
        errors.append(f"deadline must be later than arrival_time; invalid at row index {_rows(df['deadline'] <= df['arrival_time'])}.")

    if "priority" in df.columns:
        pr = pd.to_numeric(df["priority"], errors="coerce")
        if pr.isna().any() or (pr != np.floor(pr.fillna(0))).any():
            errors.append("priority must be a whole number (lower value = higher priority).")
        else:
            df["priority"] = pr.astype(int)
    else:
        df["priority"] = 3
        warnings.append("No 'priority' column: using 3 for every task.")

    if "task_type" in df.columns:
        df["task_type"] = df["task_type"].astype(str).str.strip().str.upper()
        bad = ~df["task_type"].isin(TASK_TYPES)
        if bad.any():
            errors.append(f"task_type must be one of {', '.join(TASK_TYPES)}; invalid at row index {_rows(bad)}.")
    else:
        df["task_type"] = "CPU"
        warnings.append("No 'task_type' column: using CPU for every task.")

    if "input_size" in df.columns:
        sz = pd.to_numeric(df["input_size"], errors="coerce")
        if sz.isna().any() or (sz <= 0).any():
            errors.append("input_size must be a positive number.")
        else:
            df["input_size"] = sz.astype(float)
    else:
        df["input_size"] = 55.0
        warnings.append("No 'input_size' column: using 55 for every task, so ML predictions will carry little information.")

    infeasible = df["deadline"] < df["arrival_time"] + df["execution_time"]
    if infeasible.any():
        warnings.append(f"{int(infeasible.sum())} task(s) cannot meet their deadline even on an idle CPU. This is allowed.")

    if errors:
        return None, errors, warnings
    return df[WORKLOAD_COLS].reset_index(drop=True), [], warnings


# --------------------------------------------------------------------------- #
# Simulation engine
# --------------------------------------------------------------------------- #
class SimResult:
    def __init__(self, tasks: pd.DataFrame, trace: pd.DataFrame, summary: dict, fingerprint: str):
        self.tasks = tasks
        self.trace = trace
        self.summary = summary
        self.fingerprint = fingerprint


TRACE_COLS = ["start_time", "end_time", "task_id", "event_type"]


def simulate(
    df: pd.DataFrame,
    policy: str,
    preemptive: bool = True,
    cs_cost: int = 0,
    risk_weight: float = 2.0,
    ml_variant: str = "slack_risk",
    time_slice: int = 1,
) -> SimResult:
    """Simulate one policy on a single CPU with a virtual clock (1 time unit per step).

    Conventions
    - Arrivals at time t are admitted before any scheduling decision at t.
    - The ready queue is a MinHeap. The running task is held outside the heap.
      In preemptive mode it is compared with heap.peek() every tick and is
      displaced only by a STRICTLY smaller key.
    - A context switch happens when the CPU dispatches a task different from the
      last one that ran. The first dispatch and a dispatch after an idle gap are free.
      A switch costs `cs_cost` time units, is recorded as CONTEXT_SWITCH, and is atomic.
    - A preemption is a switch away from an unfinished task.
    - Actual execution_time is always used to run tasks. Predictions only affect keys.
    - A task finishing exactly at its deadline is on time.
    """
    if policy not in ALL_POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    fingerprint = workload_fingerprint(df) if len(df) else "empty"
    n = len(df)
    if n == 0:
        empty = pd.DataFrame(columns=WORKLOAD_COLS)
        return SimResult(empty, pd.DataFrame(columns=TRACE_COLS), {k: 0 for k, _, _ in METRICS}, fingerprint)

    ids = df["task_id"].to_numpy()
    arr = df["arrival_time"].to_numpy()
    ex = df["execution_time"].to_numpy()
    dl = df["deadline"].to_numpy()
    prio = df["priority"].to_numpy()
    if policy == "ML-EDF":
        if not {"pred_exec", "miss_risk"}.issubset(df.columns):
            raise ValueError("ML-EDF requires 'pred_exec' and 'miss_risk' columns.")
        pred = df["pred_exec"].to_numpy(dtype=float)
        risk = df["miss_risk"].to_numpy(dtype=float)

    remaining = ex.copy()
    start = np.full(n, -1, dtype=int)
    finish = np.full(n, -1, dtype=int)

    def key(i: int):
        if policy == "FIFO":
            return (arr[i], ids[i])
        if policy == "EDF":
            return (dl[i], prio[i], arr[i], ids[i])
        if policy == "RTOS-FP":
            # fixed priority; equal priorities rotate by least-recently-run (round robin)
            return (prio[i], lastrun[i], ids[i])
        # ML-EDF. The current time t is the same for every waiting task, so it
        # cancels out of comparisons and is omitted from the stored key.
        if ml_variant == "tiebreak":  # blueprint design: risk only breaks equal deadlines
            return (dl[i], -risk[i], prio[i], arr[i], ids[i])
        rem_pred = max(0.5, pred[i] - (ex[i] - remaining[i]))
        if ml_variant == "slack_risk":
            score = dl[i] - rem_pred - risk_weight * risk[i]  # (D - t - C_hat) - w*P, minus t
        else:
            score = dl[i] - risk_weight * risk[i] * pred[i]  # static key: does not change while the task runs
        return (score, dl[i], prio[i], arr[i], ids[i])

    order = np.lexsort((ids, arr))
    ptr = 0
    lastrun = arr.astype(float).copy()
    slice_used = 0
    heap = CircularQueue() if policy == "FIFO" else MinHeap()
    t = t0 = int(arr.min())
    events: list[list] = []
    busy = ctx = preempt = done = 0
    cur = None
    last = None

    def add_event(s, e, tid, typ):
        if typ == "RUN" and events and events[-1][3] == "RUN" and events[-1][2] == tid and events[-1][1] == s:
            events[-1][1] = e
        else:
            events.append([s, e, tid, typ])

    def admit(now):
        nonlocal ptr
        while ptr < n and arr[order[ptr]] <= now:
            i = int(order[ptr])
            heap.push((key(i), i))
            ptr += 1

    while done < n:
        admit(t)

        if cur is None and heap.is_empty():  # idle: jump to next arrival
            nxt = int(arr[order[ptr]])
            add_event(t, nxt, -1, "IDLE")
            t = nxt
            last = None
            continue

        if policy == "RTOS-FP" and cur is not None and slice_used >= time_slice:
            lastrun[cur] = t      # time slice over: go to the back of its priority level
            slice_used = 0
        if cur is None:
            cur = heap.pop()[1]
        elif preemptive and not heap.is_empty() and heap.peek()[0] < key(cur):
            nxt_item = heap.pop()
            if policy == "RTOS-FP":
                lastrun[cur] = t
            heap.push((key(cur), cur))
            cur = nxt_item[1]

        if cur != last:
            if last is not None:
                ctx += 1
                if remaining[last] > 0:
                    preempt += 1
                if cs_cost > 0:
                    add_event(t, t + cs_cost, int(ids[cur]), "CONTEXT_SWITCH")
                    t += cs_cost
                    admit(t)

        if cur != last:
            slice_used = 0
        if start[cur] < 0:
            start[cur] = t
        remaining[cur] -= 1
        busy += 1
        slice_used += 1
        add_event(t, t + 1, int(ids[cur]), "RUN")
        t += 1
        last = cur

        if remaining[cur] == 0:
            finish[cur] = t
            done += 1
            cur = None

    res = df[WORKLOAD_COLS + [c for c in ("pred_exec", "miss_risk") if c in df.columns]].copy().reset_index(drop=True)
    res["start_time"] = start
    res["completion_time"] = finish
    res["remaining_time"] = remaining
    res["turnaround_time"] = finish - arr
    res["waiting_time"] = res["turnaround_time"] - ex
    res["response_time"] = start - arr
    res["tardiness"] = np.maximum(0, finish - dl)
    res["deadline_missed"] = finish > dl

    trace = pd.DataFrame(events, columns=TRACE_COLS)
    dur = trace["end_time"] - trace["start_time"]
    t_end = int(t)
    span = max(1, t_end - t0)
    summary = {
        "completed_tasks": n,
        "total_simulation_time": t_end,
        "deadline_misses": int(res["deadline_missed"].sum()),
        "deadline_miss_rate_pct": round(100 * float(res["deadline_missed"].mean()), 2),
        "avg_waiting_time": round(float(res["waiting_time"].mean()), 3),
        "avg_turnaround_time": round(float(res["turnaround_time"].mean()), 3),
        "avg_response_time": round(float(res["response_time"].mean()), 3),
        "avg_tardiness": round(float(res["tardiness"].mean()), 3),
        "max_tardiness": int(res["tardiness"].max()),
        "cpu_utilization_pct": round(100 * busy / span, 2),
        "throughput": round(n / span, 4),
        "context_switches": int(ctx),
        "context_switch_time": int(dur[trace["event_type"] == "CONTEXT_SWITCH"].sum()),
        "preemptions": int(preempt),
        "idle_time": int(dur[trace["event_type"] == "IDLE"].sum()),
    }
    return SimResult(res, trace, summary, fingerprint)


def validate_run(workload: pd.DataFrame, res: SimResult, cs_cost: int) -> list[dict]:
    """Independent invariant checks on a simulation result."""
    checks: list[dict] = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    tr, tk = res.trace, res.tasks
    if len(workload) == 0:
        add("Empty workload produces an empty trace", len(tr) == 0)
        return checks

    w = workload.set_index("task_id")
    t = tk.set_index("task_id")
    add("Every task appears exactly once in the results",
        tk["task_id"].is_unique and set(tk["task_id"]) == set(w.index))
    t = t.loc[w.index]
    same = all((t[c].to_numpy() == w[c].to_numpy()).all() for c in ["arrival_time", "execution_time", "deadline"])
    add("Results use the same arrival, execution and deadline values as the workload table", same)
    add("Workload was not modified by the simulation", res.fingerprint == workload_fingerprint(workload))

    s = tr["start_time"].to_numpy()
    e = tr["end_time"].to_numpy()
    add("Every trace event has end_time > start_time", (e > s).all())
    add("Trace is chronological with no overlapping CPU intervals", (s[1:] >= e[:-1]).all())
    add("Trace has no unexplained gaps (idle time is recorded explicitly)", (s[1:] == e[:-1]).all())
    first_arrival = int(w["arrival_time"].min())
    add("Trace starts at the earliest arrival", s[0] == first_arrival)

    run = tr[tr["event_type"] == "RUN"]
    run_dur = (run["end_time"] - run["start_time"]).groupby(run["task_id"]).sum().reindex(w.index).fillna(0)
    add("Sum of RUN durations equals the actual execution time of every task",
        (run_dur.to_numpy() == w["execution_time"].to_numpy()).all())
    add("No task runs before its arrival",
        (run["start_time"].to_numpy() >= run["task_id"].map(w["arrival_time"]).to_numpy()).all())

    first_run = run.groupby("task_id")["start_time"].min().reindex(w.index).to_numpy()
    last_run = run.groupby("task_id")["end_time"].max().reindex(w.index).to_numpy()
    add("start_time and completion_time match the first and last RUN events",
        (first_run == t["start_time"].to_numpy()).all() and (last_run == t["completion_time"].to_numpy()).all())
    add("completion_time >= start_time + execution_time",
        (t["completion_time"].to_numpy() >= t["start_time"].to_numpy() + t["execution_time"].to_numpy()).all())
    add("start_time >= arrival_time", (t["start_time"].to_numpy() >= t["arrival_time"].to_numpy()).all())
    add("deadline_missed equals (completion_time > deadline)",
        (t["deadline_missed"].to_numpy() == (t["completion_time"].to_numpy() > t["deadline"].to_numpy())).all())

    d = tr["end_time"] - tr["start_time"]
    run_total = int(d[tr["event_type"] == "RUN"].sum())
    idle_total = int(d[tr["event_type"] == "IDLE"].sum())
    cs_events = d[tr["event_type"] == "CONTEXT_SWITCH"]
    makespan = int(e[-1])
    add("Total RUN time equals the sum of all actual execution times", run_total == int(w["execution_time"].sum()))
    add("Total simulation time = first arrival + RUN + IDLE + context-switch time",
        makespan == first_arrival + run_total + idle_total + int(cs_events.sum()),
        f"{makespan} vs {first_arrival} + {run_total} + {idle_total} + {int(cs_events.sum())}")
    add("Every context-switch event lasts exactly the configured cost", (cs_events == cs_cost).all())
    add("Number of context-switch events matches the reported count (when cost > 0)",
        cs_cost == 0 or len(cs_events) == res.summary["context_switches"])
    add("Reported total simulation time matches the trace", res.summary["total_simulation_time"] == makespan)
    util = 100 * run_total / max(1, makespan - first_arrival)
    add("CPU utilization recomputed from the trace matches the reported value",
        abs(util - res.summary["cpu_utilization_pct"]) < 0.01)
    return checks


def run_schedulers(work, active, preemptive, cs_cost, risk_weight, variant, time_slice=1) -> dict[str, SimResult]:
    return {s: simulate(work, s, preemptive, cs_cost, risk_weight, variant, time_slice) for s in active}


def summary_table(results: dict[str, SimResult]) -> pd.DataFrame:
    table = pd.DataFrame({s: r.summary for s, r in results.items()}).T
    table.index.name = "scheduler"
    return table


# --------------------------------------------------------------------------- #
# Machine learning
# --------------------------------------------------------------------------- #
def check_features(X: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in X.columns]
    if missing:
        raise ValueError(f"Missing model input column(s): {', '.join(missing)}")
    vals = X[cols].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Model inputs contain NaN or infinite values (check task_type and numeric columns).")


def sanitize_predictions(pred, risk, fallback_exec: float):
    """Replace non-finite values and clip to valid ranges. Returns (pred, risk, n_repaired)."""
    pred = np.asarray(pred, dtype=float).copy()
    risk = np.asarray(risk, dtype=float).copy()
    bad_p = ~np.isfinite(pred) | (pred <= 0)
    bad_r = ~np.isfinite(risk) | (risk < 0) | (risk > 1)
    pred[bad_p] = max(1.0, float(fallback_exec))
    risk[~np.isfinite(risk)] = 0.0
    risk = np.clip(risk, 0.0, 1.0)
    return pred, risk, int(bad_p.sum() + bad_r.sum())


@st.cache_resource(show_spinner="Training ML models...")
def train_models(n_workloads: int, tasks_per_workload: int, n_estimators: int, seed: int,
                 preemptive: bool, cs_cost: int) -> dict:
    """Train both models on synthetic workloads that are separate from the workload being scheduled.

    Miss labels come from simulating EDF (same preemption / context-switch settings)
    on each training workload. The train/test split is by workload so tasks that
    share a congested queue never straddle the split.
    """
    frames = []
    for k in range(n_workloads):
        s = seed + 1000 + k
        prng = np.random.default_rng(s + 7)
        w = generate_workload(tasks_per_workload, prng.uniform(0.6, 1.3), 1.2, prng.uniform(2.0, 4.0), s)
        sim = simulate(w, "EDF", preemptive, cs_cost)
        w = add_features(w)
        w["missed"] = sim.tasks["deadline_missed"].astype(int).to_numpy()
        w["workload"] = k
        frames.append(w)
    data = pd.concat(frames, ignore_index=True)

    n_test = max(2, int(0.2 * n_workloads))
    train = data[data["workload"] < n_workloads - n_test]
    test = data[data["workload"] >= n_workloads - n_test]

    reg = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    reg.fit(train[REG_FEATURES], train["execution_time"])
    reg_pred = reg.predict(test[REG_FEATURES])
    reg_metrics = {
        "MAE": float(mean_absolute_error(test["execution_time"], reg_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(test["execution_time"], reg_pred))),
        "R2": float(r2_score(test["execution_time"], reg_pred)),
    }

    clf, clf_metrics, cm, clf_imp = None, {}, None, None
    if train["missed"].nunique() == 2:
        clf = RandomForestClassifier(
            n_estimators=n_estimators, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1,
        )
        clf.fit(train[CLF_FEATURES], train["missed"])
        proba = clf.predict_proba(test[CLF_FEATURES])[:, list(clf.classes_).index(1)]
        label = (proba >= 0.5).astype(int)
        y = test["missed"]
        clf_metrics = {
            "Accuracy": float(accuracy_score(y, label)),
            "Precision": float(precision_score(y, label, zero_division=0)),
            "Recall": float(recall_score(y, label, zero_division=0)),
            "F1": float(f1_score(y, label, zero_division=0)),
            "Brier score": float(brier_score_loss(y, proba)),
        }
        if y.nunique() == 2:
            clf_metrics["ROC-AUC"] = float(roc_auc_score(y, proba))
            clf_metrics["PR-AUC"] = float(average_precision_score(y, proba))
        cm = confusion_matrix(y, label, labels=[0, 1])
        clf_imp = pd.Series(clf.feature_importances_, index=CLF_FEATURES)

    return {
        "reg": reg,
        "clf": clf,
        "reg_metrics": reg_metrics,
        "clf_metrics": clf_metrics,
        "confusion": cm,
        "reg_test": pd.DataFrame({"actual": test["execution_time"].to_numpy(), "predicted": reg_pred}),
        "reg_importance": pd.Series(reg.feature_importances_, index=REG_FEATURES),
        "clf_importance": clf_imp,
        "exec_fallback": float(train["execution_time"].mean()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_miss_rate": float(train["missed"].mean()),
        "test_miss_rate": float(test["missed"].mean()),
        "config": {"n_workloads": n_workloads, "tasks_per_workload": tasks_per_workload,
                   "n_estimators": n_estimators, "seed": seed, "preemptive": preemptive, "cs_cost": cs_cost},
    }


def add_predictions(df: pd.DataFrame, models: dict):
    """Attach pred_exec and miss_risk. Returns (dataframe, number_of_repaired_values)."""
    out = add_features(df)
    check_features(out, CLF_FEATURES)
    pred = models["reg"].predict(out[REG_FEATURES])
    if models["clf"] is not None:
        risk = models["clf"].predict_proba(out[CLF_FEATURES])[:, list(models["clf"].classes_).index(1)]
    else:
        risk = np.zeros(len(out))
    pred, risk, repaired = sanitize_predictions(pred, risk, models["exec_fallback"])
    out["pred_exec"] = pred
    out["miss_risk"] = risk
    return out, repaired


def prediction_analysis(work, results, risk_weight, variant) -> pd.DataFrame:
    a = work[["task_id", "arrival_time", "execution_time", "deadline", "pred_exec", "miss_risk"]].copy()
    a["prediction_error"] = a["pred_exec"] - a["execution_time"]
    a["abs_error"] = a["prediction_error"].abs()
    a["slack_at_arrival"] = a["deadline"] - a["arrival_time"] - a["pred_exec"]
    if variant == "slack_risk":
        a["ml_edf_score"] = a["slack_at_arrival"] - risk_weight * a["miss_risk"]
    else:
        a["ml_edf_score"] = a["deadline"] - risk_weight * a["miss_risk"] * a["pred_exec"]
    if "EDF" in results:
        a["missed_under_EDF"] = results["EDF"].tasks["deadline_missed"].to_numpy()
    return a


# --------------------------------------------------------------------------- #
# Plots and result helpers
# --------------------------------------------------------------------------- #
def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    fig.update_layout(
        font=dict(family="Manrope, system-ui, sans-serif", color=INK, size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=-0.18, font=dict(size=12)),
        title=dict(font=dict(size=15, color=INK)),
    )
    fig.update_xaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    if height:
        fig.update_layout(height=height)
    return fig


def gantt_figure(res: SimResult, title: str, t_lo: int, t_hi: int, color: str = INK, label_map: dict | None = None) -> go.Figure:
    tr = res.trace
    tr = tr[(tr["end_time"] > t_lo) & (tr["start_time"] < t_hi)]
    tk = res.tasks.set_index("task_id")
    run = tr[tr["event_type"] == "RUN"]
    idle = tr[tr["event_type"] == "IDLE"]
    csw = tr[tr["event_type"] == "CONTEXT_SWITCH"]
    def _lab(series):
        return series.map(label_map) if label_map else "Task " + series.astype(str)

    run_labels = _lab(run["task_id"])
    missed = run["task_id"].map(tk["deadline_missed"]).astype(bool)

    fig = go.Figure()

    def bars(part, labels, name, col):
        if len(part) == 0:
            return
        fig.add_trace(go.Bar(
            x=part["end_time"] - part["start_time"], base=part["start_time"], y=labels,
            orientation="h", name=name, marker_color=col, marker_line_width=0,
            customdata=np.c_[part["start_time"], part["end_time"]],
            hovertemplate="%{y}<br>time %{customdata[0]} to %{customdata[1]}<extra></extra>",
        ))

    bars(run[~missed], run_labels[~missed], "Running, will finish on time", GOOD)
    bars(run[missed], run_labels[missed], "Running, will finish late", BAD)
    bars(idle, pd.Series("IDLE", index=idle.index), "Processor idle", IDLE_C)
    bars(csw, pd.Series("SWITCHING", index=csw.index), "Switching tasks", SWITCH_C)

    rows = (["IDLE"] if len(idle) else []) + (["SWITCHING"] if len(csw) else []) + list(dict.fromkeys(run_labels))
    ids = run["task_id"].drop_duplicates()
    dls = ids.map(tk["deadline"])
    keep = (dls >= t_lo) & (dls <= t_hi)
    if keep.any():
        fig.add_trace(go.Scatter(
            x=dls[keep], y=_lab(ids[keep]), mode="markers", name="Deadline",
            marker=dict(symbol="diamond", size=9, color=INK, line=dict(color="white", width=1)),
            hovertemplate="%{y}<br>deadline %{x}<extra></extra>",
        ))
    style_fig(fig)
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=color)), barmode="overlay",
        xaxis=dict(range=[t_lo, t_hi], title="Time", gridcolor=LINE),
        yaxis=dict(type="category", categoryorder="array", categoryarray=rows, autorange="reversed", title=None),
        height=int(min(900, max(300, 20 * len(rows) + 150))), bargap=0.25,
    )
    return fig


def best_by_metric(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, label, direction in METRICS:
        if direction not in ("lower", "higher") or k not in table.columns:
            continue
        col = table[k].astype(float)
        best = col.min() if direction == "lower" else col.max()
        winners = [s for s in table.index if np.isclose(col[s], best)]
        rows.append({"metric": label, "better when": direction,
                     "best": ", ".join(winners) if len(winners) < len(table) else "all tied", "value": best})
    return pd.DataFrame(rows)


def run_experiment(sizes, levels, n_seeds, base_seed, models, preemptive, cs_cost, risk_weight, variant, progress=None, extra=()):
    rows = []
    active = (SCHEDULERS if models else ["FIFO", "EDF"]) + list(extra)
    total = len(sizes) * len(levels) * n_seeds
    done = 0
    for size in sizes:
        for level in levels:
            load, smin, smax = DIFFICULTY[level]
            for i in range(n_seeds):
                seed = base_seed + 5000 + i
                w = generate_workload(size, load, smin, smax, seed)
                work = add_predictions(w, models)[0] if models else w
                res = run_schedulers(work, active, preemptive, cs_cost, risk_weight, variant)
                for name, r in res.items():
                    ok = all(c["passed"] for c in validate_run(w, r, cs_cost))
                    rows.append({"tasks": size, "difficulty": level, "seed": seed, "scheduler": name,
                                 "integrity_ok": ok, **r.summary})
                done += 1
                if progress:
                    progress.progress(done / total)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Built-in self-tests (hand-computed expectations, independent of the simulator code)
# --------------------------------------------------------------------------- #
def _wl(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["task_id", "arrival_time", "execution_time", "deadline", "priority"])
    df["task_type"] = "CPU"
    df["input_size"] = 50.0
    df["pred_exec"] = df["execution_time"].astype(float)
    df["miss_risk"] = 0.0
    return df


def _fin(res: SimResult) -> dict:
    return dict(zip(res.tasks["task_id"], res.tasks["completion_time"]))


def run_self_tests() -> pd.DataFrame:
    out = []

    def case(name, fn):
        try:
            ok, detail = fn()
        except Exception as exc:  # report, never crash the app
            ok, detail = False, f"exception: {exc!r}"
        out.append({"test": name, "passed": bool(ok), "detail": detail})

    def t_heap():
        rng = np.random.default_rng(1)
        vals = list(rng.integers(0, 20, 200))  # duplicates included
        h = MinHeap()
        for v in vals:
            h.push(v)
        popped = [h.pop() for _ in range(len(vals))]
        h2 = MinHeap(vals)
        ok = popped == sorted(vals) and [h2.pop() for _ in range(len(vals))] == sorted(vals)
        h3 = MinHeap()
        try:
            h3.pop()
            raised = False
        except IndexError:
            raised = True
        h3.push(5)
        ok = ok and raised and h3.peek() == 5 and h3.size() == 1
        h3.clear()
        return ok and h3.is_empty(), "sorted pops, duplicates, heapify, empty/single/clear"

    def t_fifo():
        r = simulate(_wl([(1, 0, 3, 10, 3), (2, 1, 2, 4, 3)]), "FIFO")
        return _fin(r) == {1: 3, 2: 5} and r.summary["deadline_misses"] == 1, f"finish={_fin(r)}"

    def t_edf_pre():
        r = simulate(_wl([(1, 0, 3, 10, 3), (2, 1, 2, 4, 3)]), "EDF", True)
        s = r.summary
        return (_fin(r) == {1: 5, 2: 3} and s["preemptions"] == 1 and s["context_switches"] == 2
                and s["deadline_misses"] == 0), f"finish={_fin(r)}, preemptions={s['preemptions']}, switches={s['context_switches']}"

    def t_edf_nonpre():
        r = simulate(_wl([(1, 0, 3, 10, 3), (2, 1, 2, 4, 3)]), "EDF", False)
        return _fin(r) == {1: 3, 2: 5} and r.summary["preemptions"] == 0, f"finish={_fin(r)}"

    def t_idle():
        r = simulate(_wl([(1, 0, 1, 5, 3), (2, 4, 1, 9, 3)]), "FIFO")
        idle = r.trace[r.trace["event_type"] == "IDLE"]
        ok = len(idle) == 1 and idle.iloc[0]["start_time"] == 1 and idle.iloc[0]["end_time"] == 4
        return ok and _fin(r) == {1: 1, 2: 5}, f"idle={idle[['start_time','end_time']].values.tolist()}"

    def t_late_start():
        r = simulate(_wl([(7, 5, 2, 20, 3)]), "EDF")
        t = r.tasks.iloc[0]
        return (t["start_time"] == 5 and t["completion_time"] == 7
                and r.trace.iloc[0]["start_time"] == 5), "first arrival at 5 -> no leading idle, runs 5-7"

    def t_cs():
        r = simulate(_wl([(1, 0, 2, 20, 3), (2, 0, 2, 20, 3)]), "FIFO", True, cs_cost=1)
        s = r.summary
        return (_fin(r) == {1: 2, 2: 5} and s["context_switches"] == 1 and s["context_switch_time"] == 1
                and s["total_simulation_time"] == 5), f"finish={_fin(r)}, initial dispatch free"

    def t_tie():
        r = simulate(_wl([(1, 0, 2, 10, 3), (2, 0, 2, 10, 1), (3, 0, 2, 10, 1)]), "EDF", False)
        return _fin(r) == {2: 2, 3: 4, 1: 6}, f"finish={_fin(r)} (priority, then arrival, then id)"

    def t_no_needless_preempt():
        r = simulate(_wl([(1, 0, 4, 10, 3), (2, 1, 2, 10, 3)]), "EDF", True)
        return r.summary["preemptions"] == 0 and _fin(r) == {1: 4, 2: 6}, f"finish={_fin(r)}"

    def t_mled_equals_edf():
        ok = True
        for seed in range(5):
            w = generate_workload(40, 1.0, 1.2, 2.5, seed)
            rng = np.random.default_rng(seed)
            w["pred_exec"] = w["execution_time"] * rng.uniform(0.6, 1.4, len(w))
            w["miss_risk"] = rng.uniform(0, 1, len(w))
            a = simulate(w, "EDF", True, 1)
            b = simulate(w, "ML-EDF", True, 1, risk_weight=0.0, ml_variant="risk_deadline")
            ok &= (a.tasks["completion_time"].to_numpy() == b.tasks["completion_time"].to_numpy()).all()
        return ok, "risk-adjusted-deadline ML-EDF with weight 0 reproduces EDF"

    def t_independence():
        w = generate_workload(40, 1.0, 1.2, 2.5, 3)
        w["pred_exec"], w["miss_risk"] = w["execution_time"] * 1.0, 0.0
        w2 = w.copy()
        w2["pred_exec"], w2["miss_risk"] = 99.0, 1.0
        same = all((simulate(w, p).tasks["completion_time"].to_numpy()
                    == simulate(w2, p).tasks["completion_time"].to_numpy()).all() for p in ("FIFO", "EDF"))
        return same, "changing predictions never changes FIFO or EDF"

    def t_determinism():
        w = generate_workload(60, 1.1, 1.2, 2.5, 9)
        rng = np.random.default_rng(0)
        w["pred_exec"], w["miss_risk"] = w["execution_time"] * rng.uniform(0.7, 1.3, len(w)), rng.uniform(0, 1, len(w))
        a, b = simulate(w, "ML-EDF", True, 1, 2.0), simulate(w, "ML-EDF", True, 1, 2.0)
        return a.trace.equals(b.trace), "same inputs -> identical trace"

    def t_invariants():
        failures = []
        for seed in range(4):
            w = generate_workload(40, [0.5, 1.0, 1.3, 0.8][seed], 1.2, 2.5, seed)
            rng = np.random.default_rng(seed)
            w["pred_exec"] = np.maximum(1, w["execution_time"] * rng.uniform(0.7, 1.3, len(w)))
            w["miss_risk"] = rng.uniform(0, 1, len(w))
            for p in SCHEDULERS:
                for pre in (True, False):
                    for cs in (0, 2):
                        for variant in ML_VARIANTS:
                            r = simulate(w, p, pre, cs, 2.0, variant)
                            bad = [c["check"] for c in validate_run(w, r, cs) if not c["passed"]]
                            if bad:
                                failures.append((seed, p, pre, cs, bad[0]))
        return not failures, "48+ runs across schedulers, modes, cs costs" if not failures else str(failures[:2])

    def t_catches_corruption():
        w = _wl([(1, 0, 3, 10, 3), (2, 1, 2, 4, 3)])
        r = simulate(w, "FIFO")
        r.trace.loc[1, "start_time"] = 1  # overlap the second event
        bad = [c for c in validate_run(w, r, 0) if not c["passed"]]
        return len(bad) > 0, f"{len(bad)} check(s) flagged a corrupted trace"

    def t_reproducible():
        a, b = generate_workload(30, 1.0, 1.5, 3.0, 5), generate_workload(30, 1.0, 1.5, 3.0, 5)
        c = generate_workload(30, 1.0, 1.5, 3.0, 6)
        return a.equals(b) and not a.equals(c), "same seed -> same workload"

    def t_csv():
        good = pd.DataFrame({"task_id": [5, 9], "arrival_time": [1, 2], "execution_time": [3, 2], "deadline": [10, 3]})
        ok_df, errs, warns = validate_workload(good)
        checks = [ok_df is not None and not errs and len(warns) >= 1]
        bad_cases = [
            good.assign(task_id=[5, 5]),
            good.assign(arrival_time=[-1, 2]),
            good.assign(execution_time=[0, 2]),
            good.assign(deadline=[1, 3]),
            good.assign(execution_time=[1.5, 2]),
            good.drop(columns=["deadline"]),
            good.assign(task_type=["CPU", "GPU"]),
        ]
        for b in bad_cases:
            _, e, _ = validate_workload(b)
            checks.append(len(e) > 0)
        _, e, w = validate_workload(good.assign(deadline=[3, 3]))  # infeasible but allowed
        checks.append(not e and any("cannot meet" in x for x in w))
        return all(checks), f"{sum(checks)}/{len(checks)} validation cases behaved correctly"

    def t_empty():
        r = simulate(_wl([(1, 0, 1, 5, 3)]).iloc[0:0], "EDF")
        return len(r.trace) == 0 and len(r.tasks) == 0, "empty workload does not crash"

    def t_sanitize():
        p, r, n = sanitize_predictions([np.nan, -2.0, 5.0], [0.5, 1.7, np.nan], 4.0)
        return (list(p) == [4.0, 4.0, 5.0] and list(r) == [0.5, 1.0, 0.0] and n >= 3), f"repaired={n}"

    for name, fn in [
        ("Min-Heap: ordering, duplicates, empty, single, heapify, clear", t_heap),
        ("FIFO order (hand-computed)", t_fifo),
        ("EDF preemptive (hand-computed, preemptions=1, switches=2)", t_edf_pre),
        ("EDF non-preemptive (hand-computed)", t_edf_nonpre),
        ("Idle interval recorded", t_idle),
        ("Late first arrival: no leading idle, no early execution", t_late_start),
        ("Context-switch cost, initial dispatch free", t_cs),
        ("Equal-deadline tie-breaking", t_tie),
        ("No needless preemption on equal keys", t_no_needless_preempt),
        ("ML-EDF (risk-deadline, weight 0) equals EDF", t_mled_equals_edf),
        ("FIFO and EDF independent of ML predictions", t_independence),
        ("Deterministic output", t_determinism),
        ("Invariants hold on random workloads (all modes)", t_invariants),
        ("Validator detects a corrupted trace", t_catches_corruption),
        ("Workload generator reproducible", t_reproducible),
        ("CSV validation rules", t_csv),
        ("Empty workload", t_empty),
        ("Invalid ML predictions are repaired", t_sanitize),
    ]:
        case(name, fn)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# EXTENSIONS (added in app_plus.py): blueprint gaps and RTOS content
# --------------------------------------------------------------------------- #
class CircularQueue:
    """Growable circular FIFO queue (head/tail wrap-around).

    enqueue/dequeue/peek are O(1) amortised. Same push/pop/peek/is_empty
    interface as MinHeap, so the simulator can use either as its ready queue.
    """

    def __init__(self, capacity: int = 8):
        self._buf: list = [None] * max(2, capacity)
        self._head = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def size(self) -> int:
        return self._size

    def capacity(self) -> int:
        return len(self._buf)

    def is_empty(self) -> bool:
        return self._size == 0

    def is_full(self) -> bool:
        return self._size == len(self._buf)

    def clear(self) -> None:
        self._buf = [None] * len(self._buf)
        self._head = 0
        self._size = 0

    def peek(self):
        if self._size == 0:
            raise IndexError("peek from an empty queue")
        return self._buf[self._head]

    def push(self, item) -> None:
        if self.is_full():
            self._grow()
        self._buf[(self._head + self._size) % len(self._buf)] = item
        self._size += 1

    def pop(self):
        if self._size == 0:
            raise IndexError("pop from an empty queue")
        item = self._buf[self._head]
        self._buf[self._head] = None
        self._head = (self._head + 1) % len(self._buf)
        self._size -= 1
        return item

    enqueue = push
    dequeue = pop

    def _grow(self) -> None:
        old, n = self._buf, len(self._buf)
        self._buf = [old[(self._head + k) % n] for k in range(self._size)] + [None] * n
        self._head = 0


def blueprint_demo_workload() -> pd.DataFrame:
    """The deterministic T1 to T3 case from the project blueprint (section 14)."""
    return pd.DataFrame({
        "task_id": [1, 2, 3], "arrival_time": [0, 0, 2], "execution_time": [5, 3, 2],
        "deadline": [20, 10, 15], "priority": [2, 1, 3],
        "task_type": ["CPU", "CPU", "CPU"], "input_size": [50.0, 30.0, 20.0],
    })[WORKLOAD_COLS]


# ---- Periodic task sets (the standard RTOS workload model) ------------------ #
def validate_periodic(df: pd.DataFrame):
    """Return (clean_df | None, errors). Columns: name, period, wcet."""
    errors: list[str] = []
    d = df.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    if not {"name", "period", "wcet"}.issubset(d.columns):
        return None, ["The table needs the columns name, period and wcet."]
    d = d.dropna(how="all")
    d = d[~(d["name"].isna() & d["period"].isna() & d["wcet"].isna())]
    if len(d) == 0:
        return None, ["Add at least one task."]
    if len(d) > 8:
        return None, ["Use at most 8 tasks so the timeline stays readable."]
    d["name"] = d["name"].astype(str).str.strip()
    if (d["name"] == "").any() or d["name"].str.lower().isin(["nan", "none"]).any():
        errors.append("Every task needs a name.")
    if d["name"].duplicated().any():
        errors.append("Task names must be unique.")
    for c in ("period", "wcet"):
        num = pd.to_numeric(d[c], errors="coerce")
        if num.isna().any() or (num != np.floor(num.fillna(0))).any() or (num < 1).any():
            errors.append(f"{c} must be a whole number of at least 1.")
        d[c] = num
    if errors:
        return None, errors
    d["period"], d["wcet"] = d["period"].astype(int), d["wcet"].astype(int)
    if (d["wcet"] > d["period"]).any():
        errors.append("wcet cannot be larger than the period: that task can never meet its deadline.")
    if math.lcm(*d["period"].tolist()) > 1500:
        errors.append("The hyperperiod (least common multiple of the periods) is above 1500 ticks. Use friendlier periods.")
    if errors:
        return None, errors
    return d.reset_index(drop=True), []


def periodic_analysis(tasks: pd.DataFrame) -> dict:
    """Classic uniprocessor schedulability theory for implicit-deadline periodic tasks."""
    n = len(tasks)
    util = float((tasks["wcet"] / tasks["period"]).sum())
    bound = n * (2 ** (1 / n) - 1)
    t = tasks.sort_values(["period", "name"]).reset_index(drop=True)
    rank = t["period"].rank(method="dense").astype(int)
    top = int(rank.max())
    rows = []
    for i, row in t.iterrows():
        c, per = int(row["wcet"]), int(row["period"])
        higher = [(int(r["wcet"]), int(r["period"])) for j, r in t.iterrows() if j != i and r["period"] <= per]
        r_now = c
        while True:
            r_next = c + sum(math.ceil(r_now / tj) * cj for cj, tj in higher)
            if r_next > per:
                r_now = r_next
                break
            if r_next == r_now:
                break
            r_now = r_next
        rows.append({"task": row["name"], "period": per, "wcet": c, "rm_rank": int(rank[i]),
                     "freertos_priority": top - int(rank[i]) + 1, "worst_response": int(r_now), "meets_deadline": r_now <= per})
    return {"utilization": util, "rm_bound": bound, "edf_ok": util <= 1.0 + 1e-12,
            "hyperperiod": math.lcm(*tasks["period"].tolist()), "rta": pd.DataFrame(rows),
            "rm_exact_ok": bool(all(r["meets_deadline"] for r in rows)), "rm_bound_ok": util <= bound}


def periodic_jobs(tasks: pd.DataFrame):
    """Expand a periodic task set into one-off jobs over a hyperperiod.

    Returns (workload_df, labels {job_id: 'T1#2'}, hyperperiod). Priority is the
    Rate-Monotonic rank (1 = shortest period). Deadline = next release.
    """
    h = math.lcm(*tasks["period"].tolist())
    rank = tasks["period"].rank(method="dense").astype(int)
    rows, labels, jid = [], {}, 1
    for (name, per, c), rk in zip(tasks[["name", "period", "wcet"]].itertuples(index=False), rank):
        for k in range(h // per):
            rel = k * per
            rows.append((jid, rel, int(c), rel + int(per), int(rk), "PERIODIC", float(c) * 10.0))
            labels[jid] = f"{name}#{k + 1}"
            jid += 1
    df = pd.DataFrame(rows, columns=WORKLOAD_COLS).sort_values(["arrival_time", "task_id"]).reset_index(drop=True)
    return df, labels, h


def freertos_c_template(tasks: pd.DataFrame) -> str:
    """Generate a FreeRTOS periodic-task skeleton. NOT compiled or tested by this app."""
    rank = tasks["period"].rank(method="dense").astype(int)
    top = int(rank.max())
    rows = ",\n".join(f'    {{ "{n}", {p}, {c}, {top - int(r) + 1} }}'
                      for n, p, c, r in zip(tasks["name"], tasks["period"], tasks["wcet"], rank))
    return """/* GENERATED TEMPLATE. The generator did not compile or run this code.
 *
 * 1 simulator time unit = 1 FreeRTOS tick.
 * Priorities follow Rate Monotonic order: the shortest period gets the highest
 * FreeRTOS priority number (FreeRTOS: larger number = more urgent; idle task = 0).
 *
 * Needed in FreeRTOSConfig.h:
 *   #define configUSE_PREEMPTION     1
 *   #define configUSE_TIME_SLICING   1
 *   #define configINCLUDE_vTaskDelayUntil 1   (INCLUDE_vTaskDelayUntil on older versions)
 *
 * FreeRTOS has no built-in EDF. To compare EDF on hardware you would need to
 * re-assign task priorities from deadlines at run time.
 */
#include <stdio.h>
#include "FreeRTOS.h"
#include "task.h"

typedef struct {
    const char *name;
    TickType_t  period;   /* ticks */
    TickType_t  wcet;     /* ticks of CPU time per job */
    UBaseType_t prio;
} PeriodicTask;

#define N_TASKS __N__
static const PeriodicTask TASKS[N_TASKS] = {
__ROWS__
};

/* Calibrate this once on your board: loop iterations that take about one tick. */
#define ITER_PER_TICK 100000UL

/* Burns CPU for `ticks` ticks of work. Wall-clock waiting would be wrong here,
 * because time spent preempted must not count as work done. */
static void burn(TickType_t ticks)
{
    for (volatile unsigned long i = 0; i < ticks * ITER_PER_TICK; i++) { }
}

static void periodic_task(void *arg)
{
    const PeriodicTask *t = (const PeriodicTask *)arg;
    TickType_t next = xTaskGetTickCount();            /* release of the first job */
    for (;;) {
        TickType_t release = next;
        burn(t->wcet);
        TickType_t done = xTaskGetTickCount();
        /* Same columns as the simulator's trace idea: task, release, completion, deadline */
        printf("%s,%lu,%lu,%lu,%s\\n", t->name, (unsigned long)release, (unsigned long)done,
               (unsigned long)(release + t->period), (done <= release + t->period) ? "ON_TIME" : "MISS");
        vTaskDelayUntil(&next, t->period);            /* next release */
    }
}

int main(void)
{
    for (int i = 0; i < N_TASKS; i++) {
        xTaskCreate(periodic_task, TASKS[i].name, configMINIMAL_STACK_SIZE + 256,
                    (void *)&TASKS[i], TASKS[i].prio, NULL);
    }
    vTaskStartScheduler();
    for (;;) { }
}
""".replace("__N__", str(len(tasks))).replace("__ROWS__", rows)


# ---- Data contracts (blueprint section 8) ----------------------------------- #
def apply_prediction_file(base: pd.DataFrame, preds: pd.DataFrame):
    """Override ML predictions with a user-supplied predictions.csv.

    Blueprint rules: task IDs must be stable, and missing or unusable values
    fall back safely (miss_risk 0.0, which preserves plain EDF behaviour).
    Returns (new_df, report). Raises ValueError for an unusable file.
    """
    p = preds.copy()
    p.columns = [str(c).strip().lower() for c in p.columns]
    if "task_id" not in p.columns or "miss_risk" not in p.columns:
        raise ValueError("predictions.csv needs the columns task_id and miss_risk (pred_exec is optional).")
    p["task_id"] = pd.to_numeric(p["task_id"], errors="coerce")
    bad_ids = int(p["task_id"].isna().sum())
    p = p.dropna(subset=["task_id"])
    p["task_id"] = p["task_id"].astype(int)
    dups = int(p["task_id"].duplicated().sum())
    p = p.drop_duplicates("task_id", keep="last").set_index("task_id")

    out = base.copy()
    in_file = out["task_id"].isin(p.index)
    risk = pd.to_numeric(out["task_id"].map(p["miss_risk"]), errors="coerce")
    invalid_risk = int((risk.notna() & ((risk < 0) | (risk > 1))).sum())
    risk_nan_in_file = int((in_file & risk.isna()).sum())
    out["miss_risk"] = risk.clip(0, 1).fillna(0.0)
    repaired_pred = 0
    if "pred_exec" in p.columns:
        pe = pd.to_numeric(out["task_id"].map(p["pred_exec"]), errors="coerce")
        use = pe.notna() & np.isfinite(pe) & (pe > 0)
        repaired_pred = int((in_file & ~use).sum())
        out.loc[use, "pred_exec"] = pe[use]
    report = {
        "tasks_in_workload": int(len(out)),
        "matched": int(in_file.sum()),
        "missing_defaulted_to_zero_risk": int((~in_file).sum()),
        "ids_in_file_not_in_workload": int((~p.index.isin(out["task_id"])).sum()),
        "duplicate_ids_in_file": dups,
        "unreadable_ids": bad_ids,
        "risk_values_clipped": invalid_risk,
        "empty_risk_values": risk_nan_in_file,
        "pred_exec_values_ignored": repaired_pred,
    }
    return out, report


def trace_csv(results: dict) -> str:
    frames = [r.trace.assign(scheduler=s) for s, r in results.items()]
    t = pd.concat(frames, ignore_index=True)[["scheduler"] + TRACE_COLS]
    return t.to_csv(index=False)


def predictions_csv(work: pd.DataFrame) -> str:
    cols = [c for c in ("task_id", "pred_exec", "miss_risk") if c in work.columns]
    return work[cols].round(6).to_csv(index=False)


def experiment_json(workload, results, config: dict) -> str:
    return json.dumps({
        "format": "scheduler-lab experiment v1",
        "workload_id": workload_fingerprint(workload),
        "n_tasks": int(len(workload)),
        "time_unit": "simulator tick",
        "config": config,
        "summary": {s: r.summary for s, r in results.items()},
    }, indent=2, default=float)


def models_artifact(models: dict):
    """Return (joblib bytes, metadata json). Export only: unpickling untrusted files is unsafe."""
    import joblib
    buf = BytesIO()
    joblib.dump({"regressor": models["reg"], "classifier": models["clf"],
                 "reg_features": REG_FEATURES, "clf_features": CLF_FEATURES}, buf)
    meta = {"reg_features": REG_FEATURES, "clf_features": CLF_FEATURES, "config": models["config"],
            "regression_metrics": models["reg_metrics"], "classifier_metrics": models["clf_metrics"],
            "note": "Trained on synthetic simulator data. Load only files you created yourself."}
    return buf.getvalue(), json.dumps(meta, indent=2, default=float)


def contract_checks(workload, work, results, active) -> pd.DataFrame:
    rows = []

    def add(name, ok, detail=""):
        rows.append({"check": name, "passed": "pass" if ok else "FAIL", "detail": detail})

    ids = set(workload["task_id"])
    add("Task IDs are unique in the workload", workload["task_id"].is_unique)
    add("Every trace and result uses only workload task IDs",
        all(set(results[s].tasks["task_id"]) == ids and set(results[s].trace.loc[results[s].trace["task_id"] >= 0, "task_id"]) <= ids
            for s in active))
    if "miss_risk" in work.columns:
        mr = work["miss_risk"]
        add("miss_risk values are finite and inside 0 to 1", bool(np.isfinite(mr).all() and mr.between(0, 1).all()))
        add("pred_exec values are finite and positive", bool(np.isfinite(work["pred_exec"]).all() and (work["pred_exec"] > 0).all()))
    add("All schedulers received the same workload", len({results[s].fingerprint for s in active}) == 1)
    add("Time unit is consistent (whole simulator ticks)",
        bool((workload[["arrival_time", "execution_time", "deadline"]] % 1 == 0).all().all()))
    return pd.DataFrame(rows)


# ---- Extra self-tests (blueprint and RTOS features) -------------------------- #
def run_extension_tests() -> pd.DataFrame:
    out = []

    def case(name, fn):
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"exception: {exc!r}"
        out.append({"test": name, "passed": bool(ok), "detail": detail})

    def order_of(res):
        run = res.trace[res.trace["event_type"] == "RUN"].drop_duplicates("task_id")
        return [int(x) for x in run["task_id"]]

    def fin(res):
        return dict(zip(res.tasks["task_id"], res.tasks["completion_time"]))

    def with_pred(w, risk=0.0):
        w = w.copy()
        w["pred_exec"] = w["execution_time"].astype(float)
        w["miss_risk"] = risk
        return w

    def t_cq():
        q = CircularQueue(2)
        ok = True
        try:
            q.pop()
            ok = False
        except IndexError:
            pass
        for i in range(6):          # forces growth
            q.push(i)
        got = [q.pop(), q.pop()]
        for i in range(6, 10):      # wrap-around after pops
            q.push(i)
        got += [q.pop() for _ in range(len(q))]
        return ok and got == list(range(10)) and q.is_empty(), "order kept through growth and wrap-around"

    def t_fifo_queue():
        for seed in range(5):
            w = generate_workload(50, 1.0, 1.2, 2.5, seed)
            r = simulate(w, "FIFO", True)
            expected = [int(x) for x in w.sort_values(["arrival_time", "task_id"])["task_id"]]
            if order_of(r) != expected:
                return False, f"seed {seed}: order differs"
        return True, "FIFO on the circular queue follows (arrival, id) on 5 workloads"

    def t_blueprint():
        w = with_pred(blueprint_demo_workload())
        f = simulate(w, "FIFO")
        e1, e2 = simulate(w, "EDF", True), simulate(w, "EDF", False)
        ok = (order_of(f) == [1, 2, 3] and order_of(e1) == [2, 3, 1] and order_of(e2) == [2, 3, 1]
              and fin(f) == {1: 5, 2: 8, 3: 10} and fin(e1) == {1: 10, 2: 3, 3: 5})
        return ok, f"FIFO {order_of(f)}, EDF {order_of(e1)}, finishes {fin(e1)}"

    def t_tb_fallback():
        for seed in range(4):
            w = with_pred(generate_workload(40, 1.1, 1.2, 2.5, seed), 0.0)
            for pre in (True, False):
                for cs in (0, 1):
                    a = simulate(w, "EDF", pre, cs)
                    b = simulate(w, "ML-EDF", pre, cs, 2.0, "tiebreak")
                    if not (a.tasks["completion_time"].to_numpy() == b.tasks["completion_time"].to_numpy()).all():
                        return False, f"seed {seed} pre={pre} cs={cs}"
        return True, "zero or missing predictions leave EDF unchanged"

    def t_tb_only_ties():
        rows = [(i + 1, i, 3, 100 + 7 * i, 3) for i in range(8)]          # unique deadlines
        w = pd.DataFrame(rows, columns=["task_id", "arrival_time", "execution_time", "deadline", "priority"])
        w["task_type"], w["input_size"] = "CPU", 50.0
        w = with_pred(w)
        w["miss_risk"] = np.random.default_rng(1).uniform(0, 1, len(w))
        same = (simulate(w, "EDF").tasks["completion_time"].to_numpy()
                == simulate(w, "ML-EDF", True, 0, 2.0, "tiebreak").tasks["completion_time"].to_numpy()).all()
        return same, "with all-different deadlines the advisory risk never changes the order"

    def t_tb_example():
        df = pd.DataFrame({"task_id": [1, 2, 3], "arrival_time": [0, 0, 0], "execution_time": [2, 2, 2],
                           "deadline": [20, 10, 10], "priority": [1, 1, 1], "task_type": "CPU", "input_size": 50.0,
                           "pred_exec": 2.0, "miss_risk": [0.9, 0.1, 0.8]})
        r = simulate(df, "ML-EDF", False, 0, 2.0, "tiebreak")
        return order_of(r) == [3, 2, 1], f"order {order_of(r)} (A=1 deadline 20, B=2 risk .1, C=3 risk .8)"

    def t_pred_file():
        base = with_pred(generate_workload(10, 1.0, 1.5, 3.0, 1))
        good = pd.DataFrame({"task_id": [1, 2, 3, 99], "miss_risk": [0.5, 1.7, np.nan, 0.2], "pred_exec": [3.0, -1.0, 4.0, 2.0]})
        new, rep = apply_prediction_file(base, good)
        ok = (new.loc[new.task_id == 1, "miss_risk"].iloc[0] == 0.5 and new.loc[new.task_id == 2, "miss_risk"].iloc[0] == 1.0
              and new.loc[new.task_id == 3, "miss_risk"].iloc[0] == 0.0 and (new.loc[new.task_id == 7, "miss_risk"] == 0.0).all()
              and rep["matched"] == 3 and rep["missing_defaulted_to_zero_risk"] == 7 and rep["ids_in_file_not_in_workload"] == 1
              and rep["risk_values_clipped"] == 1 and rep["pred_exec_values_ignored"] == 1)
        try:
            apply_prediction_file(base, pd.DataFrame({"id": [1]}))
            raised = False
        except ValueError:
            raised = True
        return ok and raised, f"report {rep}"

    def t_rtos_priority():
        w = with_pred(pd.DataFrame({"task_id": [1, 2], "arrival_time": [0, 1], "execution_time": [4, 2],
                                    "deadline": [50, 50], "priority": [3, 1], "task_type": "CPU", "input_size": 50.0}))
        r = simulate(w, "RTOS-FP", True)
        coop = simulate(w, "RTOS-FP", False)
        return (fin(r) == {1: 6, 2: 3} and r.summary["preemptions"] == 1 and fin(coop) == {1: 4, 2: 6}
                ), f"preemptive {fin(r)}, cooperative {fin(coop)}"

    def t_rtos_rr():
        w = with_pred(pd.DataFrame({"task_id": [1, 2], "arrival_time": [0, 0], "execution_time": [3, 3],
                                    "deadline": [50, 50], "priority": [2, 2], "task_type": "CPU", "input_size": 50.0}))
        r1, r2 = simulate(w, "RTOS-FP", True, 0, 2.0, "slack_risk", 1), simulate(w, "RTOS-FP", True, 0, 2.0, "slack_risk", 2)
        run1 = [int(x) for x in r1.trace[r1.trace.event_type == "RUN"]["task_id"]]
        run2 = [int(x) for x in r2.trace[r2.trace.event_type == "RUN"]["task_id"]]
        return run1 == [1, 2, 1, 2, 1, 2] and run2 == [1, 2, 1, 2], f"slice 1 {run1}, slice 2 {run2}"

    def t_rtos_invariants():
        bad = []
        for seed in range(4):
            w = generate_workload(40, [0.6, 1.0, 1.3, 0.9][seed], 1.2, 2.5, seed)
            for pre in (True, False):
                for cs in (0, 2):
                    for ts in (1, 3):
                        r = simulate(w, "RTOS-FP", pre, cs, 2.0, "slack_risk", ts)
                        fails = [c["check"] for c in validate_run(w, r, cs) if not c["passed"]]
                        if fails:
                            bad.append((seed, pre, cs, ts, fails[0]))
        return not bad, "all integrity checks pass for RTOS-FP" if not bad else str(bad[:2])

    def t_periodic_edf():
        rng = np.random.default_rng(3)
        for _ in range(12):
            n = int(rng.integers(2, 5))
            per = rng.choice([4, 5, 6, 8, 10, 12, 20], n, replace=False)
            wc = np.maximum(1, np.floor(per * rng.uniform(0.05, 1.0 / n))).astype(int)
            tasks = pd.DataFrame({"name": [f"T{i}" for i in range(n)], "period": per, "wcet": wc})
            ana = periodic_analysis(tasks)
            jobs, _, _ = periodic_jobs(tasks)
            miss = simulate(jobs, "EDF", True, 0).summary["deadline_misses"]
            if ana["edf_ok"] and miss != 0:
                return False, f"U={ana['utilization']:.2f} but {miss} misses"
        over = pd.DataFrame({"name": ["A", "B"], "period": [4, 6], "wcet": [3, 4]})
        jobs, _, _ = periodic_jobs(over)
        ok_over = (not periodic_analysis(over)["edf_ok"]) and simulate(jobs, "EDF").summary["deadline_misses"] > 0
        return ok_over, "U<=1 gave zero EDF misses on 12 random sets; U>1 gave misses"

    def t_rta():
        tasks = pd.DataFrame({"name": ["A", "B"], "period": [5, 7], "wcet": [2, 4]})
        ana = periodic_analysis(tasks)
        jobs, _, _ = periodic_jobs(tasks)
        rm_miss = simulate(jobs, "RTOS-FP", True).summary["deadline_misses"]
        edf_miss = simulate(jobs, "EDF", True).summary["deadline_misses"]
        rta = ana["rta"].set_index("task")
        agree = (not ana["rm_exact_ok"]) and rm_miss > 0 and ana["edf_ok"] and edf_miss == 0 and bool(rta.loc["A", "meets_deadline"]) and not bool(rta.loc["B", "meets_deadline"])
        ok2 = pd.DataFrame({"name": ["T1", "T2", "T3"], "period": [4, 6, 12], "wcet": [1, 2, 3]})
        a2 = periodic_analysis(ok2)
        j2, _, _ = periodic_jobs(ok2)
        agree2 = a2["rm_exact_ok"] == (simulate(j2, "RTOS-FP", True).summary["deadline_misses"] == 0) and a2["edf_ok"]
        return agree and agree2, f"RM unschedulable but EDF feasible (U={ana['utilization']:.3f}); exact test agrees with simulation"

    def t_ll():
        t = pd.DataFrame({"name": list("ABC"), "period": [4, 6, 12], "wcet": [1, 1, 1]})
        a = periodic_analysis(t)
        return abs(a["rm_bound"] - 3 * (2 ** (1 / 3) - 1)) < 1e-9 and a["hyperperiod"] == 12, f"bound {a['rm_bound']:.4f}"

    def t_validate_periodic():
        good = pd.DataFrame({"name": ["A", "B"], "period": [4, 6], "wcet": [1, 2]})
        c, e = validate_periodic(good)
        bads = [good.assign(name=["A", "A"]), good.assign(wcet=[5, 2]), good.assign(period=[0, 6]),
                good.assign(wcet=[1.5, 2]), good.assign(period=[997, 991])]
        res = [validate_periodic(b)[1] != [] for b in bads]
        return c is not None and not e and all(res), f"{sum(res)}/{len(res)} bad tables rejected"

    def t_exports():
        w = with_pred(generate_workload(20, 1.0, 1.5, 3.0, 2))
        res = {s: simulate(w, s) for s in SCHEDULERS}
        tr = pd.read_csv(StringIO(trace_csv(res)))
        pr = pd.read_csv(StringIO(predictions_csv(w)))
        js = json.loads(experiment_json(w, res, {"seed": 2}))
        ok = (list(tr.columns) == ["scheduler"] + TRACE_COLS and set(tr["scheduler"]) == set(SCHEDULERS)
              and list(pr.columns) == ["task_id", "pred_exec", "miss_risk"] and set(pr["task_id"]) == set(w["task_id"])
              and js["workload_id"] == workload_fingerprint(w) and set(js["summary"]) == set(SCHEDULERS))
        cc = contract_checks(w, w, res, SCHEDULERS)
        return ok and (cc["passed"] == "pass").all(), "trace.csv, predictions.csv and experiment.json round-trip and pass contract checks"

    for name, fn in [
        ("Circular queue: order, growth, wrap-around, empty", t_cq),
        ("FIFO on the circular queue keeps (arrival, id) order", t_fifo_queue),
        ("Blueprint T1 to T3: FIFO and EDF orders and finish times", t_blueprint),
        ("Advisory tie-break with no predictions equals EDF", t_tb_fallback),
        ("Advisory tie-break never overrides different deadlines", t_tb_only_ties),
        ("Blueprint tie-break example (risk breaks equal deadlines)", t_tb_example),
        ("predictions.csv loader: matching, defaults, clipping, bad file", t_pred_file),
        ("FreeRTOS-style scheduler: priority preemption and cooperative mode", t_rtos_priority),
        ("FreeRTOS-style scheduler: round-robin time slices", t_rtos_rr),
        ("FreeRTOS-style scheduler passes every integrity check", t_rtos_invariants),
        ("Periodic sets: EDF misses nothing when utilization <= 100%", t_periodic_edf),
        ("Response-time analysis agrees with simulation", t_rta),
        ("Liu and Layland bound and hyperperiod", t_ll),
        ("Periodic table validation", t_validate_periodic),
        ("Data-contract exports round-trip", t_exports),
    ]:
        case(name, fn)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Interface: styling and small HTML builders
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#F5F7FB;--surface:#FFFFFF;--ink:#14213D;--muted:#5A6785;--line:#E2E8F2;
--good:#1F9D63;--bad:#E5484D;--fifo:#64748B;--edf:#2563EB;--ml:#7C3AED;color-scheme:light}
html,body,.stApp{background:var(--bg)!important;font-family:'Manrope',system-ui,-apple-system,'Segoe UI',sans-serif}
:where(.stApp) :where(p,li,label,h1,h2,h3,h4,span,div){color:var(--ink);font-family:'Manrope',system-ui,sans-serif}
:where(.stApp) :where(h1,h2,h3,h4){font-weight:800;letter-spacing:-0.02em}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.block-container{padding-top:1.4rem;max-width:1180px}
section[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
section[data-testid="stSidebar"] .block-container{padding-top:1rem}
[data-testid="stSlider"],[data-testid="stToggle"],[data-testid="stCheckbox"],[data-testid="stRadio"]{filter:hue-rotate(222deg) saturate(.8)}
button[data-baseweb="tab"]{font-weight:700;color:var(--muted)}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--ink)}
div[data-baseweb="tab-highlight"]{background:var(--ink)!important}
.stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid var(--line);font-weight:700;background:#fff;color:var(--ink)}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--ink);color:var(--ink)}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:var(--ink);color:#fff;border-color:var(--ink)}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:#fff}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}

.hero{background:linear-gradient(120deg,#0E1A44 0%,#1B2A7A 100%);border-radius:20px;padding:30px 34px 26px;margin-bottom:18px}
.hero h1,.hero h1 *{color:#fff!important}
.hero h1{font-size:2.15rem;line-height:1.15;margin:0 0 8px 0;max-width:720px}
.hero p,.hero p *{color:#C9D3F5!important}
.hero p{font-size:1.02rem;line-height:1.55;margin:0 0 16px 0;max-width:680px}
.pills{display:flex;flex-wrap:wrap;gap:8px}
.pill{background:rgba(255,255,255,.12);color:#fff!important;border-radius:999px;padding:5px 12px;font-size:.82rem;font-weight:600}
.pill.ok{background:#D6F5E6;color:#0B5D39!important}
.pill.bad{background:#FFE0E0;color:#8E1B1B!important}

.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:0 0 22px 0}
.step{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px;display:flex;gap:12px;align-items:flex-start}
.step b{background:var(--ink);color:#fff!important;border-radius:50%;min-width:26px;height:26px;display:flex;align-items:center;justify-content:center;font-size:.85rem}
.step span{font-size:.92rem;line-height:1.45;color:var(--ink)}

.sc{background:#fff;border:1px solid var(--line);border-top:5px solid var(--c);border-radius:16px;padding:18px 20px 16px}
.sc-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:4px}
.sc-name{font-weight:800;font-size:1.15rem;color:var(--c)!important}
.badge{background:var(--c);color:#fff!important;font-size:.72rem;font-weight:700;padding:3px 9px;border-radius:999px}
.badge.tie{background:#E6EAF2;color:var(--muted)!important}
.sc-def{color:var(--muted)!important;font-size:.85rem;line-height:1.4;min-height:2.4em}
.sc-big{font-size:2.5rem;font-weight:800;letter-spacing:-0.03em;margin:10px 0 2px 0;line-height:1}
.sc-big small{font-size:.95rem;font-weight:600;color:var(--muted)!important;letter-spacing:0}
.sc-bar{height:8px;background:#EDF1F8;border-radius:99px;overflow:hidden;margin:10px 0 10px 0}
.sc-bar i{display:block;height:100%;background:var(--c);border-radius:99px}
.sc-foot{font-size:.86rem;color:var(--muted)!important}

.panel{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 20px;margin:6px 0 14px 0}
.panel h4{margin:0 0 4px 0;font-size:1.02rem}
.panel .sub{color:var(--muted)!important;font-size:.88rem;margin-bottom:12px}
.strip{display:flex;gap:14px;align-items:flex-start;margin:8px 0}
.strip-name{min-width:70px;font-weight:800;padding-top:1px}
.cells{display:flex;flex-wrap:wrap}
.cells i{display:inline-block;width:14px;height:14px;border-radius:4px;margin:0 3px 3px 0}
.cells i.ok{background:var(--good)}
.cells i.late{background:var(--bad);background-image:repeating-linear-gradient(135deg,rgba(255,255,255,.6) 0 2px,transparent 2px 5px)}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:.84rem;color:var(--muted);margin-top:10px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.insights{margin:0;padding-left:18px}
.insights li{margin:6px 0;line-height:1.5}
.brand{font-weight:800;font-size:1.25rem;letter-spacing:-0.02em;margin-bottom:2px}
.brand-sub{color:var(--muted)!important;font-size:.82rem;margin-bottom:14px}
.side-h{font-weight:800;font-size:.95rem;margin:16px 0 4px 0}
.callout{border-left:4px solid var(--ink);background:#fff;border-radius:0 12px 12px 0;padding:12px 16px;margin:8px 0 14px 0;font-size:.93rem;line-height:1.5}
.explain{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:6px 0 14px 0}
.explain div{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px;font-size:.9rem;line-height:1.5}
.explain b{display:block;margin-bottom:4px;font-size:.98rem}
@media (max-width:760px){.steps,.explain{grid-template-columns:1fr}.hero h1{font-size:1.6rem}.hero{padding:22px}}
</style>
"""

FRIENDLY_ROWS = [
    ("on_time", "Tasks finished on time", "higher"),
    ("deadline_misses", "Tasks finished late", "lower"),
    ("avg_waiting_time", "Average waiting time", "lower"),
    ("avg_response_time", "Average time until first run", "lower"),
    ("avg_tardiness", "Average lateness", "lower"),
    ("max_tardiness", "Worst lateness", "lower"),
    ("preemptions", "Times a running task was interrupted", "none"),
    ("context_switches", "Switches between tasks", "lower"),
    ("cpu_utilization_pct", "Processor busy (%)", "none"),
    ("total_simulation_time", "Time when the last task finished", "lower"),
]


def pills_html(items: list[str], verified: bool) -> str:
    chips = "".join(f"<span class='pill'>{t}</span>" for t in items)
    state = ("<span class='pill ok'>All integrity checks passed</span>" if verified
             else "<span class='pill bad'>An integrity check failed, see Verify and learn</span>")
    return f"<div class='pills'>{chips}{state}</div>"


def hero_html(items: list[str], verified: bool) -> str:
    return (
        "<div class='hero'><h1>Which scheduler meets the most deadlines?</h1>"
        "<p>The same set of tasks runs through three schedulers on one processor. "
        "See who finishes on time, and what machine learning changes.</p>"
        + pills_html(items, verified) + "</div>"
    )


def steps_html() -> str:
    steps = [
        "Tasks arrive, each with the time it needs and a deadline.",
        "Each scheduler decides which task runs next. All three get the identical tasks.",
        "Count the tasks that finished before their deadline. Most on time wins.",
    ]
    return "<div class='steps'>" + "".join(f"<div class='step'><b>{i}</b><span>{s}</span></div>"
                                           for i, s in enumerate(steps, 1)) + "</div>"


def scorecard_html(name: str, summary: dict, n: int, best: set, n_active: int) -> str:
    late = summary["deadline_misses"]
    on = n - late
    pct = 100 * on / max(1, n)
    if len(best) == n_active:
        badge = "<span class='badge tie'>All tied</span>"
    elif name in best:
        badge = "<span class='badge'>Most on time</span>"
    else:
        badge = ""
    return (
        f"<div class='sc' style='--c:{COLORS[name]}'>"
        f"<div class='sc-head'><span class='sc-name'>{name}</span>{badge}</div>"
        f"<div class='sc-def'>{DEFS[name]}</div>"
        f"<div class='sc-big'>{on}<small> of {n} on time</small></div>"
        f"<div class='sc-bar'><i style='width:{pct:.1f}%'></i></div>"
        f"<div class='sc-foot'>{late} late. Average wait {summary['avg_waiting_time']:.1f} time units.</div></div>"
    )


def strip_html(res: SimResult, name: str) -> str:
    t = res.tasks.sort_values(["arrival_time", "task_id"])
    cells = []
    for tid, fin, dl, late in zip(t["task_id"], t["completion_time"], t["deadline"], t["deadline_missed"]):
        state = "late" if late else "on time"
        cells.append(f"<i class='{'late' if late else 'ok'}' title='Task {tid}: finished at {fin}, deadline {dl} ({state})'></i>")
    return (f"<div class='strip'><div class='strip-name' style='color:{COLORS[name]}'>{name}</div>"
            f"<div class='cells'>{''.join(cells)}</div></div>")


def build_insights(table: pd.DataFrame, results: dict, n: int) -> list[str]:
    out = []
    misses = table["deadline_misses"].astype(int)
    best_val = misses.min()
    best = [s for s in table.index if misses[s] == best_val]
    on = n - best_val
    if len(best) == len(table):
        out.append(f"All schedulers finished the same number of tasks on time: {on} of {n}.")
    else:
        out.append(f"<b>{' and '.join(best)}</b> met the most deadlines: {on} of {n} tasks on time ({100 * on / n:.0f}%).")
    if "FIFO" in table.index and "EDF" in table.index:
        d = int(misses["FIFO"] - misses["EDF"])
        if d > 0:
            out.append(f"EDF finished {d} more tasks on time than FIFO, because it looks at deadlines and FIFO does not.")
        elif d < 0:
            out.append(f"FIFO finished {-d} more tasks on time than EDF on this workload.")
        else:
            out.append("FIFO and EDF finished the same number of tasks on time on this workload.")
    if "ML-EDF" in table.index and "EDF" in table.index:
        d = int(misses["EDF"] - misses["ML-EDF"])
        if d > 0:
            out.append(f"ML-EDF beat EDF here by {d} task{'s' if d != 1 else ''}. Check the Is it luck? tab to see whether that repeats.")
        elif d < 0:
            out.append(f"ML-EDF finished {-d} fewer task{'s' if d != -1 else ''} on time than EDF on this workload.")
        else:
            out.append("ML-EDF and EDF finished the same number of tasks on time.")
        pe, pm = int(table.loc["EDF", "preemptions"]), int(table.loc["ML-EDF", "preemptions"])
        if pm >= 10 and pm > 2 * pe:
            out.append(f"ML-EDF interrupted running tasks {pm} times against {pe} for EDF. "
                       "Every switch can cost time, which is how a clever idea can lose to a simple one.")
    out.append("This is one set of tasks. Open <b>Is it luck?</b> to repeat the test on many.")
    return out


def friendly_table(table: pd.DataFrame, n: int) -> pd.DataFrame:
    t = table.copy()
    t["on_time"] = n - t["deadline_misses"].astype(int)
    return pd.DataFrame({label: t[key] for key, label, _ in FRIENDLY_ROWS}).T


def styled_friendly(df: pd.DataFrame):
    directions = {label: d for _, label, d in FRIENDLY_ROWS}

    def hl(row):
        d = directions[row.name]
        if d == "none":
            return [""] * len(row)
        best = row.max() if d == "higher" else row.min()
        return ["background-color:#DDF5E8;font-weight:700" if np.isclose(v, best) else "" for v in row]

    def fmt(v):
        v = float(v)
        return f"{v:,.0f}" if v.is_integer() else f"{v:,.2f}"

    try:
        return df.style.apply(hl, axis=1).format(fmt)
    except Exception:
        return df


def panel_open(title: str, sub: str = "") -> None:
    st.markdown(f"<div class='panel'><h4>{title}</h4><div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Scheduler Lab: which scheduler meets the most deadlines?",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)
st.session_state.setdefault("seed", 42)


def _new_seed():
    st.session_state["seed"] = int(np.random.default_rng().integers(0, 1_000_000))


# ---- Sidebar --------------------------------------------------------------- #
with st.sidebar:
    st.markdown("<div class='brand'>Scheduler Lab</div>"
                "<div class='brand-sub'>Compare how tasks get scheduled</div>", unsafe_allow_html=True)

    st.markdown("<div class='side-h'>1. Pick a scenario</div>", unsafe_allow_html=True)
    scenario = st.radio("Scenario", list(SCENARIOS), index=1, label_visibility="collapsed")
    st.caption(SCENARIOS[scenario][1])
    n_tasks = st.slider("Number of tasks", 10, 300, 60, step=10)
    st.button("Shuffle to a new set of tasks", on_click=_new_seed)

    st.markdown("<div class='side-h'>2. Set the rules</div>", unsafe_allow_html=True)
    preemptive = st.toggle("A more urgent task may interrupt the running one", value=True)
    rtos_on = st.toggle("Also run a FreeRTOS-style scheduler", value=False,
                        help="Adds fixed priorities with round-robin time slices, the default FreeRTOS behaviour.")

    with st.expander("Advanced settings"):
        source = st.radio("Where do tasks come from?", ["Generate", "Upload CSV", "Blueprint demo (3 tasks)"])
        upload = None
        custom = False
        load, smin, smax = DIFFICULTY[SCENARIOS[scenario][0]]
        if source == "Generate":
            custom = st.checkbox("Set load and deadlines by hand")
            if custom:
                load = st.slider("How busy the processor is", 0.3, 1.8, float(load), step=0.05,
                                 help="1.0 means work arrives about as fast as it can be done.")
                smin, smax = st.slider("Deadline room (min, max)", 1.0, 5.0, (float(smin), float(smax)), step=0.1,
                                       help="deadline = arrival + run time x this number")
            st.number_input("Random seed", 0, 1_000_000, key="seed",
                            help="The same seed always gives the same tasks.")
        elif source == "Upload CSV":
            upload = st.file_uploader("CSV file", type="csv")
            st.caption("Needs: task_id, arrival_time, execution_time, deadline. "
                       "Optional: priority, task_type, input_size. Whole numbers only.")
        cs_cost = int(st.number_input("Cost of switching tasks (time units)", 0, 10, 0,
                                      help="Time lost every time the processor changes task."))
        ml_variant = st.selectbox("How ML-EDF ranks tasks", list(ML_VARIANTS), format_func=lambda k: ML_VARIANTS[k])
        risk_weight = st.slider("How much ML-EDF trusts its lateness risk", 0.0, 10.0, 2.0, step=0.5,
                                help="0 ignores the risk estimate completely.")
        pred_upload = st.file_uploader("Use your own predictions.csv for ML-EDF", type="csv",
                                       help="Columns: task_id, miss_risk (pred_exec optional). Missing tasks default to risk 0.")
        time_slice = int(st.number_input("FreeRTOS-style time slice (ticks)", 1, 10, 1))
        st.caption("Machine-learning training")
        n_workloads = st.slider("Practice workloads", 10, 80, 30, step=5)
        tasks_per = st.slider("Tasks per practice workload", 50, 300, 150, step=25)
        n_estimators = st.slider("Trees per model", 20, 300, 100, step=20)

# ---- Workload -------------------------------------------------------------- #
seed = int(st.session_state["seed"])
if source == "Generate":
    workload = generate_workload(n_tasks, load, smin, smax, seed)
    workload_name = f"seed {seed}"
elif source.startswith("Blueprint"):
    workload = blueprint_demo_workload()
    workload_name = "blueprint demo"
else:
    if upload is None:
        st.markdown(hero_html(["Waiting for your CSV file"], True), unsafe_allow_html=True)
        st.info("Upload a CSV file in Advanced settings, or choose Generate to use random tasks.")
        st.stop()
    try:
        raw = pd.read_csv(upload)
    except Exception as exc:
        st.error(f"The CSV file could not be read: {exc}")
        st.stop()
    workload, errs, warns = validate_workload(raw)
    for w_ in warns:
        st.warning(w_)
    if errs:
        st.error("The uploaded tasks have problems. Fix these and upload again:\n\n" + "\n".join(f"- {e}" for e in errs))
        st.stop()
    workload_name = "your CSV"

# ---- Models, predictions, simulations -------------------------------------- #
models = None
try:
    models = train_models(n_workloads, tasks_per, n_estimators, seed, preemptive, cs_cost)
except Exception as exc:
    st.error(f"The machine-learning models could not be trained ({exc}). FIFO and EDF still run; ML-EDF is switched off.")

active = SCHEDULERS if models else ["FIFO", "EDF"]
repaired = 0
pred_report = None
if models:
    try:
        work, repaired = add_predictions(workload, models)
        if pred_upload is not None:
            try:
                work, pred_report = apply_prediction_file(work, pd.read_csv(pred_upload))
            except Exception as exc:
                st.error(f"Your predictions.csv could not be used ({exc}). The built-in models are used instead.")
    except Exception as exc:
        st.error(f"Predictions failed ({exc}). ML-EDF is switched off for this workload.")
        models, active, work = None, ["FIFO", "EDF"], workload
else:
    work = workload

if rtos_on:
    active = active + ["RTOS-FP"]
results = run_schedulers(work, active, preemptive, cs_cost, risk_weight, ml_variant, time_slice)
table = summary_table(results)
checks = {s: validate_run(workload, results[s], cs_cost) for s in active}
all_ok = all(c["passed"] for s in active for c in checks[s])
fingerprints = {r.fingerprint for r in results.values()}
same_workload = len(fingerprints) == 1
n = len(workload)
verified = all_ok and same_workload

mode = "Interruptions allowed" if preemptive else "No interruptions"
scenario_label = scenario if source == "Generate" else ("Blueprint demo" if source.startswith("Blueprint") else "Uploaded tasks")
st.markdown(hero_html([f"{scenario_label} scenario", f"{n} tasks", mode,
                       f"Task set {next(iter(fingerprints))}"], verified), unsafe_allow_html=True)
st.markdown(steps_html(), unsafe_allow_html=True)
if repaired:
    st.warning(f"{repaired} unusable machine-learning prediction(s) were replaced with safe defaults.")

tab_res, tab_time, tab_tasks, tab_ml, tab_exp, tab_learn, tab_rtos, tab_data = st.tabs(
    ["Results", "Timeline", "Tasks", "Machine learning", "Is it luck?", "Verify and learn", "RTOS lab", "Data files"]
)

# ---- Results --------------------------------------------------------------- #
with tab_res:
    misses = table["deadline_misses"].astype(int)
    best = {s for s in table.index if misses[s] == misses.min()}
    cols = st.columns(len(active))
    for col, s in zip(cols, active):
        col.markdown(scorecard_html(s, results[s].summary, n, best, len(active)), unsafe_allow_html=True)

    strips = "".join(strip_html(results[s], s) for s in active)
    st.markdown(
        "<div class='panel'><h4>Every task, one square each</h4>"
        "<div class='sub'>Squares run in order of arrival. Hover a square for its details.</div>"
        + strips +
        "<div class='legend'><span><i style='background:#1F9D63'></i>Finished on time</span>"
        "<span><i style='background:#E5484D;background-image:repeating-linear-gradient(135deg,rgba(255,255,255,.6) 0 2px,transparent 2px 5px)'></i>Finished late</span></div></div>",
        unsafe_allow_html=True)

    items = "".join(f"<li>{t}</li>" for t in build_insights(table, results, n))
    st.markdown(f"<div class='panel'><h4>What happened</h4><ul class='insights'>{items}</ul></div>",
                unsafe_allow_html=True)

    st.markdown("#### Side by side")
    st.dataframe(styled_friendly(friendly_table(table, n)), height=390)
    st.caption("Green cells mark the best value in each row. Rows without colour have no better or worse direction. "
               "No single number decides which scheduler is best.")

    with st.expander("See the numbers as charts"):
        chart_keys = [("deadline_misses", "Tasks finished late"), ("avg_waiting_time", "Average waiting time"),
                      ("avg_response_time", "Average time until first run"), ("context_switches", "Switches between tasks"),
                      ("preemptions", "Interruptions"), ("cpu_utilization_pct", "Processor busy (%)")]
        gcols = st.columns(3)
        for i, (k, label) in enumerate(chart_keys):
            fig = px.bar(table.reset_index(), x="scheduler", y=k, color="scheduler", color_discrete_map=COLORS, title=label)
            style_fig(fig, 280).update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
            gcols[i % 3].plotly_chart(fig, key=f"cmp_{k}")
    with st.expander("All technical metrics"):
        st.dataframe(table.rename(columns=LABELS).T)
    with st.expander("Spread of waiting and lateness"):
        dist_metric = st.radio("Measure", ["waiting_time", "response_time", "turnaround_time", "tardiness"],
                               format_func=lambda k: {"waiting_time": "Waiting time", "response_time": "Time until first run",
                                                      "turnaround_time": "Turnaround time", "tardiness": "Lateness"}[k],
                               horizontal=True, key="dist_metric")
        dist = pd.concat([results[s].tasks.assign(scheduler=s) for s in active], ignore_index=True)
        fig = px.box(dist, x="scheduler", y=dist_metric, color="scheduler", color_discrete_map=COLORS, points="outliers")
        st.plotly_chart(style_fig(fig, 320).update_layout(showlegend=False, xaxis_title=None, yaxis_title=None), key="dist_box")
        st.caption("Each box covers the middle half of the tasks; the line inside is the median. A scheduler can have a good average and a bad worst case.")

# ---- Timeline -------------------------------------------------------------- #
with tab_time:
    st.markdown("<div class='callout'>Each bar is a task using the processor. "
                "<b>Green</b> tasks finish on time, <b>red</b> tasks finish late, grey is idle time, "
                "orange is time lost switching, and a diamond marks a deadline. "
                "If a task appears in several pieces, it was interrupted.</div>", unsafe_allow_html=True)
    t_min = int(workload["arrival_time"].min())
    t_max = int(max(r.summary["total_simulation_time"] for r in results.values()))
    t_lo, t_hi = st.slider("Zoom to a time window", t_min, t_max, (t_min, min(t_max, t_min + 100)))
    for s in active:
        st.plotly_chart(gantt_figure(results[s], f"{s}: last task finishes at time {results[s].summary['total_simulation_time']}",
                                     t_lo, t_hi, COLORS[s]), key=f"gantt_{s}")
        order = results[s].trace[results[s].trace["event_type"] == "RUN"].drop_duplicates("task_id")["task_id"].tolist()
        with st.expander(f"{s}: the order tasks first ran in"):
            st.code(" -> ".join(str(x) for x in order))

# ---- Tasks ----------------------------------------------------------------- #
with tab_tasks:
    st.markdown("#### The tasks every scheduler received")
    st.caption(f"Task set {next(iter(fingerprints))}. This code is a fingerprint of the table below, "
               "and every result stores the fingerprint of the tasks it was given.")
    shown = workload.rename(columns={
        "task_id": "Task", "arrival_time": "Arrives at", "execution_time": "Needs (time units)",
        "deadline": "Deadline", "priority": "Priority", "task_type": "Type", "input_size": "Input size"})
    st.dataframe(shown, hide_index=True, height=300)
    st.download_button("Download these tasks as CSV", workload.to_csv(index=False), "tasks.csv", "text/csv")

    st.markdown("#### What each scheduler did with them")
    c1, c2 = st.columns([1, 1])
    sched = c1.radio("Scheduler", active, horizontal=True, key="task_sched")
    only_late = c2.checkbox("Show only late tasks")
    d = results[sched].tasks.copy()
    d["late_by"] = d["tardiness"]
    d["result"] = np.where(d["deadline_missed"], "Late", "On time")
    cols_ = {"task_id": "Task", "arrival_time": "Arrives", "execution_time": "Needed", "deadline": "Deadline",
             "start_time": "Started", "completion_time": "Finished", "waiting_time": "Waited",
             "late_by": "Late by", "result": "Result"}
    if "pred_exec" in d:
        d["pred_exec"] = d["pred_exec"].round(1)
        d["risk_pct"] = (d["miss_risk"] * 100).round(0)
        cols_.update({"pred_exec": "AI guess of run time", "risk_pct": "AI lateness risk (%)"})
    view = d[list(cols_)].rename(columns=cols_)
    if only_late:
        view = view[view["Result"] == "Late"]
    st.dataframe(view, hide_index=True, height=360)
    st.download_button("Download these results as CSV", view.to_csv(index=False), f"{sched}_results.csv", "text/csv")
    with st.expander("Raw execution trace"):
        st.dataframe(results[sched].trace, hide_index=True)

# ---- Machine learning ------------------------------------------------------ #
with tab_ml:
    if models is None:
        st.warning("The machine-learning models are unavailable, so ML-EDF is switched off.")
    else:
        st.markdown(
            "<div class='explain'>"
            "<div><b>1. Learn from practice</b>Two models study many made-up workloads. One learns how long a task really runs. "
            "The other learns which tasks end up late.</div>"
            "<div><b>2. Guess for each task</b>For your tasks, the models guess the run time and the chance of being late. "
            "The scheduler never sees the true run time.</div>"
            "<div><b>3. Rank the tasks</b>ML-EDF mixes the guesses with each deadline to pick the next task. "
            "FIFO and EDF ignore the guesses completely.</div></div>", unsafe_allow_html=True)

        m, cm_ = models["reg_metrics"], models["clf_metrics"]
        typical = float(workload["execution_time"].mean())
        a, b = st.columns(2)
        with a:
            st.markdown("#### Guessing how long a task runs")
            st.markdown(f"<div class='callout'>On practice tasks the models had never seen, the guess was off by "
                        f"<b>{m['MAE']:.1f} time units</b> on average. A typical task here needs about {typical:.0f}, "
                        f"so that is roughly {100 * m['MAE'] / max(typical, 1):.0f}% of a task. R2 = {m['R2']:.2f} (1.0 is perfect).</div>",
                        unsafe_allow_html=True)
            pa = prediction_analysis(work, results, risk_weight, ml_variant)
            fig = px.scatter(pa, x="execution_time", y="pred_exec", opacity=0.65,
                             labels={"execution_time": "Real run time", "pred_exec": "Guessed run time"},
                             title="Your tasks: guess against reality")
            fig.update_traces(marker=dict(color=COLORS["ML-EDF"], size=8))
            top = float(pa["execution_time"].max())
            fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line=dict(dash="dash", color="#94A3B8"))
            st.plotly_chart(style_fig(fig, 320), key="ml_cur_scatter")
            st.caption("Dots on the dashed line are perfect guesses.")
        with b:
            st.markdown("#### Guessing which tasks end up late")
            if models["clf"] is None:
                st.warning("The practice workloads never produced both outcomes, so no lateness model was trained "
                           "and ML-EDF treats every task as equally safe.")
            else:
                auc = cm_.get("ROC-AUC")
                if auc is not None:
                    st.markdown(f"<div class='callout'>Shown a late task and an on-time task, the model rated the late "
                                f"one as riskier <b>{auc * 100:.0f}% of the time</b> (50% would be a coin flip). "
                                "That is useful but far from certain, so a risk score is a hint, not a promise.</div>",
                                unsafe_allow_html=True)
                if "missed_under_EDF" in pa:
                    fig = px.box(pa.assign(outcome=np.where(pa["missed_under_EDF"], "Was late under EDF", "On time under EDF")),
                                 x="outcome", y="miss_risk", points="all", color="outcome",
                                 color_discrete_map={"Was late under EDF": BAD, "On time under EDF": GOOD},
                                 labels={"miss_risk": "Predicted lateness risk", "outcome": ""},
                                 title="Predicted risk against what happened under EDF")
                    st.plotly_chart(style_fig(fig, 320).update_layout(showlegend=False), key="ml_cur_box")
                    st.caption("Good risk scores put the red box above the green box.")

        with st.expander("Technical scores and confusion matrix"):
            x1, x2, x3 = st.columns(3)
            x1.metric("MAE", f"{m['MAE']:.2f}")
            x2.metric("RMSE", f"{m['RMSE']:.2f}")
            x3.metric("R2", f"{m['R2']:.3f}")
            if models["clf"] is not None:
                mc = st.columns(4)
                for i, (k, v) in enumerate(cm_.items()):
                    mc[i % 4].metric(k, f"{v:.3f}")
                cmx = models["confusion"]
                st.dataframe(pd.DataFrame(cmx, index=["Actually on time", "Actually late"],
                                          columns=["Predicted on time", "Predicted late"]))
                st.caption(f"Share of practice tasks that ended late under EDF: train {models['train_miss_rate']:.0%}, "
                           f"test {models['test_miss_rate']:.0%}. The labels come from simulating EDF, "
                           "so the lateness model describes risk under EDF, not under ML-EDF. "
                           "Everything here uses made-up tasks, so the scores say how well the models learned this "
                           "generator, not how well they would do on real programs.")
            st.dataframe(pa.round(3), hide_index=True)
            report = {"regression": models["reg_metrics"], "classifier": models["clf_metrics"],
                      "confusion_matrix": None if models["confusion"] is None else models["confusion"].tolist(),
                      "train_miss_rate": models["train_miss_rate"], "test_miss_rate": models["test_miss_rate"],
                      "config": models["config"]}
            st.download_button("Download ML report (JSON)", json.dumps(report, indent=2),
                               "ml_evaluation.json", "application/json")

# ---- Experiments ----------------------------------------------------------- #
with tab_exp:
    st.markdown("<div class='callout'>One set of tasks can flatter any scheduler. Here the same test runs on many "
                "different sets, at several difficulty levels, so the result does not depend on luck.</div>",
                unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3)
    sizes = e1.multiselect("Number of tasks", [30, 60, 120, 200], default=[60])
    levels = e2.multiselect("Scenarios", list(SCENARIOS), default=list(SCENARIOS))
    n_seeds = e3.slider("Task sets per setting", 3, 30, 10)
    st.caption("Uses the rules from the sidebar: interruptions, switching cost and ML-EDF settings.")
    if st.button("Run the experiment", type="primary"):
        if not sizes or not levels:
            st.warning("Pick at least one number of tasks and one scenario.")
        else:
            bar = st.progress(0.0)
            raw_exp = run_experiment(sizes, [SCENARIOS[x][0] for x in levels], n_seeds, seed, models, preemptive,
                                     cs_cost, risk_weight, ml_variant, bar, extra=(["RTOS-FP"] if rtos_on else []))
            bar.empty()
            raw_exp["scenario"] = raw_exp["difficulty"].map(SCENARIO_OF)
            st.session_state["experiment"] = raw_exp
            st.session_state["experiment_cfg"] = {"interruptions": preemptive, "switch_cost": cs_cost,
                                                  "ml_formula": ml_variant, "risk_weight": risk_weight}
    exp = st.session_state.get("experiment")
    if exp is None:
        st.info("Choose your settings and run the experiment. It takes a few seconds.")
    else:
        if not exp["integrity_ok"].all():
            st.error(f"{int((~exp['integrity_ok']).sum())} simulation(s) failed integrity checks.")
        if {"EDF", "ML-EDF"}.issubset(set(exp["scheduler"])):
            piv = exp.pivot_table(index=["tasks", "scenario", "seed"], columns="scheduler",
                                  values="deadline_misses").reset_index()
            fewer, same, more = int((piv["ML-EDF"] < piv["EDF"]).sum()), int((piv["ML-EDF"] == piv["EDF"]).sum()), int((piv["ML-EDF"] > piv["EDF"]).sum())
            st.markdown(f"<div class='panel'><h4>ML-EDF against EDF, task set by task set</h4>"
                        f"<div class='sub'>{len(piv)} task sets compared</div>"
                        f"<ul class='insights'><li>ML-EDF finished <b>more</b> tasks on time in <b>{fewer}</b></li>"
                        f"<li>They finished the <b>same</b> number in <b>{same}</b></li>"
                        f"<li>ML-EDF finished <b>fewer</b> tasks on time in <b>{more}</b></li></ul></div>",
                        unsafe_allow_html=True)
        metric_choice = st.radio("Show", ["Late tasks", "Average waiting time", "Interruptions"], horizontal=True)
        col = {"Late tasks": "deadline_misses", "Average waiting time": "avg_waiting_time",
               "Interruptions": "preemptions"}[metric_choice]
        agg = exp.groupby(["tasks", "scenario", "scheduler"])[col].agg(["mean", "std"]).reset_index()
        size_pick = st.selectbox("Number of tasks", sorted(exp["tasks"].unique()))
        sub = agg[agg["tasks"] == size_pick]
        fig = px.bar(sub, x="scenario", y="mean", error_y="std", color="scheduler", barmode="group",
                     color_discrete_map=COLORS, category_orders={"scenario": list(SCENARIOS), "scheduler": SCHEDULERS},
                     labels={"mean": metric_choice, "scenario": ""},
                     title=f"{metric_choice}, average over task sets (lower is better; whiskers show spread)")
        st.plotly_chart(style_fig(fig, 380), key="exp_chart")
        with st.expander("Full numbers and downloads"):
            keys = ["deadline_misses", "avg_waiting_time", "avg_turnaround_time", "avg_response_time",
                    "cpu_utilization_pct", "context_switches", "preemptions"]
            full = exp.groupby(["tasks", "scenario", "scheduler"])[keys].agg(["mean", "std"]).round(3)
            full.columns = [f"{a}_{b}" for a, b in full.columns]
            full = full.reset_index()
            st.dataframe(full, hide_index=True)
            d1, d2, d3 = st.columns(3)
            d1.download_button("Summary CSV", full.to_csv(index=False), "scheduler_comparison.csv", "text/csv")
            d2.download_button("Raw CSV", exp.to_csv(index=False), "experiment_raw.csv", "text/csv")
            d3.download_button("Raw JSON", exp.to_json(orient="records", indent=2), "experiment_raw.json", "application/json")
            st.caption(f"Settings used: {st.session_state.get('experiment_cfg')}")

# ---- Verify and learn ------------------------------------------------------ #
with tab_learn:
    st.markdown("#### How to read this app")
    st.markdown(
        "<div class='explain'>"
        "<div><b>FIFO</b>Runs tasks in the order they arrive, like a queue at a counter. Simple and fair, "
        "but an urgent task can wait behind a relaxed one.</div>"
        "<div><b>EDF</b>Earliest Deadline First. Whenever the processor is free it picks the task whose deadline is "
        "closest. A strong classic for real-time systems.</div>"
        "<div><b>ML-EDF</b>This project's idea. It adds machine-learning guesses of run time and lateness risk to the "
        "deadline. Whether that helps is exactly what the app tests.</div></div>", unsafe_allow_html=True)
    with st.expander("Words used in this app"):
        st.markdown(
            "- **Deadline**: the time by which a task must finish. Finishing exactly on it counts as on time.\n"
            "- **Waiting time**: time from arrival to finish, minus the time the task actually needed.\n"
            "- **Interruption (preemption)**: a running task is paused because a more urgent one arrived.\n"
            "- **Switch cost**: time the processor loses each time it changes task. Set in Advanced settings.\n"
            "- **Idle**: nothing was ready, so the processor waited for the next arrival.\n"
            "- **Lateness**: how long after its deadline a task finished.")
    with st.expander("How ML-EDF ranks tasks"):
        st.markdown(
            "Smaller score runs first. Ties fall back to the EDF order.\n\n"
            "- **Original formula**: `(deadline - now - guessed remaining time) - w x risk`\n"
            "- **Risk-adjusted deadline**: `deadline - w x risk x guessed run time`, which equals EDF when w is 0.\n\n"
            "`w` is the slider named *How much ML-EDF trusts its lateness risk*. "
            "The original formula behaves like Least Laxity First: the running task's score gets worse while it runs, "
            "so waiting tasks keep overtaking it and interruptions can multiply. "
            "The second formula keeps a task's score fixed while it runs.")
    with st.expander("How the simulator counts things"):
        st.markdown(
            "- Time moves in whole steps on a virtual clock, on one processor.\n"
            "- Arrivals are admitted before any decision at the same time.\n"
            "- A switch happens when the processor runs a different task from the last one. "
            "The first task and the first task after idle time are free.\n"
            "- The real run time is always what a task uses. Guesses only affect ML-EDF's ranking.\n"
            "- Processor busy (%) = running time divided by (end time minus first arrival).")
    st.markdown("<div class='callout'><b>What this is not.</b> It is a simulator inspired by real-time operating systems. "
                "No FreeRTOS or Zephyr is involved, no hardware is timed, IO tasks do not wait on devices and periodic "
                "tasks do not repeat. A hardware demonstration would be a separate project phase.</div>",
                unsafe_allow_html=True)

    st.markdown("#### Can the numbers be trusted?")
    st.caption("After every run the app re-checks each schedule using only its recorded trace.")
    for s in active:
        ck = pd.DataFrame(checks[s])
        ok = ck["passed"].all()
        with st.expander(f"{s}: {'all ' + str(len(ck)) + ' checks passed' if ok else 'some checks FAILED'}", expanded=not ok):
            ck["passed"] = ck["passed"].map({True: "pass", False: "FAIL"})
            st.dataframe(ck, hide_index=True)
    st.markdown("**Built-in self-tests.** Small hand-worked scenarios for the heap, schedulers, switching cost, idle time, "
                "CSV validation and prediction repair.")
    if st.button("Run self-tests"):
        st.session_state["self_tests"] = pd.concat([run_self_tests(), run_extension_tests()], ignore_index=True)
    tests = st.session_state.get("self_tests")
    if tests is not None:
        n_pass = int(tests["passed"].sum())
        (st.success if n_pass == len(tests) else st.error)(f"{n_pass} of {len(tests)} self-tests passed.")
        view = tests.copy()
        view["passed"] = view["passed"].map({True: "pass", False: "FAIL"})
        st.dataframe(view, hide_index=True)


# ---- RTOS lab (extension) --------------------------------------------------- #
with tab_rtos:
    st.markdown("<div class='callout'><b>Real RTOS ideas, still a simulator.</b> Real-time operating systems mostly run "
                "<b>periodic tasks</b> under <b>fixed priorities</b>. This lab lets you describe such a task set, check it "
                "with classic schedulability theory, then watch EDF and a FreeRTOS-style scheduler run it. "
                "Nothing here runs on FreeRTOS itself; a C template at the bottom is your starting point for that.</div>",
                unsafe_allow_html=True)
    st.markdown("#### 1. Describe a periodic task set")
    st.caption("Every task releases a job each period and needs wcet ticks of processor time. "
               "The deadline is the next release. One simulator time unit equals one FreeRTOS tick.")
    seed_tasks = pd.DataFrame({"name": ["T1", "T2", "T3"], "period": [4, 6, 12], "wcet": [1, 2, 3]})
    edited = st.data_editor(seed_tasks, num_rows="dynamic", hide_index=True, key="periodic_editor")
    ptasks, perrs = validate_periodic(edited)
    if perrs:
        st.error("Fix the task table:\n\n" + "\n".join(f"- {e}" for e in perrs))
    else:
        ana = periodic_analysis(ptasks)
        st.markdown("#### 2. What the theory says")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Processor utilization", f"{ana['utilization'] * 100:.1f}%")
        m2.metric("Rate-Monotonic safe limit", f"{ana['rm_bound'] * 100:.1f}%",
                  help="Liu and Layland: below this utilization, fixed priorities by period are guaranteed to work.")
        m3.metric("EDF can schedule it", "Yes" if ana["edf_ok"] else "No",
                  help="With deadlines equal to periods and no overhead, EDF works exactly when utilization is at most 100%.")
        m4.metric("Fixed priorities (exact test)", "Yes" if ana["rm_exact_ok"] else "No",
                  help="Response-time analysis: the worst-case response of every task is within its period.")
        if ana["utilization"] > ana["rm_bound"] and ana["edf_ok"]:
            st.info("Utilization is above the Rate-Monotonic safe limit, so the limit alone proves nothing. "
                    "The exact test below decides for fixed priorities, while EDF is guaranteed to work.")
        rta = ana["rta"].rename(columns={"task": "Task", "period": "Period", "wcet": "Needs", "rm_rank": "Rank by period",
                                          "freertos_priority": "FreeRTOS priority", "worst_response": "Worst response",
                                          "meets_deadline": "Meets deadline"})
        rta["Meets deadline"] = rta["Meets deadline"].map({True: "Yes", False: "No"})
        st.dataframe(rta, hide_index=True)

        st.markdown("#### 3. Watch both schedulers run one hyperperiod")
        jobs, jlabels, hyper = periodic_jobs(ptasks)
        rt_runs = {"EDF": simulate(jobs, "EDF", True, cs_cost),
                   "RTOS-FP": simulate(jobs, "RTOS-FP", preemptive, cs_cost, risk_weight, ml_variant, time_slice)}
        rt_ok = all(c["passed"] for r in rt_runs.values() for c in validate_run(jobs, r, cs_cost))
        cA, cB = st.columns(2)
        for col, s in zip((cA, cB), rt_runs):
            miss_n = rt_runs[s].summary["deadline_misses"]
            col.markdown(scorecard_html(s, rt_runs[s].summary, len(jobs),
                                        {x for x in rt_runs if rt_runs[x].summary["deadline_misses"] == min(r.summary["deadline_misses"] for r in rt_runs.values())},
                                        2), unsafe_allow_html=True)
        st.caption(f"The hyperperiod is {hyper} ticks and contains {len(jobs)} jobs. "
                   f"FreeRTOS-style rules: {'preemptive' if preemptive else 'cooperative'}, time slice {time_slice} tick(s), "
                   f"switch cost {cs_cost}. Integrity checks: {'all passed' if rt_ok else 'FAILED'}.")
        edf_m, fp_m = rt_runs["EDF"].summary["deadline_misses"], rt_runs["RTOS-FP"].summary["deadline_misses"]
        lines = [f"Theory says EDF {'can' if ana['edf_ok'] else 'cannot'} schedule this set; the simulation shows {edf_m} missed deadline(s)."
                 + ("" if cs_cost == 0 else " Switch cost above 0 breaks the theory's no-overhead assumption."),
                 f"The exact fixed-priority test says {'schedulable' if ana['rm_exact_ok'] else 'not schedulable'}; "
                 f"the simulation shows {fp_m} missed deadline(s)."
                 + ("" if time_slice == 1 and cs_cost == 0 else " Time slices above 1 or switch cost can differ from the theory.")]
        st.markdown("<div class='panel'><h4>Theory against simulation</h4><ul class='insights'>"
                    + "".join(f"<li>{x}</li>" for x in lines) + "</ul></div>", unsafe_allow_html=True)
        w_lo, w_hi = st.slider("Zoom the timelines", 0, hyper, (0, min(hyper, 60)), key="rtos_window")
        for s, r in rt_runs.items():
            st.plotly_chart(gantt_figure(r, f"{s}: jobs of the periodic set", w_lo, w_hi, COLORS[s], jlabels), key=f"rtos_gantt_{s}")

        st.markdown("#### 4. Take it to a real RTOS")
        st.markdown("<div class='explain'>"
                    "<div><b>Same ideas</b>Tasks, a ready list, priorities, a tick, preemption, round-robin time slices and "
                    "context switches all exist in FreeRTOS exactly as simulated here.</div>"
                    "<div><b>Different details</b>FreeRTOS priority numbers run the other way (bigger is more urgent), "
                    "there is no built-in EDF, and switching and interrupts cost real, measurable time.</div>"
                    "<div><b>Your next step</b>Compile the template below for the FreeRTOS POSIX or Windows port, or a board, "
                    "log the printed lines, and compare them with the timeline above.</div></div>", unsafe_allow_html=True)
        c_code = freertos_c_template(ptasks)
        st.download_button("Download FreeRTOS C template (untested)", c_code, "freertos_periodic_demo.c", "text/plain")
        with st.expander("Preview the C template"):
            st.warning("This code is generated text. It has not been compiled or run, and timing printouts inside tasks "
                       "disturb the timing they measure. Treat it as a starting point.")
            st.code(c_code, language="c")

# ---- Data files (extension) ------------------------------------------------- #
with tab_data:
    st.markdown("<div class='callout'>The project blueprint defines clear files between the scheduler, the ML part and the "
                "dashboard. Everything here is generated from the live simulation, so each file can be reused, inspected "
                "or fed back in.</div>", unsafe_allow_html=True)
    cfg = {"source": workload_name, "seed": seed if source == "Generate" else None, "scenario": scenario_label,
           "interruptions_allowed": bool(preemptive), "switch_cost": int(cs_cost), "ml_variant": ml_variant,
           "risk_weight": float(risk_weight), "time_slice": int(time_slice), "schedulers": list(active)}
    d1, d2, d3 = st.columns(3)
    d1.download_button("workload.csv", workload.to_csv(index=False), "workload.csv", "text/csv")
    d2.download_button("trace.csv (all schedulers)", trace_csv(results), "trace.csv", "text/csv")
    d3.download_button("experiment.json", experiment_json(workload, results, cfg), "experiment.json", "application/json")
    if models:
        d4, d5, d6 = st.columns(3)
        d4.download_button("predictions.csv", predictions_csv(work), "predictions.csv", "text/csv")
        blob, meta = models_artifact(models)
        d5.download_button("models.joblib", blob, "models.joblib", "application/octet-stream")
        d6.download_button("model_meta.json", meta, "model_meta.json", "application/json")
        st.caption("predictions.csv can be edited and uploaded back under Advanced settings. "
                   "Models can be exported but not re-imported here, because loading an untrusted pickle file can run code.")
    st.markdown("#### Contract checks")
    st.dataframe(contract_checks(workload, work, results, active), hide_index=True)
    if pred_report is not None:
        st.markdown("#### Your uploaded predictions.csv")
        st.dataframe(pd.DataFrame({"what": list(pred_report), "count": list(pred_report.values())}), hide_index=True)
        st.caption("Tasks missing from the file get a risk of 0, so with the advisory tie-break they behave exactly like EDF.")
    with st.expander("The three ML-EDF formulas"):
        st.markdown(
            "- **Slack minus risk (original)**: `(deadline - now - guessed remaining time) - w x risk`. The risk can reorder tasks "
            "with very different deadlines.\n"
            "- **Risk-adjusted deadline**: `deadline - w x risk x guessed run time`. Steadier, but still lets risk beat deadlines.\n"
            "- **Advisory tie-break (blueprint design)**: compare deadlines first. Only when deadlines are equal does the higher risk win, "
            "then priority, arrival and id. With no predictions it is exactly EDF.")
