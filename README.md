# ML-Enhanced Real-Time Task Scheduler

A Streamlit app that simulates a single-CPU real-time system and compares three scheduling policies on identical workloads. It is a Python simulator inspired by RTOS concepts. It is **not** a scheduler running inside FreeRTOS, Zephyr or any physical RTOS.

| Policy | Rule |
| ------ | ---- |
| **FIFO** | Earliest arrival first. Key: `(arrival, task_id)` |
| **EDF** | Earliest absolute deadline first. Key: `(deadline, priority, arrival, task_id)`. Never reads ML predictions |
| **ML-EDF** | Ranks tasks by a score built from ML predictions; ties fall back to the EDF key |

## Files

```
app.py            # simulator, Min-Heap, ML models, metrics, checks, dashboard
requirements.txt  # dependencies
README.md         # this file
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Put the three files in the root of your GitHub repository.
2. At [share.streamlit.io](https://share.streamlit.io) choose **Create app**, select the repo and branch.
3. Set **Main file path** to `app.py` and deploy.

No model files or data are needed. Models train on synthetic workloads at start-up and are cached.

## Using the app

1. **Pick a scenario** in the sidebar (Relaxed, Busy or Overloaded) and a number of tasks.
2. **Read the Results tab.** Three scorecards show how many tasks each scheduler finished on time. The coloured squares show every task: green finished on time, red (striped) finished late.
3. **Open Timeline** to see who ran when, **Tasks** for the exact table, **Machine learning** for what the AI part guesses, and **Is it luck?** to repeat the comparison on many task sets.

Everything technical (CSV upload, seed, switching cost, ML-EDF formula and weight, training size) sits under **Advanced settings**.

### Look and feel

The interface uses custom CSS and the Manrope font (loaded from Google Fonts, with a system-font fallback). It is designed for Streamlit's **Light** theme and forces light colours for its own panels. To make the default widgets match the navy palette exactly, you can optionally add a `.streamlit/config.toml` file:

```toml
[theme]
base = "light"
primaryColor = "#14213D"
backgroundColor = "#F5F7FB"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#14213D"
font = "sans serif"
```

This file is optional; the app works without it and the project stays three files.

## What is implemented

- **Workloads**: reproducible generator (seed), difficulty presets (Light, Moderate, Overloaded, Custom), CSV upload with validation, workload download. Task fields: `task_id, arrival_time, execution_time, deadline, priority, task_type, input_size`.
- **Simulator**: virtual clock, custom binary **Min-Heap** ready queue, preemptive and non-preemptive modes, configurable context-switch cost, explicit IDLE / RUN / CONTEXT_SWITCH trace.
- **Metrics**: waiting, turnaround, response, tardiness, deadline misses and rate, CPU utilization, throughput, context switches, preemptions, idle time, total simulation time.
- **Integrity checks** run on every simulation (Checks tab): no overlapping or gapped trace, no run before arrival, RUN time equals actual execution time, completion and deadline flags consistent, total time adds up, workload unchanged by the simulation, and all schedulers received the same workload (hash shown as Workload ID).
- **ML**: Random Forest regression (execution time) and classification (deadline-miss probability), held-out evaluation split by workload, prediction sanitising, graceful fallback if models fail (ML-EDF is disabled, FIFO and EDF still run).
- **Experiments**: sizes x difficulty levels x seeds, mean and standard deviation, ML-EDF vs EDF per-workload win/tie/loss counts, CSV and JSON export.
- **Self-tests**: a Checks-tab button runs 18 hand-computed scenarios (heap, FIFO, EDF, idle, context switches, tie-breaking, CSV validation and more).

## ML-EDF formulas (selectable in the sidebar)

With `D` deadline, `t` current time, `C` predicted execution time, `C_rem` predicted remaining time, `P` predicted miss probability, `w` risk weight. Smaller score runs first.

- **Slack - risk (original)**: `(D - t - C_rem) - w * P`
- **Risk-adjusted deadline**: `D - w * P * C`. Equals EDF when `w = 0`.

The original formula is Least-Laxity-like: as the running task executes, its predicted remaining time falls and its score worsens, so waiting tasks keep overtaking it. In preemptive mode this can multiply preemptions, and a nonzero context-switch cost makes the damage visible. The second formula has a key that does not change while a task runs.

## Conventions

| Item | Definition |
| ---- | ---------- |
| Deadline miss | completion_time > deadline (finishing exactly at the deadline is on time) |
| Turnaround | completion - arrival |
| Waiting | turnaround - actual execution time |
| Response | first start - arrival |
| Tardiness | max(0, completion - deadline) |
| CPU utilization | RUN time / (end of simulation - earliest arrival). Idle and context-switch time are reported separately |
| Throughput | completed tasks / (end of simulation - earliest arrival) |
| Context switch | dispatching a task different from the last one that ran. The first dispatch and a dispatch after idle are free |
| Preemption | a context switch away from an unfinished task |

Actual `execution_time` is always used to run a task. Predictions only influence the ML-EDF ranking.

## ML methodology

- Training data: synthetic workloads with seeds different from the workload being scheduled.
- Regressor features: `input_size, type_code, priority`. The actual execution time is never an input.
- Classifier features: the above plus `rel_deadline` and `local_load`. Labels come from simulating **EDF**, so it estimates risk under EDF, not under ML-EDF.
- The train/test split is by workload so tasks sharing a congested queue never straddle the split.
- Reported: MAE, RMSE, R2; accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, confusion matrix. Accuracy measures the 0.5 threshold; the Brier score reflects probability quality.
- Because the data is synthetic, the scores show how well the models learned this generator. They do not establish real-world execution-time prediction accuracy.

## Known limitations

- Synthetic workloads, one CPU, integer time units.
- Task types are labels. IO tasks do not block and PERIODIC tasks do not re-release.
- Prediction overhead is not modelled.
- ML-EDF can do worse than EDF. Check the Experiments tab rather than a single workload.
- Models are retrained at start-up; they are not saved to disk or loaded from a `models/` folder.
- The three-file layout does not include a separate pytest suite. The built-in self-tests cover the main behaviours but are not a substitute for one.

## Possible extensions

Least Laxity First and Rate Monotonic baselines, true periodic release, blocking I/O, saved model artifacts, a pytest suite split across modules, and a separate hardware demonstration on a microcontroller RTOS with measured timings.

## Extended version (app_plus.py)

`app_plus.py` is `app.py` plus the items below. `app.py` itself is unchanged, so you can keep both. Run the extended one with `streamlit run app_plus.py` (on Streamlit Community Cloud set the main file path to `app_plus.py`).

| Addition | Where | Blueprint item it closes |
| -------- | ----- | ------------------------ |
| Circular FIFO queue used by the FIFO scheduler | Simulator | Section 5.3 circular FIFO |
| Advisory tie-break ML-EDF (deadline first, risk only breaks ties, falls back to EDF with no predictions) | Advanced settings, "How ML-EDF ranks tasks" | Section 10 ML-assisted EDF |
| FreeRTOS-style scheduler (fixed priorities, round-robin time slices, cooperative mode) | Sidebar toggle "Also run a FreeRTOS-style scheduler" | RTOS positioning |
| RTOS lab: periodic task sets, utilization, Liu and Layland bound, exact response-time analysis, theory against simulation, FreeRTOS C template | RTOS lab tab | Sections 13 and 18 |
| Blueprint T1 to T3 demo workload | Advanced settings, task source | Section 14 deterministic test |
| `trace.csv`, `predictions.csv`, `experiment.json`, `models.joblib` exports; `predictions.csv` upload with safe fallback; contract checks | Data files tab | Section 8 data contracts |
| Box plots of waiting, response, turnaround and lateness | Results, "Spread of waiting and lateness" | Section 12 metrics page |
| 15 extra self-tests (33 in total) | Verify and learn, "Run self-tests" | Section 14 testing |

### What is still not in the Python app

The blueprint's C11 scheduler core, CMake and Unity tests, sanitizer runs, a pytest suite, and the multi-folder repository layout are not part of this project. The FreeRTOS C file generated in the RTOS lab is an untested template: it has not been compiled or run.

