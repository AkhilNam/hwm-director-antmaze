
### umaze_hgoal_high — replan every 1 step(s) — 3 seeds × 25-step subgoals, layout train
| Metric | Director | HWM |
|---|---|---|
| Success rate | 73±4% | 64±5% |
| Path efficiency (median) | 1.29±0.00 | 1.29±0.00 |
| Subgoal validity (in data support) | 100±0% | 99±0% |
| Subgoal reached within K | 48±5% | 68±4% |
| Near-goal handoff share | 19±2% | 19±1% |
| ms per high-level decision | 0.26±0.03 | 0.73±0.18 |
| OOD success, low-coverage starts | 61±21% | 56±16% |
| OOD success, mid-coverage starts | 72±8% | 67±14% |
| OOD success, high-coverage starts | 83±14% | 83±14% |
| Prediction error, median, 1 high steps ahead (m) | 0.48±0.00 | 0.32±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.24±0.02 | 0.59±0.01 |
| Prediction error, median, 8 high steps ahead (m) | 1.55±0.05 | 0.75±0.02 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 55±0% / 72±0% / 87±0% | (shared) |

### umaze_hgoal_high — replan every 25 step(s) — 3 seeds × 25-step subgoals, layout train
| Metric | Director | HWM |
|---|---|---|
| Success rate | 66±4% | 71±1% |
| Path efficiency (median) | 1.30±0.00 | 1.30±0.00 |
| Subgoal validity (in data support) | 100±0% | 100±0% |
| Subgoal reached within K | 61±1% | 79±5% |
| Near-goal handoff share | 19±2% | 17±1% |
| ms per high-level decision | 0.45±0.06 | 1.22±0.17 |
| OOD success, low-coverage starts | 50±14% | 56±16% |
| OOD success, mid-coverage starts | 56±8% | 72±8% |
| OOD success, high-coverage starts | 78±21% | 83±0% |
| Prediction error, median, 1 high steps ahead (m) | 0.48±0.00 | 0.32±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.25±0.00 | 0.59±0.01 |
| Prediction error, median, 8 high steps ahead (m) | 1.53±0.06 | 0.75±0.02 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 55±0% / 72±0% / 87±0% | (shared) |

### medium_g995_high — replan every 1 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 53±4% | 34±3% |
| Path efficiency (median) | 2.15±0.02 | 2.31±0.06 |
| Subgoal validity (in data support) | 97±0% | 84±2% |
| Subgoal reached within K | 11±4% | 40±1% |
| Near-goal handoff share | 4±1% | 2±0% |
| ms per high-level decision | 0.32±0.04 | 0.84±0.14 |
| OOD success, low-coverage starts | 51±3% | 40±20% |
| OOD success, mid-coverage starts | 65±4% | 57±8% |
| OOD success, high-coverage starts | 72±8% | 44±0% |
| Prediction error, median, 1 high steps ahead (m) | 0.44±0.00 | 0.36±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.08±0.00 | 0.84±0.02 |
| Prediction error, median, 8 high steps ahead (m) | 1.67±0.00 | 1.38±0.05 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 40±0% / 64±0% / 84±0% | (shared) |

### medium_g995_high — replan every 25 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 47±2% | 26±7% |
| Path efficiency (median) | 2.34±0.03 | 2.36±0.01 |
| Subgoal validity (in data support) | 96±1% | 85±2% |
| Subgoal reached within K | 28±2% | 51±2% |
| Near-goal handoff share | 4±0% | 2±0% |
| ms per high-level decision | 0.47±0.09 | 1.32±0.29 |
| OOD success, low-coverage starts | 59±5% | 27±6% |
| OOD success, mid-coverage starts | 75±11% | 48±4% |
| OOD success, high-coverage starts | 67±5% | 41±9% |
| Prediction error, median, 1 high steps ahead (m) | 0.44±0.00 | 0.36±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.07±0.02 | 0.84±0.02 |
| Prediction error, median, 8 high steps ahead (m) | 1.64±0.04 | 1.38±0.05 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 40±0% / 64±1% / 84±0% | (shared) |

### large_g995_high — replan every 1 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 39±5% | 16±3% |
| Path efficiency (median) | 1.41±0.04 | 1.64±0.09 |
| Subgoal validity (in data support) | 92±1% | 74±2% |
| Subgoal reached within K | 17±3% | 32±2% |
| Near-goal handoff share | 12±1% | 6±1% |
| ms per high-level decision | 0.36±0.06 | 0.98±0.07 |
| OOD success, low-coverage starts | 36±6% | 16±5% |
| OOD success, mid-coverage starts | 41±4% | 33±10% |
| OOD success, high-coverage starts | 38±3% | 32±6% |
| Prediction error, median, 1 high steps ahead (m) | 0.60±0.00 | 0.49±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.55±0.02 | 1.08±0.03 |
| Prediction error, median, 8 high steps ahead (m) | 2.42±0.01 | 1.62±0.06 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 36±0% / 56±0% / 79±0% | (shared) |

### large_g995_high — replan every 25 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 18±5% | 11±2% |
| Path efficiency (median) | 1.60±0.09 | 1.65±0.01 |
| Subgoal validity (in data support) | 92±1% | 79±4% |
| Subgoal reached within K | 30±4% | 53±1% |
| Near-goal handoff share | 6±1% | 2±0% |
| ms per high-level decision | 0.44±0.07 | 1.22±0.23 |
| OOD success, low-coverage starts | 25±11% | 15±4% |
| OOD success, mid-coverage starts | 38±7% | 28±4% |
| OOD success, high-coverage starts | 34±5% | 32±8% |
| Prediction error, median, 1 high steps ahead (m) | 0.60±0.00 | 0.49±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.55±0.02 | 1.08±0.03 |
| Prediction error, median, 8 high steps ahead (m) | 2.42±0.01 | 1.62±0.06 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 36±0% / 56±0% / 79±0% | (shared) |

### medium_hgoal_high — replan every 1 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 48±2% | 33±4% |
| Path efficiency (median) | 2.14±0.01 | 2.29±0.05 |
| Subgoal validity (in data support) | 96±1% | 84±3% |
| Subgoal reached within K | 10±1% | 42±5% |
| Near-goal handoff share | 5±1% | 3±1% |
| ms per high-level decision | 0.34±0.01 | 0.88±0.03 |
| OOD success, low-coverage starts | 51±6% | 33±5% |
| OOD success, mid-coverage starts | 60±10% | 51±10% |
| OOD success, high-coverage starts | 54±14% | 42±9% |
| Prediction error, median, 1 high steps ahead (m) | 0.54±0.00 | 0.37±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.28±0.00 | 0.86±0.06 |
| Prediction error, median, 8 high steps ahead (m) | 1.94±0.00 | 1.41±0.02 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 44±0% / 68±0% / 87±0% | (shared) |

### medium_hgoal_high — replan every 25 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 47±4% | 22±2% |
| Path efficiency (median) | 2.35±0.03 | 2.38±0.07 |
| Subgoal validity (in data support) | 96±2% | 83±2% |
| Subgoal reached within K | 26±3% | 54±3% |
| Near-goal handoff share | 4±1% | 2±0% |
| ms per high-level decision | 0.40±0.03 | 1.18±0.02 |
| OOD success, low-coverage starts | 56±3% | 32±5% |
| OOD success, mid-coverage starts | 62±0% | 41±6% |
| OOD success, high-coverage starts | 67±9% | 31±8% |
| Prediction error, median, 1 high steps ahead (m) | 0.54±0.00 | 0.37±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.28±0.00 | 0.86±0.06 |
| Prediction error, median, 8 high steps ahead (m) | 1.94±0.00 | 1.41±0.02 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 44±0% / 68±0% / 87±0% | (shared) |

### large_hgoal_high — replan every 1 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 17±4% | 10±1% |
| Path efficiency (median) | 1.36±0.04 | 1.63±0.06 |
| Subgoal validity (in data support) | 95±0% | 84±3% |
| Subgoal reached within K | 26±9% | 51±2% |
| Near-goal handoff share | 6±1% | 3±1% |
| ms per high-level decision | 0.38±0.03 | 1.01±0.08 |
| OOD success, low-coverage starts | 43±5% | 22±5% |
| OOD success, mid-coverage starts | 39±4% | 28±4% |
| OOD success, high-coverage starts | 44±4% | 31±2% |
| Prediction error, median, 1 high steps ahead (m) | 0.54±0.00 | 0.49±0.02 |
| Prediction error, median, 4 high steps ahead (m) | 1.18±0.00 | 1.05±0.03 |
| Prediction error, median, 8 high steps ahead (m) | 1.86±0.00 | 1.55±0.09 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 35±0% / 58±0% / 81±0% | (shared) |

### large_hgoal_high — replan every 25 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 11±2% | 10±2% |
| Path efficiency (median) | 1.59±0.18 | 1.55±0.06 |
| Subgoal validity (in data support) | 93±1% | 78±5% |
| Subgoal reached within K | 32±12% | 53±8% |
| Near-goal handoff share | 4±1% | 2±1% |
| ms per high-level decision | 0.42±0.04 | 1.08±0.04 |
| OOD success, low-coverage starts | 27±5% | 16±1% |
| OOD success, mid-coverage starts | 36±5% | 19±4% |
| OOD success, high-coverage starts | 30±9% | 19±1% |
| Prediction error, median, 1 high steps ahead (m) | 0.54±0.00 | 0.49±0.02 |
| Prediction error, median, 4 high steps ahead (m) | 1.19±0.02 | 1.05±0.03 |
| Prediction error, median, 8 high steps ahead (m) | 1.86±0.00 | 1.55±0.09 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 35±0% / 58±0% / 81±1% | (shared) |

### medium_disp_high — replan every 1 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 46±0% | 27±3% |
| Path efficiency (median) | 2.14±0.02 | 2.24±0.04 |
| Subgoal validity (in data support) | 97±1% | 84±1% |
| Subgoal reached within K | 9±1% | 48±2% |
| Near-goal handoff share | 4±1% | 2±0% |
| ms per high-level decision | 0.43±0.09 | 1.12±0.17 |
| OOD success, low-coverage starts | 49±5% | 30±8% |
| OOD success, mid-coverage starts | 60±10% | 46±10% |
| OOD success, high-coverage starts | 62±6% | 54±11% |
| Prediction error, median, 1 high steps ahead (m) | 0.54±0.00 | 0.28±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.28±0.00 | 0.64±0.05 |
| Prediction error, median, 8 high steps ahead (m) | 1.94±0.00 | 0.99±0.09 |
| High-level parameters | 0.55M | 1.69M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 44±0% / 68±0% / 87±0% | (shared) |

### medium_disp_high — replan every 25 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 45±6% | 23±5% |
| Path efficiency (median) | 2.34±0.03 | 2.43±0.01 |
| Subgoal validity (in data support) | 96±2% | 83±1% |
| Subgoal reached within K | 28±0% | 56±2% |
| Near-goal handoff share | 4±1% | 2±0% |
| ms per high-level decision | 0.47±0.05 | 1.20±0.12 |
| OOD success, low-coverage starts | 52±3% | 40±7% |
| OOD success, mid-coverage starts | 60±2% | 49±6% |
| OOD success, high-coverage starts | 63±10% | 32±11% |
| Prediction error, median, 1 high steps ahead (m) | 0.54±0.00 | 0.28±0.01 |
| Prediction error, median, 4 high steps ahead (m) | 1.27±0.01 | 0.64±0.05 |
| Prediction error, median, 8 high steps ahead (m) | 1.94±0.00 | 0.99±0.09 |
| High-level parameters | 0.55M | 1.69M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 44±0% / 68±0% / 87±0% | (shared) |
