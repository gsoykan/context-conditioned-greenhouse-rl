# Reproducing the paper

What this repository reproduces, how exactly, on which platform, and at what cost. The commands are
in the README; `docs/experiments.md` describes each experiment.

## What has been checked

Every check ran on macOS (arm64, Apple silicon) in the locked environment of `uv.lock`, with the
released dataset unpacked into a fresh directory.

- **Numbers.** `ccgrl numbers` on the released records gives every value the paper reports to the
  last digit, and `ccgrl curves` gives its learning curves from the released runs.
- **Tables.** `ccgrl tables` writes the paper's results tables line for line; only the LaTeX labels
  and a header comment differ.
- **Figures.** `ccgrl figures` draws the paper's figures. The regime figure jitters its seed dots
  with a fixed seed, so it is the same on every run; the paper's printed figure differs from it only
  in where the dots sit across their strip.
- **Screens.** `ccgrl screen` gives the paper's screen values exactly.
- **Re-evaluation.** One test season of each of the 230 released policies, re-evaluated from the
  released archive, reproduced every value of its released record. The test records of the regime
  experiment were themselves written by `ccgrl evaluate` from these policies. Sampled seasons of
  every reference controller (nominal, parameter-matched, scenario and estimated-parameter MPC)
  reproduced every value of their released records.
- **Retraining.** One run retrained from scratch (the conditioned per-season policy of the cover
  coefficient, seed 100) wrote a `selection.json` identical to the original: the same validation
  score for each of the eleven saved copies, and the same selected copy.

## Platform and determinism

On the same platform and environment, training and evaluation are deterministic: the seeds fix
the policy's initialisation, the exploration noise, the coefficient draws and the measurement
noise. The paper's runs were trained and evaluated on macOS on Apple silicon (arm64), Python 3.13.9.

Other platforms have not been checked. On another CPU architecture or linear-algebra library,
floating-point results can differ in the last digits, and such differences can grow over a season
of closed-loop control and, more so, over training. Re-evaluation and retraining there should
agree with the paper's statistics within their intervals, not to the digit.

The decision times of Section 4.5 depend on the machine. `results/latency.json` holds the paper's
measurement (Apple M2 Max, one PyTorch thread); `ccgrl latency` measures them on yours and needs
the policies and the weather.

## Compute

Measured on an Apple M2 Max (12 CPU cores). A worker is one process; `--threads` (default 2) sets
its PyTorch threads.

**Training.** A run takes about 15 minutes alone and took a median of 26 minutes with five on the
machine at once. The 230 runs took 112 run-hours in all.

| Experiment | Runs | Of them not trained by an earlier experiment | Run-hours of those |
|---|---|---|---|
| `regime` | 80 | 80 | 35.5 |
| `inferred_context` | 30 | 10 | 11.4 |
| `screen` | 140 | 100 | 49.2 |
| `identification` | 40 | 0 | 0 |
| `policy_vs_mpc` | 0 | 0 | 0 |
| `two_coefficients` | 40 | 40 | 16.3 |

`ccgrl train` leaves a run whose model exists untouched, so an experiment trained after another
reuses their shared runs.

**Evaluation.** A season of a policy takes under a second, of the nominal, parameter-matched or
estimated-parameter MPC about a minute, of the scenario MPC about five and a half minutes. On the
weather years each experiment is evaluated on:

| Experiment | Seasons | Worker-hours |
|---|---|---|
| `regime` | 2400 | 0.5 |
| `inferred_context` | 2046 | 8 (most of it the MPC references) |
| `screen` | 6720 | 1.5 |
| `identification` | 5160 | 1 |
| `policy_vs_mpc` | 40 | 0.7 |
| `two_coefficients` | 5760 | 1.3 |

`ccgrl screen` takes under a minute with seven workers.

## Practical notes

- **Resuming.** `ccgrl evaluate` writes one JSON file per season under
  `<records-dir>/<experiment>.<role>/` and skips seasons already written, so an interrupted
  evaluation resumes where it stopped; it then packs them into
  `<records-dir>/<experiment>.<role>.jsonl.gz`, replacing a pack of that name.
- **Retraining.** A released run directory holds only the selected checkpoint, and `ccgrl train`
  retrains a run whose directory has no final model, so train into a directory of its own
  (`--runs-dir`), not into the released policies.
- **Weather.** `ccgrl data fetch-weather` downloads the years from KNMI, converts them as the paper
  did, and checks them against the paper's checksums. KNMI occasionally revises archived
  observations; a year reported as `differs` was fetched correctly but no longer equals the paper's
  file, which the released weather archive holds.
