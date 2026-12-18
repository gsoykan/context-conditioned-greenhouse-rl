# context-conditioned-greenhouse-rl

Code, configurations and results for the paper

> Gürkan Soykan, Önder Babur, Qingzhi Liu, Bedir Tekinerdogan.
> *Context-conditioned reinforcement learning for greenhouse climate control: When does
> conditioning on physical coefficients help?* Preprint,
> [arXiv:2612.26788](https://arxiv.org/abs/2612.26788).

Greenhouses differ in physical coefficients that stay nearly constant within a season, such as the
heat-transfer coefficient of the cover. The paper asks for which coefficients a reinforcement
learning policy gains from receiving the coefficient's value as part of its observation, whether
the gain depends on how the coefficient varies during training, and whether an online estimate can
supply the value. It studies this in simulation, with the van Henten lettuce greenhouse model of
[lettuce-greenhouse-gym](https://github.com/gsoykan/lettuce-greenhouse-gym), soft actor-critic
policies, and model predictive controllers as references.

This repository reproduces the paper's results tables and figures from the released evaluation
records, in minutes. Below that, the released policies can be re-evaluated into the records, and the
policies retrained from the same configurations and seeds; `docs/reproducing.md` says what has been
checked at each depth.

## Results in brief

Test years 2009–2010; differences in return and in profit (EUR m⁻² per season) between two
policies, mean ± half-width of the 95 % t-interval over ten training seeds, at the coefficient's
training values:

| Comparison | Return | Profit |
|---|---|---|
| Conditioned − blind, cover coefficient fixed within the season | +0.516 ± 0.138 | +0.472 ± 0.182 |
| Conditioned − blind, cover coefficient resampled at every step | +0.341 ± 0.084 | +0.013 ± 0.103 |
| Conditioned − blind, radiative heat load fixed within the season | +0.123 ± 0.078 | +0.142 ± 0.080 |
| History (six hours of observations) − blind, cover coefficient | −0.237 ± 0.185 | −0.076 ± 0.223 |
| Online estimate (12 h window, noisy sensor) − true value, cover coefficient | −0.0042 ± 0.0012 | −0.0014 ± 0.0003 |

A screen computed from the model, before training, ranked the two coefficients with a gain above
the other five. With its threshold set on four of the seven coefficients, its rule classified all
seven consistently with their outcomes, including the three it was applied to before their policies
were trained. All values are in `results/numbers_test.json`, which
`ccgrl numbers --role test` computes from the evaluation records; `results/tables/` and
`results/figures/` hold the paper's results tables and figures.

## Installation

Python 3.13 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/gsoykan/context-conditioned-greenhouse-rl
cd context-conditioned-greenhouse-rl
uv sync
```

`uv.lock` pins every dependency to the version the paper's runs used, among them
lettuce-greenhouse-gym 0.1.3, Stable-Baselines3 2.9.0, PyTorch 2.14.0 and CasADi 3.8.0. The
command `ccgrl` is then available as `uv run ccgrl`.

## Reproducing the paper

The released dataset ([10.4121/2b2a6761-2073-4593-a45b-c30995a74487](https://doi.org/10.4121/2b2a6761-2073-4593-a45b-c30995a74487),
CC BY 4.0) holds the evaluation records, the selected checkpoint of every trained policy, and the
weather. `ccgrl data download` fetches it, checks every archive against the checksums recorded in
this package, and unpacks it where the commands read by default.

**1. Numbers, tables and figures from the records** (a few minutes):

```bash
uv run ccgrl data download records
uv run ccgrl numbers --role test            # results/numbers_test.json
uv run ccgrl numbers --role validation      # results/numbers_validation.json
uv run ccgrl tables                         # results/tables/*.tex
uv run ccgrl figures                        # results/figures/*.pdf
```

The learning curves (`ccgrl curves`) are read from the trained runs, so they need the policies.

**2. Re-evaluation of the released policies** (minutes to hours per experiment):

```bash
uv run ccgrl data download policies weather
uv run ccgrl evaluate regime --role test --records-dir reevaluated --workers 6
```

One test season of each of the 230 released policies, re-evaluated this way, reproduced every
value of its released record. Writing the records elsewhere keeps the released ones under
`runs/records`, which `ccgrl evaluate` would otherwise replace.

**3. Retraining** (about 112 run-hours for the 230 policies):

```bash
uv run ccgrl data download weather          # or: ccgrl data fetch-weather, from KNMI
uv run ccgrl train regime --runs-dir retrained --workers 5
uv run ccgrl evaluate regime --role test --runs-dir retrained --records-dir retrained-records --workers 6
uv run ccgrl screen --workers 7             # the pre-training screens
```

`ccgrl train` trains every policy of an experiment and selects its checkpoint on the validation
years; `ccgrl list runs <experiment>` shows how far an experiment has got. `docs/reproducing.md`
gives the compute of each experiment, what has been checked to reproduce and how closely, and on
which platform.

## The experiments

| Experiment | Paper | Question |
|---|---|---|
| `regime` | Section 4.1 | Does conditioning raise return and profit, and does the regime matter? |
| `inferred_context` | Section 4.2 | Can six hours of observations replace the coefficient, also beyond the training range? |
| `screen` | Section 4.3 | For which coefficients does conditioning raise return? |
| `identification` | Section 4.4 | Does an online estimate keep the gain that the true value gives? |
| `policy_vs_mpc` | Section 4.5 | Does a policy or a model-based controller make better use of an estimate? |
| `two_coefficients` | Section 4.6 | Do the gains of two coefficients add, and does a joint estimate keep them? |

Each is defined by one configuration file, `src/ccgrl/configs/experiments/<name>.yaml`;
`docs/experiments.md` lists, for each, its policies, evaluations, records and outputs.
`ccgrl list experiments` prints the same list; `--print-config` prints the configuration that
`ccgrl train`, `ccgrl evaluate` or `ccgrl screen` would run with.

## Repository layout

```
src/ccgrl/
  configs/        protocol (coefficients, weather years, training, analysis), experiments, dataset
  protocol.py     the protocol configuration: coefficients, weather years, training, analysis
  context/        what a policy receives: coefficient providers and observation wrappers
  experiments/    one module per experiment: its runs and evaluations, read from its config
  training.py     train a run and select its checkpoint on the validation years
  evaluation.py   evaluate a policy or a reference controller on a set of seasons, into records
  controllers.py  nominal, parameter-matched, scenario and estimated-parameter MPC
  estimation.py   the online estimator of one or two coefficients
  screens.py      the four pre-training screens
  records.py      the evaluation record, the unit every result is computed from
  analysis/       statistics, the paper's numbers, decision latency
  reporting/      the paper's results tables and figures
  data.py         weather files and the released dataset
  cli.py          the ccgrl command
results/          the paper's numbers, tables and figures, as computed from the released records
docs/             experiments, reproduction, design notes
```

## Citing

Please cite the paper and, when you use the data or the trained policies, the dataset:

> Soykan, G., Babur, Ö., Liu, Q., Tekinerdogan, B. (2026). Context-conditioned reinforcement
> learning for greenhouse climate control: When does conditioning on physical coefficients help?
> arXiv:2612.26788. https://doi.org/10.48550/arXiv.2612.26788

> Soykan, G., Babur, Ö., Liu, Q., Tekinerdogan, B. (2026). Data and Model Checkpoints from:
> Context-conditioned reinforcement learning for greenhouse climate control: When does
> conditioning on physical coefficients help? 4TU.ResearchData.
> https://doi.org/10.4121/2b2a6761-2073-4593-a45b-c30995a74487

`CITATION.cff` holds both in machine-readable form.

## Development

```bash
uv run pytest
uv run ruff check src/ tests/ && uv run ruff format --check src/ tests/
uv run mypy
```

## Licence

The code is under Apache-2.0 (`LICENSE`, `NOTICE`). The released dataset is under CC BY 4.0; its
weather data are KNMI observations, also under CC BY 4.0.
