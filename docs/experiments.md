# The experiments

The paper's six experiments (its Table 2), each defined by one file in
`src/ccgrl/configs/experiments/`. For each: what it trains, what it evaluates, the records it
writes, where its numbers land in `results/numbers_<role>.json`, and which table or figure it
feeds. Section numbers refer to the paper.

Shared terms:

- **Policies.** `blind` receives nothing about the coefficient, `conditioned` its true value,
  `history` its last twelve observations (six hours), `estimated` a conditioned policy given an
  online estimate instead of the true value (nothing is retrained).
- **Regimes.** `per_season`: the coefficient is drawn once per season and held; `per_step`: it is
  redrawn from the training values before every step.
- **Evaluation sets.** `in_distribution`: the twelve training values; `interpolation`: the eleven
  midpoints between them; `lower_tail` and `upper_tail`: four values below and four above the
  training range. A season is one value on one weather year.
- **Weather roles.** Training on 2001–2006, checkpoint selection on the `validation` years
  2007–2008, results on the `test` years 2009–2010. Every experiment is evaluated on the test
  years; the screen experiment also on the validation years, whose gaps set its threshold and the
  equivalence margin (each experiment's `roles`).
- **Seeds.** Ten training seeds, 100–109. Every difference is paired by training seed.
- **Estimation windows** count control steps of 30 minutes: `w24` is a 12 h window, `w12` six
  hours, `w48` a day. The noisy variants add Gaussian noise of 0.1 °C to the indoor temperature
  the estimator reads (`_indoor_temp0.1`).

A run shared between experiments is trained once (`docs/design.md`).

## Regime (`regime`, Section 4.1)

*Does conditioning raise return and profit, and does the regime matter?*

- **Trains** 80 runs: `blind` and `conditioned`, under both regimes, for the cover heat-transfer
  coefficient and the radiative heat load.
- **Evaluates** each policy under its own regime on the training values: under `per_season` each
  value on each weather year, under `per_step` twelve sequences of draws per weather year;
  24 seasons per run. The cover coefficient's `per_step` policies are also evaluated under
  `per_season` (the crossed-regime evaluation), and the records of its `per_season` policies also
  hold on which side the climate left each band (`band_sides`).
- **Records:** 2400, of which 480 crossed.
- **Numbers:** `regime.<coefficient>`: each policy's means, the conditioned-minus-blind gap per
  regime with its cost components, and the regime effect; `regime.heat_transfer_cover.crossed`;
  `band_direction`: the hours and depth below and above each band (Appendix E).
- **Outputs:** `figures/regime.pdf` (Section 4.1).

## Conditioned versus inferred context (`inferred_context`, Section 4.2)

*Can six hours of observations replace the coefficient, also beyond the training range?*

- **Trains** 30 runs: `blind`, `history` and `conditioned`, `per_season`, for the cover
  coefficient. The `blind` and `conditioned` runs are those of `regime`.
- **Evaluates** each policy on all four evaluation sets (31 values, 62 seasons per run), with the
  nominal, the parameter-matched and the scenario MPC as references on the same seasons.
- **Records:** 2046.
- **Numbers:** `inferred_context.<set>`: policies, references and the pairwise gaps;
  `inferred_context.profile`: every controller along the coefficient's values.
- **Outputs:** `tables/inferred_context.tex` and `figures/inferred_context.pdf` (Section 4.2).

## Screen evaluation (`screen`, Section 4.3, Appendix C)

*For which coefficients does conditioning raise return?*

- **Screens** all seven coefficients before training (`ccgrl screen`, `runs/screens.json`): profit
  sensitivity, control shift, controller-mismatch loss and decision regret, computed with the
  model on a ten-day window of the Bleiswijk 2014 weather. A coefficient is predicted to gain when
  its controller-mismatch loss is at least the threshold 0.05; the threshold was set on four
  coefficients (`threshold_set_on`), and the other three were screened before their policies were
  trained.
- **Trains** 140 runs: `blind` and `conditioned`, `per_season`, for each of the seven coefficients
  (the leakage coefficient with its benchmark nominal value).
- **Evaluates** each policy on the training values, on the validation and the test years: 24
  seasons per run and role.
- **Records:** 3360 (validation), 3360 (test).
- **Numbers:** `screen`: per coefficient the four screens, the realised gap, the prediction and
  whether it matched; Spearman correlations of each screen with the realised gap.
  `equivalence_margin` (validation): 5 % of the mean profit of the cover coefficient's blind
  policy, the margin of Section 3.8.
- **Outputs:** `figures/screen.pdf` (Section 4.3) and `tables/screens.tex` (Appendix C).

## Identification (`identification`, Section 4.4)

*Does an online estimate keep the gain that the true value gives?*

- **Trains** nothing new: the `per_season` `blind` and `conditioned` runs of both coefficients.
- **Evaluates** the `conditioned` policy with an online estimate in place of the true value, each
  with clean and with noisy measurements: for the cover coefficient with windows of 24 and 12 steps
  on all four evaluation sets, for the radiative heat load with windows of 48 and 24 steps on the
  training values. The `blind` and `conditioned` policies run on the same seasons.
- **Records:** 5160.
- **Numbers:** `identification.<coefficient>.<set>.<estimated controller>`: its means, the settled
  identification error, and its differences from the blind and the conditioned policy.
- **Outputs:** `tables/identification.tex` (Section 4.4).

## Policy versus MPC with an estimate (`policy_vs_mpc`, Section 4.5)

*Does a policy or a model-based controller make better use of an estimate?*

- **Trains** nothing.
- **Evaluates** the estimated-parameter MPC, which plans with the same online estimate of the cover
  coefficient that the estimated policy receives (window of 24 steps, noisy), on the training
  values and the values below and above the training range.
- **Records:** 40.
- **Numbers:** `policy_vs_mpc.<set>`: the estimated MPC beside the policies and references of
  `inferred_context` and the estimated policy of `identification` on the same seasons, the share
  of the true value's gain each keeps (`retention`), and MPC minus policy; `bands`: the climate-band
  outcomes of these controllers. Computing the block needs the records of all three experiments.
- **Outputs:** `tables/policy_vs_mpc.tex` (Section 4.5) and `tables/bands.tex` (Appendix E).
  The decision latency of Section 4.5 is `results/latency.json` (`ccgrl latency`).

## Two coefficients (`two_coefficients`, Section 4.6)

*Do the gains of two coefficients add, and does a joint estimate keep them?*

- **Trains** 40 runs, `per_season`, with the cover coefficient and the radiative heat load drawn
  together: a policy receiving neither, each one alone, and both.
- **Evaluates** every policy on every second training value of each coefficient (36 pairs, 72
  seasons per run); the policy receiving both also with their joint online estimate (windows of 48
  and 24 steps, each clean and noisy).
- **Records:** 5760.
- **Numbers:** `two_coefficients`: each policy's means, the contrasts between policies, and the
  interaction of the two coefficients' gains.
- **Outputs:** `tables/two_coefficients.tex` (Section 4.6).

## Methods figures and further outputs

- `figures/protocol.pdf` (Section 3.2): the two regimes and the evaluation sets, drawn from the
  protocol configuration.
- `figures/learning_curves.pdf` (Section 3.6): the validation return of every saved checkpoint,
  from `results/learning_curves.json` (`ccgrl curves`, which reads the runs' `selection.json`).
