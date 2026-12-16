# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-16

The release that accompanies the paper.

### Added

- The paper's six experiments (`regime`, `inferred_context`, `screen`, `identification`,
  `policy_vs_mpc`, `two_coefficients`), each defined by one configuration file, with the protocol
  they share: coefficients and their evaluation sets, weather years, training and analysis
  settings.
- Training of soft actor-critic policies through lettuce-greenhouse-gym, and selection of each
  run's checkpoint on the validation years (`ccgrl train`, `ccgrl select`).
- Evaluation of policies and reference controllers into evaluation records (`ccgrl evaluate`):
  nominal, parameter-matched, scenario and estimated-parameter MPC; the online estimator of one or
  two coefficients; the four pre-training screens (`ccgrl screen`).
- The paper's numbers, learning curves, results tables, figures and decision latency from the
  records (`ccgrl numbers`, `ccgrl curves`, `ccgrl tables`, `ccgrl figures`, `ccgrl latency`), and
  the results they give under `results/`.
- Download and checked unpacking of the released dataset (`ccgrl data download`,
  `ccgrl data unpack`), and the KNMI weather fetcher with the paper's checksums
  (`ccgrl data fetch-weather`, `ccgrl data check`).
- Documentation of the experiments, of reproducing the paper, and of the design.

[Unreleased]: https://github.com/gsoykan/context-conditioned-greenhouse-rl/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/gsoykan/context-conditioned-greenhouse-rl/releases/tag/v1.0.0
