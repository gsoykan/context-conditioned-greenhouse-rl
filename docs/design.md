# Design notes

Short arguments for choices a reader of the source might otherwise wonder about. The code says what
it does; this says why.

## Records are the unit of every result

Every evaluated season becomes one record: what was evaluated, the season's metrics, and the build
that produced it. The results are computed from records and nothing else, so the released records
reproduce the results tables and figures without a trained policy or a simulator run. A record is
written as its own file during evaluation, so parallel workers never share one, and the files of an
experiment are packed into one sorted, gzip-compressed JSON Lines file whose bytes depend only on
its records. Records hold no paths: they identify weather by name and policies by run name, so a
record means the same on every machine.

## One file defines an experiment

An experiment's policies, regimes, evaluation sets, reference controllers and estimation settings
are read from its YAML file, and the protocol shared by all of them (coefficients, weather years,
training settings, analysis rules) from the protocol files. With a few documented defaults in the
code (the history length, the scenario MPC's number of scenarios, the 95 % level of the intervals),
the configuration describes everything that ran. Keys are checked strictly: a misspelt key, in
`--set` or in a `--config` file, is an error, not a silently ignored setting. Only the settings
passed on to the simulator (`training.env`) and to soft actor-critic (`training.algo_kwargs`) take
keys the packaged files lack; the simulator checks its settings when the configuration is resolved,
and soft actor-critic its arguments when training starts. The precedence is packaged files, then
`--config`, then `--set`, then flags, and `--print-config` shows the result.

## Runs are named by what they are

A run's name says its coefficient, regime, what the policy receives and its seed, so two experiments
that need the same policy name the same run, and it is trained once. Of the 330 runs the experiments
list, 230 are distinct. Evaluations are kept within their experiment: the identification experiment
evaluates its own blind and conditioned baselines on its own seasons rather than borrowing another
experiment's records, so every comparison is paired on identical seasons. The one exception is the
policy-versus-MPC comparison, which by design sets the MPC beside records of two other experiments.

## One checkpoint protocol

Each run saves ten copies during training and keeps the final model; the copy with the highest mean
return on seasons of the validation years is selected, recorded in `selection.json`, and the only
one the experiments evaluate. Validation years select checkpoints and set the screen's threshold
and the equivalence margin; test years report results and influence nothing. A single protocol leaves no way to evaluate the
wrong copy of a policy.

## A trained run refuses another specification

A run directory keeps the specification it was trained with. Training, selecting and evaluating
check it against the specification the configuration gives and refuse a mismatch, such as a short
test run evaluated as if it were a full one. Weather is named in the specification by source
(`knmi_344_2001`) and resolved through the data directory when the environment is built, so a
specification written on one machine is valid on another.

## Estimated controllers are settings, not names

An estimated policy is the conditioned policy given an estimate: the controller is `estimated`, and
the window and the sensor noise are settings in the record. Their label
(`estimated_w24_indoor_temp0.1`) is derived from the settings, so two settings cannot share a name
and a new window needs no new controller.

## The same inputs give the same files

Figures jitter their seed dots with a fixed seed and are written without a creation date; tables and
numbers are plain text; record packs are sorted and carry no timestamp. Running a command twice
gives identical files, so a change in a result is a change in its inputs.

## Downloads are checked before they are used

The package records the SHA-256 of each released archive, and `ccgrl data download` and `ccgrl data
unpack` unpack nothing whose checksum differs, nor any entry that would land outside its target
directory. A damaged download, an archive from another version of the dataset, or a tampered file
fails loudly instead of producing results that quietly differ from the paper's.
