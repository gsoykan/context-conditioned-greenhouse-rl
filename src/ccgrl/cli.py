"""The ``ccgrl`` command: train, select and evaluate the paper's experiments, compute its numbers,
tables and figures, and get the released dataset or the weather.

    ccgrl list experiments
    ccgrl list runs regime
    ccgrl data download
    ccgrl data fetch-weather
    ccgrl train regime --workers 6
    ccgrl evaluate regime --role test --workers 6
    ccgrl screen --workers 7
    ccgrl numbers --role test
    ccgrl curves
    ccgrl tables
    ccgrl figures
    ccgrl latency

An experiment's configuration is resolved with the precedence: packaged files < ``--config FILE``
< ``--set key=value`` < flags (``--seeds``). ``--print-config`` prints the result and exits.
"""

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import yaml

from . import experiments
from .analysis import learning_curves, numbers
from .analysis.latency import measure
from .data import (
    ARCHIVES,
    DATA_ENV,
    RUNS_ROOT,
    Archive,
    check_weather,
    data_dir,
    download,
    fetch_weather,
    unpack,
)
from .evaluation import Evaluation, evaluate, pack_records
from .protocol import EVALUATION_ROLES, EvaluationRole
from .reporting import write_figures, write_tables
from .training import SELECTION_FILE, PolicyRun, select, train

RUNS_DIR = Path("runs") / "policies"
RECORDS_DIR = Path("runs") / "records"
SCREENS_FILE = Path("runs") / "screens.json"
RESULTS_DIR = Path("results")
CURVES_FILE = "learning_curves.json"
LATENCY_FILE = "latency.json"


def numbers_file(results_dir: Path, role: EvaluationRole) -> Path:
    return results_dir / f"numbers_{role}.json"


# --- workers: module-level so that spawned processes can import them ------------------------------


def _set_threads(threads: int) -> None:
    import torch

    torch.set_num_threads(threads)


def _train_and_select(
    resolved: Mapping[str, Any], run: PolicyRun, runs_dir: str, threads: int
) -> str:
    training = experiments.training_of(resolved)
    run_dir = train(run, runs_dir, training, threads=threads)
    if (run_dir / SELECTION_FILE).exists():
        return f"{run.name}: trained earlier"
    _set_threads(threads)
    return f"{run.name}: selected {select(run, runs_dir, training)}"


def _select(resolved: Mapping[str, Any], run: PolicyRun, runs_dir: str, threads: int) -> str:
    _set_threads(threads)
    return f"{run.name}: selected {select(run, runs_dir, experiments.training_of(resolved))}"


def _evaluate(
    resolved: Mapping[str, Any],
    evaluation: Evaluation,
    experiment: str,
    role: EvaluationRole,
    runs_dir: str,
    records_dir: str,
    threads: int,
) -> str:
    _set_threads(threads)
    n = evaluate(
        evaluation,
        experiment=experiment,
        role=role,
        runs_dir=runs_dir,
        records_root=records_dir,
        training=experiments.training_of(resolved),
    )
    return f"{evaluation.label}: {n} seasons"


def _screen(resolved: Mapping[str, Any], case: tuple[str, str | None]) -> dict[str, Any]:
    from dataclasses import asdict

    from .screens import representative_states, screen

    settings = experiments.screen_experiment(resolved).settings
    return asdict(screen(case[0], settings, representative_states(settings), case[1]))


def _run_all(jobs: Sequence[tuple[Callable[..., str], tuple[Any, ...]]], workers: int) -> int:
    """Run every job, ``workers`` at a time in fresh processes (one in-process when 1); prints each
    result as it arrives and returns the number of failures."""
    failures = 0
    if workers == 1:
        for fn, args in jobs:
            print(fn(*args), flush=True)
        return failures
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures: dict[Future[str], str] = {
            pool.submit(fn, *args): str(args[1]) for fn, args in jobs
        }
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception as exc:  # report every failed job, keep the others running
                failures += 1
                print(f"FAILED {futures[future]}: {exc!r}", file=sys.stderr, flush=True)
    return failures


# --- commands --------------------------------------------------------------------------------------


def _resolved(args: argparse.Namespace) -> dict[str, Any]:
    overrides = list(args.set)
    if args.seeds:
        overrides.append(f"training.seeds=[{', '.join(str(s) for s in args.seeds)}]")
    return experiments.resolve_config(args.experiment, args.config, overrides)


def _print_config(resolved: Mapping[str, Any]) -> None:
    print(yaml.safe_dump(dict(resolved), sort_keys=False), end="")


def cmd_list(args: argparse.Namespace) -> int:
    if args.what == "experiments":
        for name in experiments.names():
            e = experiments.get(name)
            print(f"{name:<20} {e.question}")
        return 0
    if args.experiment is None:
        print("ccgrl list runs needs an experiment", file=sys.stderr)
        return 2
    e = experiments.build(args.experiment, _resolved(args))
    for run in e.runs():
        run_dir = Path(args.runs_dir) / run.name
        state = (
            "selected"
            if (run_dir / SELECTION_FILE).exists()
            else "trained"
            if (run_dir / "model.zip").exists()
            else "-"
        )
        print(f"{run.name:<60} {state}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    resolved = _resolved(args)
    if args.print_config:
        _print_config(resolved)
        return 0
    e = experiments.build(args.experiment, resolved)
    jobs = [
        (_train_and_select, (resolved, run, str(args.runs_dir), args.threads)) for run in e.runs()
    ]
    return 1 if _run_all(jobs, args.workers) else 0


def cmd_select(args: argparse.Namespace) -> int:
    resolved = _resolved(args)
    e = experiments.build(args.experiment, resolved)
    jobs = [(_select, (resolved, run, str(args.runs_dir), args.threads)) for run in e.runs()]
    return 1 if _run_all(jobs, args.workers) else 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    resolved = _resolved(args)
    if args.print_config:
        _print_config(resolved)
        return 0
    e = experiments.build(args.experiment, resolved)
    if args.role not in e.roles:
        years = " and ".join(e.roles)
        print(f"{e.name} is evaluated on the {years} years only (its `roles`)", file=sys.stderr)
        return 2
    jobs = [
        (
            _evaluate,
            (
                resolved,
                evaluation,
                e.name,
                args.role,
                str(args.runs_dir),
                str(args.records_dir),
                args.threads,
            ),
        )
        for evaluation in e.evaluations(args.role)
    ]
    failures = _run_all(jobs, args.workers)
    if failures:
        return 1
    path = pack_records(args.records_dir, e.name, args.role)
    print(f"records: {path}")
    return 0


def cmd_screen(args: argparse.Namespace) -> int:
    resolved = experiments.resolve_config("screen", args.config, list(args.set))
    if args.print_config:
        _print_config(resolved)
        return 0
    from .screens import predicts_gain

    e = experiments.screen_experiment(resolved)
    results: list[dict[str, Any]] = []
    if args.workers == 1:
        for case in e.cases:
            results.append(_screen(resolved, case))
            print(f"{case[0]}: screened", flush=True)
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(_screen, [resolved] * len(e.cases), e.cases))
    settings = resolved["experiment"]["screens"]
    for r in results:
        r["predicted"] = predicts_gain(r["mismatch_loss"], float(settings["threshold"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"settings": settings, "results": results}, indent=2) + "\n"
    args.output.write_text(text)
    print(f"screens: {args.output}")
    return 0


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {path}")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"{path} is missing; see `ccgrl --help` for the command that writes it")
    return dict(json.loads(path.read_text()))


def cmd_numbers(args: argparse.Namespace) -> int:
    screens = None
    if args.screens.exists():
        screens = json.loads(args.screens.read_text())["results"]
    else:
        print(f"{args.screens} is missing: the screen block is left out", file=sys.stderr)
    result = numbers(args.records_dir, args.role, screens=screens)
    _write_json(args.output or numbers_file(args.results_dir, args.role), result)
    return 0


def cmd_curves(args: argparse.Namespace) -> int:
    result = learning_curves(args.runs_dir, args.coefficient)
    _write_json(args.output or args.results_dir / CURVES_FILE, result)
    return 0


def cmd_tables(args: argparse.Namespace) -> int:
    test = _read_json(numbers_file(args.results_dir, "test"))
    validation = _read_json(numbers_file(args.results_dir, "validation"))
    for path in write_tables(test, validation, args.output_dir or args.results_dir / "tables"):
        print(f"wrote {path}")
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    test = _read_json(numbers_file(args.results_dir, "test"))
    curves_path = args.results_dir / CURVES_FILE
    curves = _read_json(curves_path) if curves_path.exists() else None
    if curves is None:
        print(f"{curves_path} is missing: the learning curves are left out", file=sys.stderr)
    for path in write_figures(test, curves, args.output_dir or args.results_dir / "figures"):
        print(f"wrote {path}")
    return 0


def cmd_latency(args: argparse.Namespace) -> int:
    result = measure(args.runs_dir, steps=args.steps)
    _write_json(args.output or args.results_dir / LATENCY_FILE, result)
    return 0


def _download(requested: Sequence[str], to: Path, runs_root: Path) -> list[Archive]:
    unknown = [a for a in requested if a not in ARCHIVES]
    if unknown:
        raise ValueError(f"unknown archives {unknown}; choose from {list(ARCHIVES)}")
    return download(
        [a for a in ARCHIVES if a in requested] or ARCHIVES, to=to, runs_root=runs_root
    )


def cmd_data(args: argparse.Namespace) -> int:
    if args.action in ("download", "unpack"):
        try:
            archives = (
                _download(args.archives, args.to, args.runs_root)
                if args.action == "download"
                else [unpack(path, runs_root=args.runs_root) for path in args.files]
            )
        except (ValueError, OSError) as e:
            print(e, file=sys.stderr)
            return 1
        for archive in archives:
            print(f"unpacked {archive.file} into {archive.target(args.runs_root)}")
        return 0
    checks = fetch_weather(force=args.force) if args.action == "fetch-weather" else check_weather()
    for c in checks:
        print(f"{c.status:<8} {c.name}")
    if any(c.status != "ok" for c in checks):
        print(
            f"weather under {data_dir()} does not match the paper's files "
            f"(set {DATA_ENV} to move the data directory)",
            file=sys.stderr,
        )
        return 1
    return 0


# --- parser ----------------------------------------------------------------------------------------


def _experiment_options(p: argparse.ArgumentParser, *, workers: bool = True) -> None:
    p.add_argument("experiment", choices=experiments.names())
    p.add_argument("--config", type=Path, help="YAML merged over the packaged configuration")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one configuration value, e.g. training.total_timesteps=2000",
    )
    p.add_argument("--seeds", type=int, nargs="+", help="train or evaluate these seeds only")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="where trained runs live")
    if workers:
        p.add_argument("--workers", type=int, default=1, help="runs in parallel")
        p.add_argument("--threads", type=int, default=2, help="PyTorch threads per worker")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ccgrl", description=" ".join(__doc__.split("\n\n")[0].split())
    )
    sub = p.add_subparsers(dest="command", required=True)

    ls = sub.add_parser(
        "list", help="list the experiments, or an experiment's runs and their state"
    )
    ls.add_argument("what", choices=["experiments", "runs"])
    ls.add_argument("experiment", nargs="?", choices=experiments.names())
    ls.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ls.add_argument("--config", type=Path)
    ls.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ls.add_argument("--seeds", type=int, nargs="+")
    ls.set_defaults(func=cmd_list)

    tr = sub.add_parser(
        "train", help="train an experiment's policies and select their checkpoints"
    )
    _experiment_options(tr)
    tr.add_argument("--print-config", action="store_true", help="print the configuration and exit")
    tr.set_defaults(func=cmd_train)

    se = sub.add_parser("select", help="select the checkpoints of trained runs again")
    _experiment_options(se)
    se.set_defaults(func=cmd_select)

    ev = sub.add_parser("evaluate", help="evaluate an experiment's selected policies into records")
    _experiment_options(ev)
    ev.add_argument(
        "--role", choices=EVALUATION_ROLES, required=True, help="the weather to report"
    )
    ev.add_argument(
        "--records-dir", type=Path, default=RECORDS_DIR, help="where records are written"
    )
    ev.add_argument("--print-config", action="store_true", help="print the configuration and exit")
    ev.set_defaults(func=cmd_evaluate)

    sc = sub.add_parser(
        "screen", help="compute the four pre-training screens of every coefficient"
    )
    sc.add_argument("--config", type=Path, help="YAML merged over the packaged configuration")
    sc.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    sc.add_argument("--workers", type=int, default=1, help="coefficients screened in parallel")
    sc.add_argument("--output", type=Path, default=SCREENS_FILE, help="the JSON file written")
    sc.add_argument("--print-config", action="store_true", help="print the configuration and exit")
    sc.set_defaults(func=cmd_screen)

    nu = sub.add_parser("numbers", help="compute every number of the paper from records")
    nu.add_argument("--role", choices=EVALUATION_ROLES, required=True, help="the weather years")
    nu.add_argument("--records-dir", type=Path, default=RECORDS_DIR, help="where records are read")
    nu.add_argument(
        "--screens", type=Path, default=SCREENS_FILE, help="the output of `ccgrl screen`"
    )
    nu.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    nu.add_argument("--output", type=Path, help="default: <results-dir>/numbers_<role>.json")
    nu.set_defaults(func=cmd_numbers)

    cu = sub.add_parser("curves", help="collect the learning curves from the trained runs")
    cu.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="where trained runs live")
    cu.add_argument("--coefficient", default="heat_transfer_cover")
    cu.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    cu.add_argument("--output", type=Path, help=f"default: <results-dir>/{CURVES_FILE}")
    cu.set_defaults(func=cmd_curves)

    ta = sub.add_parser("tables", help="write the paper's results tables as LaTeX")
    ta.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="where numbers are read")
    ta.add_argument("--output-dir", type=Path, help="default: <results-dir>/tables")
    ta.set_defaults(func=cmd_tables)

    fi = sub.add_parser("figures", help="draw the paper's figures as PDF")
    fi.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="where numbers are read")
    fi.add_argument("--output-dir", type=Path, help="default: <results-dir>/figures")
    fi.set_defaults(func=cmd_figures)

    la = sub.add_parser("latency", help="time every controller's decision on this machine")
    la.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="where trained runs live")
    la.add_argument("--steps", type=int, default=300, help="control steps timed per policy")
    la.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    la.add_argument("--output", type=Path, help=f"default: <results-dir>/{LATENCY_FILE}")
    la.set_defaults(func=cmd_latency)

    da = sub.add_parser("data", help="get and check the released dataset and the weather")
    das = da.add_subparsers(dest="action", required=True)
    das.add_parser("check", help="check the weather files against the paper's checksums")
    fw = das.add_parser("fetch-weather", help="download the weather from KNMI and convert it")
    fw.add_argument("--force", action="store_true", help="download even if the files match")
    dl = das.add_parser("download", help="download, check and unpack the released archives")
    dl.add_argument(
        "archives",
        nargs="*",
        metavar="ARCHIVE",
        help=f"any of {', '.join(ARCHIVES)} (default: all)",
    )
    dl.add_argument(
        "--to", type=Path, default=Path("downloads"), help="where the archives are kept"
    )
    up = das.add_parser("unpack", help="check and unpack archives downloaded by hand")
    up.add_argument("files", nargs="+", type=Path, metavar="FILE")
    for parser in (dl, up):
        parser.add_argument(
            "--runs-root",
            type=Path,
            default=RUNS_ROOT,
            help="where records and policies are unpacked",
        )
    da.set_defaults(func=cmd_data)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
