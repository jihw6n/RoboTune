"""`robotune` command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_DATA = "data/smolvla-libero_rtx-a6000"


def _parse_config(space, items: list[str] | None, base: dict | None = None) -> dict:
    cfg = dict(base or space.default())
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"expected knob=value, got {item!r}")
        k, v = item.split("=", 1)
        cfg[k] = v
    return space.validate(cfg)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--adapter", default="smolvla", help="model adapter (smolvla | toy)")
    p.add_argument("--data", default=DEFAULT_DATA, help="measurement store directory")


def cmd_sweep(args) -> int:
    from .profiler import Protocol
    from .runner import Runner, sweep
    from .store import MeasurementStore

    store = MeasurementStore(args.data)
    runner = Runner(args.adapter, store=store, protocol=Protocol(), session=args.session, save_actions=True)
    configs = None
    if args.where:
        want = dict(w.split("=", 1) for w in args.where)
        configs = [c for c in runner.space.configs() if all(str(c[k]) in v.split(",") for k, v in want.items())]
    if args.stock:
        rec = runner.stock()
        print(f"stock library call: e2e p50 {rec['latency_ms']['e2e']['p50']:.1f} ms, p95 {rec['latency_ms']['e2e']['p95']:.1f} ms", flush=True)
    result = sweep(runner, configs, parallel_warm=args.parallel_warm, restart_every=args.restart_every, log=lambda m: print(m, flush=True))
    print(json.dumps(result))
    return 0


def cmd_measure(args) -> int:
    from .profiler import Protocol
    from .runner import Runner
    from .store import MeasurementStore, flatten

    store = MeasurementStore(args.data) if args.save else None
    with Runner(args.adapter, store=store, protocol=Protocol(), session=args.session) as runner:
        cfg = _parse_config(runner.space, args.set)
        for rec in runner.measure([cfg]):
            print(json.dumps(flatten(rec), ensure_ascii=False, indent=2))
    return 0


def _goal_from_args(args):
    from .tuner import Goal

    latency = args.latency
    if latency is None and getattr(args, "control_hz", None):
        latency = 1000.0 * args.actions_per_inference / args.control_hz
    return Goal(latency_ms=latency, memory_gb=args.memory, quality_rmse=args.quality, objective=args.objective)


def _add_goal(p: argparse.ArgumentParser) -> None:
    p.add_argument("--latency", type=float, help="p95 end-to-end latency limit of one inference (ms)")
    p.add_argument("--control-hz", type=float, help="alternative to --latency: control rate of the robot (Hz)")
    p.add_argument("--actions-per-inference", type=int, default=1, help="actions executed per chunk before re-planning (with --control-hz)")
    p.add_argument("--memory", type=float, help="peak GPU memory limit (GB)")
    p.add_argument("--quality", type=float, help="max output deviation from the FP32 reference (RMSE, normalised action units)")
    p.add_argument("--objective", default="latency", choices=("latency", "memory", "quality"), help="minimised among configs that meet the limits")


def _short(space, cfg: dict) -> str:
    default = space.default()
    changed = [f"{k}={cfg[k]}" for k in space.names if cfg[k] != default[k]]
    return ", ".join(changed) or "(기준 설정)"


def cmd_env(args) -> int:
    from .env import hardware_info, software_info, work_dir

    print(json.dumps({"hardware": hardware_info(), "software": software_info(), "work_dir": str(work_dir())}, ensure_ascii=False, indent=2))
    return 0


def _console():
    """Terminal output as usual; piped output (tee, log files) without rich's 80-column hard wrap."""
    from rich.console import Console

    return Console() if sys.stdout.isatty() else Console(width=160)


def cmd_profile(args) -> int:
    """Stage-wise profile of one config on the device."""
    from rich.table import Table

    from .adapters import STAGE_LABELS
    from .profiler import Protocol
    from .runner import Runner

    console = _console()
    with Runner(args.adapter, protocol=Protocol(), session="profile") as runner:
        cfg = _parse_config(runner.space, args.set)
        console.print(f"[bold]설정[/bold] {_short(runner.space, cfg)}")
        rec = runner.measure([cfg])[0]
        if rec["status"] != "ok":
            console.print(f"[red]실행 실패[/red]: {rec.get('error')}")
            return 1
        lat, mem, q = rec["latency_ms"], rec["memory_gb"], rec["quality"]
        total = lat["staged_total"]["p50"]
        table = Table(title="단계별 지연 (ms)")
        for col in ("단계", "중앙값", "p95", "비중", "단계 중 최대 메모리 (GB)"):
            table.add_column(col, justify="left" if col == "단계" else "right")
        for stage, st in lat["stages"].items():
            table.add_row(STAGE_LABELS.get(stage, stage), f"{st['p50']:.2f}", f"{st['p95']:.2f}", f"{st['p50'] / total * 100:.0f} %", f"{mem['per_stage_peak_alloc'][stage]:.3f}")
        console.print(table)
        bottleneck = max(lat["stages"], key=lambda s: lat["stages"][s]["p50"])
        console.print(f"end-to-end: 중앙값 {lat['e2e']['p50']:.2f} ms, p95 {lat['e2e']['p95']:.2f} ms  |  최대 메모리 {mem['peak_alloc']:.3f} GB (가중치 {mem['weights']:.3f} GB)")
        console.print(f"출력 편차(FP32 기준 대비 RMSE) {q['rmse']:.4f}  |  병목 단계: [bold]{STAGE_LABELS.get(bottleneck, bottleneck)}[/bold]")
    return 0


def cmd_tune(args) -> int:
    """Closed loop: recommend -> measure -> update until the budget is spent."""

    from .adapters import feature_fn_for
    from .benchmark import load_table, make_strategy
    from .session import TuningSession
    from .store import MeasurementStore
    from .tuner import LiveOracle, ReplayOracle, run_tuning

    console = _console()
    goal = _goal_from_args(args)
    table, store, space = load_table(args.data)
    meta = store.meta()
    stages = tuple(meta.get("stages", ("vision", "prefill", "action")))
    feature_fn = feature_fn_for(meta.get("adapter", args.adapter), meta.get("model"))
    runner = None
    if args.mode == "live":
        from .runner import Runner

        runner = Runner(args.adapter, store=MeasurementStore(Path(args.data) / "live"), session=args.session)
        oracle = LiveOracle(runner)
    else:
        oracle = ReplayOracle(table, space)
    console.print(f"[bold]목표[/bold] {goal.describe()}  (최소화: {goal.objective})  |  측정 방식: {'실측' if args.mode == 'live' else '기록 재생'}  |  탐색: {args.strategy}")
    try:
        if args.strategy == "robotune":
            session = TuningSession(space, feature_fn, stages, oracle, goal=goal, prior=table if args.prior else None, seed=args.seed)
            for _ in range(args.budget):
                row = session.step()
                if row is None:
                    break
                _print_trial(console, space, goal, row)
                if args.stop_at_first and row["feasible"]:
                    break
                if session.should_stop(patience=args.patience):
                    console.print(f"[dim]{session.should_stop(patience=args.patience)}[/dim]")
                    break
            history, best, base = session.history, session.best(), session.baseline()
        else:
            strategy = make_strategy(args.strategy, feature_fn, stages)
            res = run_tuning(space, oracle, strategy, goal, budget=args.budget, seed=args.seed, stop_at_first_feasible=args.stop_at_first, on_trial=lambda i, row: _print_trial(console, space, goal, row))
            history, best = res.history, res.best
            base = next((h for h in history if h["key"] == space.key(space.default())), None)
    finally:
        if runner is not None:
            runner.close()
    first = next((h["trial"] for h in history if h.get("feasible")), None)
    cost = sum(h.get("trial_cost_s") or 0.0 for h in history)
    console.print()
    if best is None:
        console.print(f"[yellow]{len(history)}회 측정 안에 목표를 충족하는 설정을 찾지 못했습니다.[/yellow]")
    else:
        speed = f", 기준 대비 {base['e2e_p95'] / best['e2e_p95']:.1f}배" if base else ""
        console.print(f"[bold green]{first}번째 측정에서 첫 충족[/bold green], 총 {len(history)}회 측정 ({cost:.0f}초).")
        console.print(f"최선 설정: [bold]{_short(space, best)}[/bold]")
        console.print(f"  p95 지연 {best['e2e_p95']:.2f} ms{speed}  |  메모리 {best['mem_gb']:.3f} GB  |  출력 편차 {best['rmse']:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        keep = ("trial", "key", "status", "feasible", "e2e_p50", "e2e_p95", "mem_gb", "rmse", "vision_ms", "prefill_ms", "action_ms", "trial_cost_s", "pred")
        Path(args.out).write_text(json.dumps({"goal": goal.limits(), "mode": args.mode, "strategy": args.strategy, "history": [{k: h.get(k) for k in keep} for h in history]}, ensure_ascii=False, indent=1, default=float))
        console.print(f"[dim]기록 저장: {args.out}[/dim]")
    return 0


def _print_trial(console, space, goal, row) -> None:
    pred = row.get("pred") or {}
    if row.get("status", "ok") != "ok":
        console.print(f"{row['trial']:>3}  {_short(space, row):<58}  [yellow]실행 실패[/yellow] {str(row.get('error'))[:60]}")
        return
    over = [n for n, lim in (("지연", goal.latency_ms), ("메모리", goal.memory_gb), ("편차", goal.quality_rmse)) if lim is not None and row[{"지연": "e2e_p95", "메모리": "mem_gb", "편차": "rmse"}[n]] > lim]
    verdict = "[green]목표 충족[/green]" if row["feasible"] else f"[red]{'·'.join(over)} 초과[/red]"
    p = f"예측 {pred['e2e_p95']:7.2f} →" if pred.get("e2e_p95") else "              "
    console.print(f"{row['trial']:>3}  {_short(space, row):<58}  {p} 실측 {row['e2e_p95']:7.2f} ms  {row['mem_gb']:.2f} GB  편차 {row['rmse']:.4f}  {verdict}")


def cmd_serve(args) -> int:
    import uvicorn

    from .web.server import create_app

    app = create_app(args.data, mode=args.mode, use_prior=args.prior)
    print(f"RoboTune UI: http://{args.host}:{args.port}  (mode: {args.mode})", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0



def cmd_bench(args) -> int:
    """Replay experiments on the measured dataset: predictor accuracy and search efficiency."""
    from .analysis import run_all

    res = run_all(args.data, args.out, seeds=args.seeds, budget=args.budget, n_jobs=args.jobs, curve_repeats=args.curve_repeats, ablation=not args.no_ablation, log=lambda m: print(m, flush=True))
    cols = ["scenario", "strategy", "success_rate", "trials_median", "trials_p25", "trials_p75", "cost_median_s", "frac_feasible"]
    print(res["bench"][cols].round(2).to_string(index=False))
    return 0


def cmd_report(args) -> int:
    from .report import write_report

    res = write_report(args.data, args.results, args.out, figures=not args.no_figures, focus=args.focus)
    print(f"report: {res['html']}")
    for f in res["figures"]:
        print(f"figure: {f}")
    return 0



def cmd_repeat(args) -> int:
    """Re-measure a random sample of configs in fresh processes to estimate run-to-run noise."""
    import random

    from .profiler import Protocol
    from .runner import Runner
    from .store import MeasurementStore

    store = MeasurementStore(Path(args.data) / "repeats")
    runner = Runner(args.adapter, store=store, protocol=Protocol(), session=args.session)
    runner.load_cold_costs()
    rng = random.Random(args.seed)
    groups = list(runner.space.group_by_load(runner.space.configs()).values())
    rng.shuffle(groups)
    n = 0
    try:
        for group in groups[: args.setups]:
            picked = rng.sample(group, min(args.per_setup, len(group)))
            recs = runner.measure(picked, fresh_per_group=True)
            n += sum(r["status"] == "ok" for r in recs)
            print(f"{runner.space.load_key(group[0])}: {[round(r['latency_ms']['e2e']['p95'], 2) for r in recs if r['status'] == 'ok']}", flush=True)
    finally:
        runner.close()
    print(f"re-measured {n} configs into {store.path}")
    return 0



def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="robotune", description="RoboTune MVP: profile, predict, recommend and verify VLA execution configs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sweep", help="measure every config of the space once (resumable) to build the dataset")
    _add_common(p)
    p.add_argument("--session", default="sweep")
    p.add_argument("--where", nargs="*", help="restrict to knob=value[,value] filters")
    p.add_argument("--parallel-warm", type=int, default=8, help="parallel workers for the compile warm-up phase")
    p.add_argument("--restart-every", type=int, default=12, help="fresh worker process every N setups")
    p.add_argument("--stock", action="store_true", help="also time the unmodified library call")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("measure", help="measure one config on the device (knob=value ...; unspecified knobs use the default)")
    _add_common(p)
    p.add_argument("set", nargs="*", metavar="knob=value")
    p.add_argument("--session", default="manual")
    p.add_argument("--save", action="store_true", help="append the record to the store")
    p.set_defaults(func=cmd_measure)

    p = sub.add_parser("env", help="show the target hardware / software descriptor")
    p.set_defaults(func=cmd_env)

    p = sub.add_parser("profile", help="stage-wise latency/memory profile of one config (knob=value ...)")
    _add_common(p)
    p.add_argument("set", nargs="*", metavar="knob=value")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("tune", help="recommend -> measure -> update loop towards a deployment goal")
    _add_common(p)
    _add_goal(p)
    p.add_argument("--mode", default="replay", choices=("live", "replay"), help="live: measure on the GPU; replay: look up the recorded sweep")
    p.add_argument("--strategy", default="robotune", choices=("robotune", "ofat", "random"))
    p.add_argument("--budget", type=int, default=15, help="maximum number of measured configs")
    p.add_argument("--patience", type=int, default=6, help="stop after this many trials without improvement once the goal is met")
    p.add_argument("--stop-at-first", action="store_true", help="stop at the first config that meets the goal")
    p.add_argument("--prior", action="store_true", help="start from the measurements already in --data instead of from scratch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--session", default="tune")
    p.add_argument("--out", help="write the trial log as JSON")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("serve", help="local web UI")
    _add_common(p)
    p.add_argument("--mode", default="replay", choices=("live", "replay"))
    p.add_argument("--prior", action="store_true", help="start sessions from the stored measurements")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("bench", help="replay benchmark on the measured dataset (predictor accuracy, search efficiency)")
    _add_common(p)
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--budget", type=int, default=40)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--curve-repeats", type=int, default=10)
    p.add_argument("--no-ablation", action="store_true")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("report", help="write results/report.html and PNG figures from the bench results")
    _add_common(p)
    p.add_argument("--results", default="results")
    p.add_argument("--out", help="HTML path (default: <results>/report.html)")
    p.add_argument("--focus", default="S7", help="scenario shown in detail")
    p.add_argument("--no-figures", action="store_true")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("repeat", help="re-measure random configs in fresh processes (run-to-run noise estimate)")
    _add_common(p)
    p.add_argument("--setups", type=int, default=20, help="number of load-level setups to revisit")
    p.add_argument("--per-setup", type=int, default=2, help="configs re-measured per setup")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--session", default="repeat")
    p.set_defaults(func=cmd_repeat)
    return ap


def main(argv: list[str] | None = None) -> int:
    from .env import load_env_file

    load_env_file()
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
