import argparse
import subprocess
import sys
from pathlib import Path

from guided_streaming_policy.doctor import render_environment_report
from guided_streaming_policy import pusht_legacy, robomimic_legacy
from guided_streaming_policy.lab.cli import add_lab_parser, run_lab


def _all_task_names() -> list[str]:
    return pusht_legacy.task_names() + robomimic_legacy.task_names()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gsp",
        description="CLI for robot-policy experiments and guidance benchmarks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_lab_parser(subparsers)

    subparsers.add_parser("check-env", help="Report workspace and dependency status.")
    subparsers.add_parser("list-tasks", help="List the legacy research scripts (Push-T and Robomimic).")

    run_parser = subparsers.add_parser("run", help="Run a legacy research script (Push-T or Robomimic).")
    run_parser.add_argument("task", choices=_all_task_names(), help="Script name returned by `gsp list-tasks`.")
    run_parser.add_argument(
        "--task",
        dest="robomimic_task",
        choices=robomimic_legacy.TASK_CHOICES,
        default=robomimic_legacy.DEFAULT_TASK,
        help="Robomimic condition; defaults to can_hard; only used by mimic-* scripts.",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command that would be executed without running it.",
    )
    run_parser.add_argument("--slurm-profile", type=Path, help="Submit using a Slurm JSON profile.")
    run_parser.add_argument("--slurm-dry-run", action="store_true", help="Preview Slurm submission.")

    return parser


def _handle_check_env() -> int:
    print(render_environment_report())
    return 0


def _handle_list_tasks() -> int:
    for task in (*pusht_legacy.TASKS, *robomimic_legacy.TASKS):
        print(f"{task.name:20s} {task.module:40s} {task.description}")
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    if args.task in set(robomimic_legacy.task_names()):
        return robomimic_legacy.run_task(
            args.task, task=args.robomimic_task, dry_run=args.dry_run
        )
    return pusht_legacy.run_task(args.task, dry_run=args.dry_run)


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(arguments)

    profile = getattr(args, "slurm_profile", None)
    preview = getattr(args, "slurm_dry_run", False)
    if preview and profile is None:
        sys.stderr.write("--slurm-dry-run requires --slurm-profile\n")
        return 2
    if profile is not None:
        from guided_streaming_policy import slurm

        worker_arguments = []
        iterator = iter(arguments)
        for argument in iterator:
            if argument == "--slurm-profile":
                next(iterator)
            elif argument != "--slurm-dry-run" and not argument.startswith("--slurm-profile="):
                worker_arguments.append(argument)
        try:
            return slurm.execute(slurm.prepare(profile, worker_arguments), dry_run=preview)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            sys.stderr.write(f"Cannot submit Slurm job: {error}\n")
            return 2

    if args.command == "lab":
        return run_lab(args)
    if args.command == "check-env":
        return _handle_check_env()
    if args.command == "list-tasks":
        return _handle_list_tasks()
    if args.command == "run":
        return _handle_run(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
