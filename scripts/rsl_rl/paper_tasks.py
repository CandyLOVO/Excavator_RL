"""Canonical task mapping for the ICRA experiments."""

PAPER_TASKS = {
    "chassis_only": "chassis_only",
    "ungated_joint": "ungated_joint",
    "sage": "sage",
}


def resolve_task(parser, args_cli) -> str:
    """Resolve and validate the task selected through ``--method``/``--task``."""
    if args_cli.method is not None:
        selected_task = PAPER_TASKS[args_cli.method]
        if args_cli.task is not None and args_cli.task != selected_task:
            parser.error(f"--method {args_cli.method} requires --task {selected_task}, got {args_cli.task}")
        args_cli.task = selected_task
    if args_cli.task is None:
        parser.error("one of --method or --task is required")
    return args_cli.task
