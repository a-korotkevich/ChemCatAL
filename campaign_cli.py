"""Command-line entry point for validated campaign configurations."""

from __future__ import annotations

import argparse
import sys

from campaign_config import ConfigError, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and run offline active-learning campaigns.")
    parser.add_argument("--config", required=True, help="Path to the campaign TOML configuration")
    parser.add_argument("--validate-only", action="store_true", help="Validate inputs without importing or running the campaign engine")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    strategy = config["strategy"]
    sweep = strategy.get("k_model", strategy.get("k_sim", [None]))
    task_count = len(config["campaign"]["seeds"]) * len(sweep)
    print(f"Configuration valid: {strategy['kind']} strategy, {task_count} campaign(s), "
          f"{config['campaign']['n_iter']} iteration(s) requested per campaign.", flush=True)
    print(f"Output root: {config['execution']['output_root']}", flush=True)
    if args.validate_only:
        return 0
    try:
        from campaign_engine import run_campaigns

        results = run_campaigns(config)
    except Exception as exc:
        print(f"Campaign execution failed: {exc}", file=sys.stderr)
        return 1
    for result in results:
        info = result["metadata"]
        print(f"seed={result['seed']} k={result['k']}: {info['stop_reason']} "
              f"after {info['actual_iterations']} iteration(s); "
              f"results: {result['saved_paths']['dir']}")
    print(f"Campaign execution completed for {task_count} campaign(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())