#!/usr/bin/env python3
"""main.py — the only place expensive computation happens.

Runs W1 -> W2 -> W3 -> W4 -> W5 -> W6 -> W7 -> W8 -> reports in order,
writes every artifact to `results/<run_id>/`, and finalizes
`results/<run_id>/metadata.json` — the single manifest the Streamlit
dashboard reads. No dashboard page ever imports from `src/W*` directly.

Usage:
    python main.py --config config/config.yaml
    python main.py --run-id my_experiment
    python main.py --stages W1,W2,W3               # partial run (debug)
    python main.py --skip-training                  # stop after W4
    python main.py --set deep_learning.epochs=10     # override a config value
"""

from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path

from src.utils.config_loader import load_config
from src.utils.logging_utils import configure_run_logging, current_rss_mb, get_stage_logger
from src.utils.manifest import ManifestWriter

_ALL_STAGES = ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "reports"]

_STAGE_RUNNERS = {
    "W1": ("src.W1_ingestion.ingest", "run"),
    "W2": ("src.W2_preprocessing.preprocess", "run"),
    "W3": ("src.W3_features.feature_extractor", "run"),
    "W4": ("src.W4_feature_selection.selector", "run"),
    "W5": ("src.W5_classical_ml.models", "run"),
    "W6": ("src.W6_deep_learning.train", "run"),
    "W7": ("src.W7_explainability.runner", "run"),
    "W8": ("src.W8_evaluation.evaluate", "run"),
    "reports": ("src.reports.figure_export", "run"),
}


def _parse_overrides(pairs: list[str]) -> dict:
    overrides = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--set expects key.path=value, got: {pair}")
        key, value = pair.split("=", 1)
        # best-effort type coercion so `--set deep_learning.epochs=10` isn't stored as the string "10"
        if value.lower() in ("true", "false"):
            value = value.lower() == "true"
        else:
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass
        overrides[key] = value
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--feature-sets", default="config/feature_sets.yaml")
    parser.add_argument("--run-id", default=None, help="Explicit run name; defaults to a timestamp.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--stages", default=None, help="Comma-separated subset, e.g. W1,W2,W3")
    parser.add_argument("--skip-training", action="store_true", help="Stop after W4 (feature selection) — fast smoke run.")
    parser.add_argument("--max-wafers", type=int, default=None,
                         help="Process only the first N wafers from the raw file — useful for a quick memory/correctness "
                              "smoke test on a large real dataset before committing to a full run.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override a config value: key.path=value")
    args = parser.parse_args()

    config = load_config(args.config, args.feature_sets)
    if args.max_wafers is not None:
        config = config.with_overrides({"dataset.max_wafers": args.max_wafers})
    if args.overrides:
        config = config.with_overrides(_parse_overrides(args.overrides))

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path(args.results_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = configure_run_logging(run_dir, run_id)
    logger = get_stage_logger("main")
    logger.info("=== WM811K Platform pipeline run: %s ===", run_id)
    logger.info("Config: %s | Feature sets: %s", args.config, args.feature_sets)
    logger.info("Logging to: %s", log_path)

    # snapshot the exact config used, alongside the run's other artifacts
    import yaml
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(config.data, fh, sort_keys=False)

    if args.stages:
        stages_to_run = [s.strip() for s in args.stages.split(",")]
    elif args.skip_training:
        stages_to_run = ["W1", "W2", "W3", "W4"]
    else:
        stages_to_run = _ALL_STAGES

    manifest = ManifestWriter(run_id, run_dir, config.data)

    exit_code = 0
    for stage_key in stages_to_run:
        module_path, fn_name = _STAGE_RUNNERS[stage_key]
        module = __import__(module_path, fromlist=[fn_name])
        stage_fn = getattr(module, fn_name)
        try:
            stage_fn(config, run_dir, manifest)
            logger.info("Peak RSS after %s: %.0f MB", stage_key, current_rss_mb())
        except Exception:  # noqa: BLE001 - a failed stage must not crash the whole run silently
            logger.error("Stage %s failed:\n%s", stage_key, traceback.format_exc())
            exit_code = 1
            break

    manifest.finalize()
    logger.info("=== Run %s finished (exit_code=%d) ===", run_id, exit_code)
    logger.info("Manifest: %s", run_dir / "metadata.json")
    logger.info("View results: streamlit run dashboard/app.py")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
