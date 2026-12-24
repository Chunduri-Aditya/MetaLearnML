"""Command line entry: run the v2 search on one CSV file or Kaggle dataset."""

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="AutoML Thinking Machine",
        epilog=(
            "Example: python main.py --autopilot examples/data/iris.csv --label species. "
            "For the page in the browser run: make ui"
        ),
    )
    parser.add_argument("--autopilot", type=str, help="Path to CSV file (autopilot mode)")
    parser.add_argument("--label", type=str, default=None, help="Label column name")
    parser.add_argument(
        "--metric", type=str, default=None, help="Metric to optimize (accuracy, f1_macro, r2, etc.)"
    )
    parser.add_argument(
        "--target", type=float, default=None, help="Target metric value (stop when reached)"
    )
    parser.add_argument(
        "--max-candidates", type=int, default=20, help="Maximum number of candidates to try"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="intelligent",
        choices=["basic", "intelligent"],
        help="Search mode",
    )
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Untouched test fraction")
    parser.add_argument("--cv-folds", type=int, default=5, help="Inner cross-validation folds")
    parser.add_argument("--cv-repeats", type=int, default=1, help="Inner CV repeats")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split/model seed")
    parser.add_argument(
        "--ordering",
        choices=["registry", "random", "proxy", "meta", "proxy_meta"],
        default=None,
        help="Candidate ordering method",
    )
    parser.add_argument(
        "--use-proxy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable preprocessing proxy scoring",
    )
    parser.add_argument(
        "--use-meta-learning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable learned candidate ranking",
    )
    parser.add_argument("--exhaustive", action="store_true", help="Evaluate the full universe")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel candidate workers")

    args = parser.parse_args()

    if args.autopilot:
        # Autopilot mode: run AutoML directly from command line
        from engine.config import AutoMLConfig
        from engine.orchestrator import run_automl
        from utils.kaggle_source import resolve as resolve_source

        print("\n" + "=" * 60)
        print("🤖 AutoML Autopilot Mode")
        print("=" * 60)

        config = AutoMLConfig(
            csv_path=resolve_source(args.autopilot),
            label_col=args.label,
            metric_name=args.metric,
            target_metric=args.target,
            mode=args.mode,
            max_candidates=args.max_candidates,
            use_meta_learning=args.use_meta_learning,
            use_proxy_ranking=args.use_proxy,
            ordering_mode=args.ordering,
            exhaustive=args.exhaustive,
            test_ratio=args.test_ratio,
            cv_folds=args.cv_folds,
            cv_repeats=args.cv_repeats,
            random_state=args.seed,
            n_jobs=args.n_jobs,
            device="cpu",
        )

        run_automl(config)
    else:
        parser.print_help()
