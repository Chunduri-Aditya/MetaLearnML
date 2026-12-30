"""Command line entry: run the v2 search on one CSV file or Kaggle dataset."""

if __name__ == "__main__":
    import argparse
    import contextlib
    import shlex
    import sys

    parser = argparse.ArgumentParser(
        description="MetaLearnML: find a good way to predict one column of a table and save it, "
        "or use a saved one on new rows",
        epilog=(
            "Example: python main.py --autopilot examples/data/iris.csv --label species. "
            "For the page in the browser run: make ui"
        ),
    )
    parser.add_argument("--autopilot", type=str, help="Path to CSV file (autopilot mode)")
    parser.add_argument(
        "--predict",
        metavar="FOLDER",
        default=None,
        help="Folder of a saved pipeline: predict the rows of the --input table with it. "
        "Use only pipelines that you made or trust, because loading one can run code",
    )
    parser.add_argument("--input", metavar="CSV", default=None, help="New rows for --predict")
    parser.add_argument(
        "--output",
        metavar="CSV",
        default=None,
        help="File for the rows with their predictions; without it they are printed",
    )
    parser.add_argument("--label", type=str, default=None, help="Label column name")
    parser.add_argument(
        "--drop",
        metavar="COLUMN",
        action="append",
        default=[],
        help="Leave this column out, for example an id or a date; can be given more than once",
    )
    parser.add_argument(
        "--task",
        choices=["classification", "regression"],
        default=None,
        help="Pick a class or estimate a number; without it the target column decides",
    )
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
        help="No effect any more: both values run the same search",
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
    parser.add_argument(
        "--benchmark-notes",
        action="store_true",
        help="Order the recipes with the stored notes on the 8 classification or the 7 regression "
        "tables of the benchmark and not with those of your own runs. It matters only when --max-candidates is below the number of "
        "recipes, and it can then end with a weaker winner (see the README)",
    )
    parser.add_argument("--exhaustive", action="store_true", help="Evaluate the full universe")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel candidate workers")

    args = parser.parse_args()

    if args.predict is None and (args.input or args.output):
        parser.exit(2, "--input and --output belong to --predict.\n")
    if args.predict is not None and args.autopilot:
        parser.exit(2, "Use either --autopilot or --predict, not both.\n")
    if args.predict is not None and not args.input:
        parser.exit(2, "--predict needs the new rows: add --input and a CSV file.\n")

    if args.predict is not None:
        from engine.bundle import predict_table

        try:
            # Standard output carries the table alone, so the notes of the loader go elsewhere.
            with contextlib.redirect_stdout(sys.stderr):
                table = predict_table(args.predict, args.input)
            table.to_csv(args.output or sys.stdout, index=False)
        except (OSError, ValueError) as error:
            parser.exit(2, f"The prediction could not run. {error}\n")
        if args.output:
            print(f"Wrote {len(table)} predictions to {args.output}")
    elif args.autopilot:
        # Autopilot mode: run AutoML directly from command line
        from engine.config import AutoMLConfig
        from engine.orchestrator import run_automl
        from utils.kaggle_source import resolve as resolve_source

        print("\n" + "=" * 60)
        print("MetaLearnML autopilot")
        print("=" * 60)

        try:
            config = AutoMLConfig(
                csv_path=resolve_source(args.autopilot),
                label_col=args.label,
                drop_columns=tuple(args.drop),
                task_type=args.task,
                metric_name=args.metric,
                target_metric=args.target,
                mode=args.mode,
                max_candidates=args.max_candidates,
                use_meta_learning=args.use_meta_learning,
                use_proxy_ranking=args.use_proxy,
                ordering_mode=args.ordering,
                exhaustive=args.exhaustive,
                benchmark_notes=args.benchmark_notes,
                test_ratio=args.test_ratio,
                cv_folds=args.cv_folds,
                cv_repeats=args.cv_repeats,
                random_state=args.seed,
                n_jobs=args.n_jobs,
                device="cpu",
            )
            result = run_automl(config)
        except (FileNotFoundError, ValueError) as error:
            # The engine refuses a table or a setting with one of these and says why.
            parser.exit(2, f"The search could not run. {error}\n")
        search = result["search_result"]
        best = result["best_info"]
        print("\n" + "=" * 60)
        guessed = " (guessed from the target column; set it with --task)"
        print(f"Task: {result['task_type']}{'' if args.task else guessed}")
        if best is None:
            print(f"No candidate finished. See {config.results_csv} for the reasons.")
            raise SystemExit(1)
        print(f"Best model: {best['model_name']}, preprocessing: {best['preprocessing_name']}")
        print(f"Tried: {len(result['all_results'])} of {len(search.proposed_ranking)} candidates")
        print(f"Cross validation: {result['selection_cv_mean']:.4f} {search.metric_name}")
        print(f"Untouched test: {result['test_score']:.4f} ({result['n_test_rows']} rows)")
        print(f"Always guessing the same answer: {result['naive_score']:.4f}")
        if args.target is not None:
            print(f"Target {args.target} {'reached' if search.reached_target else 'not reached'}")
        reason = search.meta_ranking_reason
        if search.predicted_scores:
            print(
                f"Learned order: used, from {result['notes_source']}"
                + (f". {reason}" if reason else "")
            )
        else:
            print(f"Learned order: not used ({reason or 'switched off'})")
        total = len(search.proposed_ranking)
        if args.benchmark_notes and len(result["all_results"]) == total:
            print(
                "Every recipe was tested, so the order left no test out. "
                f"It can do that with --max-candidates below {total}."
            )
        print(f"Saved pipeline: {result['bundle_path']}")
        print(f"Report: {result['report_paths']['markdown']}")
        command = ["python", sys.argv[0], "--predict", result["bundle_path"]]
        print(f"Predict new rows: {shlex.join(command)} --input new_rows.csv")
    elif len(sys.argv) > 1:
        parser.exit(2, "Nothing to run: add --autopilot and a CSV file, or --predict.\n")
    else:
        parser.print_help()
