"""
pega.cli
========
Command-line interface for PEGA.py.
"""

from __future__ import annotations

import os

# Must be set BEFORE tensorflow is imported anywhere in this process.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import sys
from pathlib import Path

from rich.box import SIMPLE_HEAVY
from rich.console import Console
from rich.table import Table

# Force line-buffering even when stdout/stderr are redirected to a file
# (e.g. `nohup PEGA screen ... &> log.txt`). Without this, Python switches
# to full block buffering for non-TTY output, so progress lines can sit
# unflushed for a long time even while PEGA is actively working.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

console = Console()

# ---------------------------------------------------------------------------
# Banner — lazy to avoid AttributeError on import
# ---------------------------------------------------------------------------

_LOGO = r"""
 ██████╗ ███████╗ ██████╗  █████╗
 ██╔══██╗██╔════╝██╔════╝ ██╔══██╗
 ██████╔╝█████╗  ██║  ███╗███████║
 ██╔═══╝ ██╔══╝  ██║   ██║██╔══██║
 ██║     ███████╗╚██████╔╝██║  ██║   ██╗ █████╗ ██╗  ██╗
 ╚═╝     ╚══════╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝ ██╔══██╗╚██╗██╔╝
                                         █████╔╝  ╚███╔╝
                                         ██╔══╝   ██╔╝
                                         ╚═╝      ╚═╝    """

_CHAIN_COLORS = ["cyan", "magenta", "blue", "green"]


def _peptide_chain(width: int) -> str:
    """A small colored "peptide backbone" decoration: ●─●─●─●─...

    Purely cosmetic — a nod to what PEGA actually works on.
    """
    n = max(1, width // 2)
    residues = [
        f"[{_CHAIN_COLORS[i % len(_CHAIN_COLORS)]}]●[/{_CHAIN_COLORS[i % len(_CHAIN_COLORS)]}]"
        for i in range(n)
    ]
    return "[dim]─[/dim]".join(residues)


def _get_version() -> str:
    try:
        import pega as _pega
        return _pega.__version__
    except AttributeError:
        return "0.1.0"


def _print_banner() -> None:
    """Print the PEGA banner, adapting to the terminal width.

    Full logo on normal-or-wider terminals; a compact one-liner on narrow
    ones (e.g. a tmux pane on a cluster node), where the block-letter
    logo would otherwise wrap and look broken.
    """
    version = _get_version()
    if console.width >= 60:
        console.print(_LOGO, style="bold cyan", highlight=False)
        console.print(f"  {_peptide_chain(min(console.width - 4, 56))}")
        console.print(
            f"  [bold]Peptide Evolution via Genetic Algorithm[/bold]  "
            f"[green]v{version}[/green]"
        )
        console.print("  [dim]https://github.com/omicsoldier/PEGA.py[/dim]\n")
    else:
        console.print(
            f"[bold cyan]PEGA[/bold cyan] [green]v{version}[/green] "
            f"[dim]— Peptide Evolution via Genetic Algorithm[/dim]\n"
        )

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _suppress_warnings() -> None:
    """Suppress TensorFlow, absl, and HuggingFace informational output."""
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"]        = "false"
    os.environ["HF_HUB_VERBOSITY"]              = "error"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]  = "1"
    os.environ["TRANSFORMERS_VERBOSITY"]         = "error"
    import warnings
    import logging
    warnings.filterwarnings("ignore")
    for logger_name in (
        "tensorflow", "absl", "transformers",
        "huggingface_hub", "huggingface_hub.utils._http",
    ):
        logging.getLogger(logger_name).setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_list(args: argparse.Namespace) -> int:
    if not args.quiet:
        _print_banner()
    if getattr(args, "cutoffs", False):
        from pega.cutoffs import ACTIVITY_CUTOFF, LIABILITY_GROUPS, VERDICT_COLUMN
        table = Table(box=SIMPLE_HEAVY, show_edge=False)
        table.add_column("Group", style="bold")
        table.add_column("Column", style="cyan")
        table.add_column("Passes when")
        table.add_row(
            "activity", "any activity or ensemble score",
            f">= {ACTIVITY_CUTOFF}",
        )
        for group, cols in LIABILITY_GROUPS.items():
            for col, ceiling in cols.items():
                table.add_row(group, col, f"< {ceiling}")
        console.print(table)
        console.print(
            f"\n  [bold]{VERDICT_COLUMN}[/bold] is PASS when the activity row "
            "holds [bold]and[/bold] every liability row does."
        )
        console.print(
            "  [dim]A column that is not in the table was never measured, "
            "so its row is skipped;\n"
            "  a missing value in a column that is there fails.[/dim]"
        )
    elif args.ensembles:
        from pega.ensemble import list_ensembles, ENSEMBLES
        table = Table(box=SIMPLE_HEAVY, show_edge=False)
        table.add_column("Name", style="bold cyan")
        table.add_column("Method")
        table.add_column("Pred", justify="right")
        table.add_column("Performance", justify="right")
        table.add_column("Deploy")
        table.add_column("Description")
        for e in list_ensembles():
            m = e["metrics"]
            if e["objective"] == "screening":
                perf = f"BEDROC {m['bedroc']:.3f}"
            else:
                perf = f"MCC {m['mcc_nested_cv']:.3f}"
            table.add_row(
                e["name"], e["method"], str(e["n_predictors"]), perf,
                "yes" if e["deploy"] else "[bold red]no[/bold red]",
                e["description"][:40],
            )
        console.print(table)
        console.print(f"\n  [bold]{len(ENSEMBLES)}[/bold] ensembles available.")
        for e in list_ensembles():
            if e["deploy_note"]:
                console.print(f"  [dim]{e['name']}: {e['deploy_note']}[/dim]")
    else:
        from pega.registry import registry
        table = Table(box=SIMPLE_HEAVY, show_edge=False)
        table.add_column("ID", justify="right")
        table.add_column("Predictor", style="bold")
        table.add_column("Status")
        table.add_column("Type")
        table.add_column("Description")
        for cls in registry.list_all():
            status = ("[green]available[/green]" if cls.is_available()
                       else "[red]unavailable[/red]")
            table.add_row(
                str(cls.predictor_id), cls.display_name, status,
                cls.category, cls.description,
            )
        console.print(table)
        n_ok = len(registry.list_available())
        n_all = len(registry.list_all())
        console.print(
            f"\n  [bold]{n_ok}[/bold] of [bold]{n_all}[/bold] predictors available."
        )
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    if args.quiet:
        _suppress_warnings()

    from pega.utils import calculate_scores

    fasta = Path(args.fasta)
    if not fasta.exists():
        print(f"Error: FASTA file not found: {fasta}", file=sys.stderr)
        return 1

    predictors = args.predictors or None

    if not args.quiet:
        _print_banner()

    # Parse --ensembles argument
    ensemble_arg = args.ensembles
    if ensemble_arg is None:
        ensemble_names = None          # all
    elif len(ensemble_arg) == 1 and ensemble_arg[0].lower() == "none":
        ensemble_names = []            # skip all
    else:
        ensemble_names = [
            f"ensemble_{e}_score" if not e.startswith("ensemble_") else e
            for e in ensemble_arg
        ]

    try:
        calculate_scores(
            fasta_path=fasta,
            predictor_names=predictors,
            exclude_predictors=args.exclude or None,
            export_tsv=args.out,
            jobs=args.jobs,
            quiet=args.quiet,
            ensemble_names=ensemble_names,
            no_individual_scores=args.no_individual_scores,
            verdict=not args.no_verdict,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


def cmd_screen(args: argparse.Namespace) -> int:
    """Chunked screening for large FASTA files."""
    if args.quiet:
        _suppress_warnings()

    from pega.utils import screen_sequences

    fasta = Path(args.fasta)
    if not fasta.exists():
        print(f"Error: FASTA file not found: {fasta}", file=sys.stderr)
        return 1

    if not args.quiet:
        _print_banner()

    ensemble_names = None
    if hasattr(args, "ensembles") and args.ensembles:
        ensemble_names = [
            f"ensemble_{e}_score" if not e.startswith("ensemble_") else e
            for e in args.ensembles
        ]

    try:
        screen_sequences(
            fasta_path=fasta,
            output_dir=getattr(args, "out", None),
            chunk_size=args.chunk,
            exclude_predictors=args.exclude or None,
            ensemble_names=ensemble_names,
            no_individual_scores=getattr(args, "no_individual_scores", False),
            verdict=not args.no_verdict,
            jobs=args.jobs,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


def _parse_weights(pairs: list[str] | None) -> dict[str, float] | None:
    """Parse ``--weights COL=W ...`` into a mapping.

    Kept separate so a malformed value is reported as a plain message
    rather than argparse's traceback, and so the sign is preserved:
    a negative weight is the whole point for a liability column.
    """
    if not pairs:
        return None
    weights: dict[str, float] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(
                f"--weights expects COLUMN=WEIGHT, got {pair!r}. "
                "Example: --weights ensemble_AMP_class_score=0.6 "
                "hemopi2_score=-0.4"
            )
        name, _, raw = pair.partition("=")
        try:
            weights[name.strip()] = float(raw)
        except ValueError:
            raise ValueError(
                f"--weights got a non-numeric weight in {pair!r}."
            ) from None
    return weights


def cmd_evolve(args: argparse.Namespace) -> int:
    """Design peptides with the GA, PSO or differential evolution."""
    if args.quiet:
        _suppress_warnings()
    if not args.quiet:
        _print_banner()

    from pega.engine import Objective, run_de, run_ga, run_pso
    from pega.population import (
        from_fasta,
        generate_from_seed,
        generate_random,
        to_fasta,
    )

    # ── Starting population ────────────────────────────────────────────
    try:
        if args.seed_fasta:
            seeds = from_fasta(args.seed_fasta)
            if not seeds:
                print(f"Error: no sequences in {args.seed_fasta}", file=sys.stderr)
                return 1
            initial = generate_from_seed(
                seeds, args.population, args.length,
                mutation_rate=args.mutation_rate,
            )
            origin = f"{len(seeds)} seed(s) from {Path(args.seed_fasta).name}"
        elif args.seed_peptide:
            initial = generate_from_seed(
                args.seed_peptide.upper(), args.population, args.length,
                mutation_rate=args.mutation_rate,
            )
            origin = f"seed peptide {args.seed_peptide.upper()}"
        else:
            initial = generate_random(args.population, args.length)
            origin = "random"
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        weights = _parse_weights(args.weights)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    objective = Objective(
        fitness=None if weights else args.fitness,
        weights=weights,
        exclude_predictors=args.exclude or None,
        jobs=args.jobs,
    )

    if not args.quiet:
        console.print(f"  Algorithm  : [bold]{args.algorithm.upper()}[/bold]")
        if weights:
            terms = "  ".join(f"{k}={v:+g}" for k, v in weights.items())
            console.print(f"  Fitness    : weighted — {terms}")
        else:
            console.print(
                f"  Fitness    : {args.fitness or 'geometric mean of all predictors'}"
            )
        console.print(f"  Population : {len(initial)} × {args.length} aa  ({origin})")
        console.print(f"  Iterations : {args.iterations}")
        console.print(f"  Output     : {args.out}/")
        console.print()

    runners = {
        "ga": lambda: run_ga(
            initial, objective, generations=args.iterations,
            selection_method=args.selection, crossover_method=args.crossover,
            mutation_strategy=args.mutation, mutation_rate=args.mutation_rate,
            indel_rate=args.indel_rate, elitism=args.elitism,
            patience=args.patience, seed=args.seed, verbose=not args.quiet,
        ),
        "pso": lambda: run_pso(
            initial, objective, iterations=args.iterations,
            reinit_fraction=args.reinit, patience=args.patience,
            seed=args.seed, verbose=not args.quiet,
        ),
        "de": lambda: run_de(
            initial, objective, iterations=args.iterations,
            strategy=args.de_strategy, patience=args.patience,
            seed=args.seed, verbose=not args.quiet,
        ),
    }

    try:
        result = runners[args.algorithm]()
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Rounded on the way out, as the scoring pipeline does: these are
    # means of 3-to-5-significant-digit predictions, so full float repr is
    # noise in a file meant to be read or plotted.
    result.history.round(6).to_csv(out_dir / "history.tsv", sep="\t", index=False)
    result.population.round(5).to_csv(
        out_dir / "population.tsv", sep="\t", index=False
    )
    to_fasta(result.population, out_dir / "population.fasta")
    (out_dir / "best.fasta").write_text(
        f">{args.algorithm}_best fitness={result.best_fitness:.6f}\n"
        f"{result.best_sequence}\n"
    )

    console.print(
        f"\n  [bold green]Best[/bold green] → [bold]{result.best_sequence}[/bold]  "
        f"fitness [bold]{result.best_fitness:.4f}[/bold]"
    )
    console.print(
        f"  [dim]{result.evaluations} peptides scored, "
        f"{result.cache_hits} served from cache, "
        f"{result.seconds:.1f}s[/dim]"
    )
    console.print(f"  [dim]Written to {out_dir}/[/dim]")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from pega.preprocess.validator import validate_fasta
    if not args.quiet:
        _print_banner()
    ok, _ = validate_fasta(Path(args.fasta), verbose=True)
    return 0 if ok else 1


def cmd_setup(args: argparse.Namespace) -> int:
    from pega.setup_envs import print_status, setup_all
    if not args.quiet:
        _print_banner()
    if args.status:
        print("Environment status:\n")
        print_status()
        return 0
    setup_all(envs=args.envs or None, include_r=not args.no_r, force=args.force)
    return 0


def cmd_download_models(args: argparse.Namespace) -> int:
    from pega.download_models import download_models
    if not args.quiet:
        _print_banner()
    download_models(model_dir=args.dir, overwrite=args.overwrite)
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="PEGA",
        description="PEGA.py — Peptide Evolution via Genetic Algorithm\n"
                    "Multi-predictor scoring for antimicrobial peptide research.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  PEGA list\n"
            "  PEGA list --cutoffs\n"
            "  PEGA validate --fasta sequences.fasta\n"
            "  PEGA score --fasta sequences.fasta\n"
            "  PEGA score --fasta sequences.fasta --predictors AMPnet modlAMP_RF\n"
            "  PEGA score --fasta sequences.fasta --out results.tsv --jobs 4\n"
            "  PEGA score --fasta sequences.fasta --quiet\n"
            "  PEGA score --fasta sequences.fasta --ensembles AMP_class\n"
            "  PEGA score --fasta sequences.fasta --ensembles AMP_screen ABP_screen --no-individual-scores\n"
            "  PEGA screen --fasta large.fasta --out cribado1/ --chunk 10000\n"
            "  PEGA evolve --algorithm de --fitness ensemble_AMP_class_score\n"
            "  PEGA evolve -a pso --seed-peptide GIGKFLHSAKKFGKAFVGEIMNS -i 30\n"
            "  PEGA setup --status\n"
            "  PEGA download-models\n"
        ),
    )
    parser.add_argument("--version", action="version",
                        version="PEGA.py 0.1.0")

    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    # list
    lp = sub.add_parser("list", help="Show all predictors and their availability.")
    lp.add_argument("--ensembles", action="store_true", default=False,
                    help="Show available ensemble scores instead of predictors.")
    lp.add_argument("--cutoffs", action="store_true", default=False,
                    help="Show the PASS/FAIL cutoffs instead of predictors.")
    lp.add_argument("-q", "--quiet", action="store_true", default=False)

    # score
    sp = sub.add_parser("score", help="Score sequences in a FASTA file.")
    sp.add_argument("--fasta", "-f", required=True, metavar="FILE")
    sp.add_argument("--exclude", "-x", nargs="+", metavar="NAME",
                    help="Predictor names to leave out. Applied after "
                         "--predictors, so the two combine. Default: exclude none.")
    sp.add_argument("--predictors", "-p", nargs="+", metavar="NAME",
                    help="Predictor names (run 'PEGA list' for names). Default: all.")
    sp.add_argument("--out", "-o", metavar="FILE",
                    help="Output TSV file path. Default: results_PEGA/PEGA_results_<timestamp>.tsv")
    sp.add_argument("--jobs", "-j", type=int, default=1, metavar="N",
                    help="Parallel workers. Use -1 for 75%% of available CPU threads. Default: 1 (sequential).")
    sp.add_argument("--ensembles", "-e", nargs="+", metavar="NAME",
                    help="Only compute specific ensembles, e.g. AMP_class ABP_screen "
                         "(activity AMP/AVP/AFP/APP/ABP + _class or _screen). "
                         "Pass 'none' to skip all ensembles. Default: all.")
    sp.add_argument("--no-individual-scores", action="store_true", default=False,
                    help="Output only ensemble columns.")
    sp.add_argument("--no-verdict", action="store_true", default=False,
                    help="Leave out the PASS/FAIL 'verdict' column. Default: add it (run 'PEGA list --cutoffs' for the rules).")
    sp.add_argument("-q", "--quiet", action="store_true", default=False,
                    help="Suppress banner and framework warnings.")

    # screen
    scrp = sub.add_parser(
        "screen",
        help="Score a large FASTA file in chunks (100k–1M+ sequences).",
        description=(
            "Chunked screening mode for large datasets. "
            "Results are written to TSV progressively — "
            "safe to interrupt and resume."
        ),
    )
    scrp.add_argument("--fasta", "-f", required=True, metavar="FILE")
    # Same flag as "PEGA score" so the two commands read alike; --dir is
    # kept as an alias because earlier versions only had that spelling.
    scrp.add_argument("--out", "-o", "--dir", dest="out", metavar="PATH",
                      help="Output directory. Default: "
                           "results_PEGA/PEGA_screen_<timestamp>/ "
                           "Contains: names.tsv, rejected.tsv, rejected.fasta, scores.tsv")
    scrp.add_argument("--chunk", type=int, default=50_000, metavar="N",
                      help="Sequences per chunk (default: 50,000). Reduce to 10,000 if RAM < 16 GB. "
                           "Increase to 50,000 if you have ≥32 GB RAM.")
    scrp.add_argument("--exclude", "-x", nargs="+", metavar="NAME",
                      help="Predictor names to leave out. Default: exclude none.")
    scrp.add_argument("--ensembles", "-e", nargs="+", metavar="NAME",
                      help="Only compute specific ensembles, e.g. AMP_screen ABP_screen "
                           "(activity AMP/AVP/AFP/APP/ABP + _class or _screen). "
                           "Auto-selects required predictors.")
    scrp.add_argument("--no-individual-scores", action="store_true", default=False,
                      help="Output only ensemble columns.")
    scrp.add_argument("--no-verdict", action="store_true", default=False,
                      help="Leave out the PASS/FAIL 'verdict' column. Default: add it (run 'PEGA list --cutoffs' for the rules).")
    scrp.add_argument("--jobs", "-j", type=int, default=-1, metavar="N",
                      help="Parallel workers. Default: -1 (75%% of CPU threads).")
    scrp.add_argument("-q", "--quiet", action="store_true", default=False)

    # evolve
    evp = sub.add_parser(
        "evolve",
        help="Design new peptides with the GA, PSO or differential evolution.",
        description=(
            "Optimise peptide sequences against a predictor or ensemble "
            "score. All three algorithms take the same arguments; the "
            "ones below marked (GA), (PSO) or (DE) apply to that one only."
        ),
    )
    evp.add_argument("--algorithm", "-a", default="ga",
                     choices=["ga", "pso", "de"],
                     help="Optimiser to run. Default: ga.")
    evp.add_argument("--fitness", "-F", metavar="NAME",
                     help="Predictor name, score column or ensemble column to "
                          "maximise, e.g. ensemble_AMP_class_score. Default: "
                          "the geometric mean across every predictor. "
                          "Liability columns are refused.")
    evp.add_argument("--weights", "-W", nargs="+", metavar="COL=W",
                     help="Maximise a weighted combination instead of one "
                          "score, e.g. --weights "
                          "ensemble_AMP_class_score=0.6 hemopi2_score=-0.4. "
                          "A NEGATIVE weight penalises a column, which is "
                          "the only way a liability may appear. Weights are "
                          "normalised, and the result is rescaled to [0, 1]. "
                          "Overrides --fitness.")
    evp.add_argument("--population", "-n", type=int, default=32, metavar="N",
                     help="Individuals per generation (default: 32).")
    evp.add_argument("--length", "-l", type=int, default=20, metavar="N",
                     help="Peptide length (default: 20). PSO and DE hold it "
                          "fixed; the GA can change it with --indel-rate.")
    evp.add_argument("--iterations", "-i", type=int, default=20, metavar="N",
                     help="Generations / swarm updates (default: 20). Each "
                          "one costs a predictor pass over the peptides not "
                          "already seen.")
    evp.add_argument("--seed-fasta", metavar="FILE",
                     help="Start from the sequences in this FASTA.")
    evp.add_argument("--seed-peptide", metavar="SEQ",
                     help="Start from mutants of this one peptide.")
    evp.add_argument("--out", "-o", default="results_PEGA/evolve", metavar="PATH",
                     help="Output directory (default: results_PEGA/evolve). "
                          "Holds best.fasta, population.fasta, "
                          "population.tsv and history.tsv.")
    evp.add_argument("--exclude", "-x", nargs="+", metavar="NAME",
                     help="Predictor names to leave out.")
    evp.add_argument("--patience", type=int, default=None, metavar="N",
                     help="Stop after N iterations with no improvement.")
    evp.add_argument("--seed", type=int, default=None, metavar="N",
                     help="Random seed, for a reproducible run.")
    evp.add_argument("--jobs", "-j", type=int, default=1, metavar="N",
                     help="Predictors to run concurrently. Default: 1.")
    evp.add_argument("--selection", default="tournament",
                     choices=["tournament", "proportional", "rank", "elitism", "sus"],
                     help="(GA) Selection operator. Default: tournament.")
    evp.add_argument("--crossover", default="single_point",
                     choices=["single_point", "two_point", "uniform", "cut_and_splice"],
                     help="(GA) Crossover operator. Default: single_point.")
    evp.add_argument("--mutation", default="blosum62_weighted",
                     choices=["blosum62", "blosum62_weighted", "pam30", "pam250",
                              "property", "charge_biased", "random"],
                     help="(GA) Substitution strategy. Default: "
                          "blosum62_weighted — the greedy blosum62 is a fixed "
                          "residue-to-residue map and explores nothing.")
    evp.add_argument("--mutation-rate", type=float, default=0.1, metavar="R",
                     help="(GA) Ceiling on the fraction of positions mutated "
                          "(default: 0.1). Also used when building the "
                          "starting population from a seed.")
    evp.add_argument("--indel-rate", type=float, default=0.0, metavar="R",
                     help="(GA) Probability an offspring gains or loses a "
                          "residue. Default: 0 (fixed length).")
    evp.add_argument("--elitism", type=int, default=2, metavar="N",
                     help="(GA) Individuals carried over untouched (default: 2).")
    evp.add_argument("--reinit", type=float, default=0.0, metavar="R",
                     help="(PSO) Fraction of the worst particles to scatter "
                          "when the swarm collapses. Default: 0.")
    evp.add_argument("--de-strategy", default="rand/1/bin",
                     choices=["rand/1/bin", "best/1/bin", "current-to-best/1/bin"],
                     help="(DE) Mutation strategy. Default: rand/1/bin.")
    evp.add_argument("-q", "--quiet", action="store_true", default=False)

    # validate
    vp = sub.add_parser("validate", help="Validate a FASTA file before scoring.")
    vp.add_argument("--fasta", "-f", required=True, metavar="FILE")
    vp.add_argument("-q", "--quiet", action="store_true", default=False)

    # setup
    ep = sub.add_parser("setup", help="Create conda environments.")
    ep.add_argument("--envs", nargs="+", metavar="NAME")
    ep.add_argument("--no-r", action="store_true", default=False)
    ep.add_argument("--force", action="store_true", default=False)
    ep.add_argument("--status", action="store_true", default=False)
    ep.add_argument("-q", "--quiet", action="store_true", default=False)

    # download-models
    dp = sub.add_parser("download-models", help="Download pre-trained model weights.")
    dp.add_argument("--dir", metavar="PATH", default=None)
    dp.add_argument("--overwrite", action="store_true", default=False)
    dp.add_argument("-q", "--quiet", action="store_true", default=False)

    return parser


_HANDLERS = {
    "list":            cmd_list,
    "score":           cmd_score,
    "screen":          cmd_screen,
    "evolve":          cmd_evolve,
    "validate":        cmd_validate,
    "setup":           cmd_setup,
    "download-models": cmd_download_models,
}


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    sys.exit(_HANDLERS[args.command](args))


if __name__ == "__main__":
    main()
