"""Interface en ligne de commande."""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .ingestion import IndexStore, build_source
from .pipeline import run, run_pipeline


def _cmd_run(args: argparse.Namespace) -> int:
    print("Pipeline intelligence matieres premieres")
    result, written = run(args.config, quick=args.quick, verbose=not args.quiet)
    diagnostics = result.diagnostics
    print()
    print(f"Arrete au {diagnostics['as_of']} | {diagnostics['months']} mois "
          f"| {diagnostics['indices']} indices | source {diagnostics['source']}")
    print(f"Ecart net vs budget        : {diagnostics['net_variance_eur'] / 1e6:+.1f} M EUR")
    print(f"Cout CBAM (annee de reference): "
          f"{diagnostics['cbam_cost_reference_year_eur'] / 1e6:.1f} M EUR "
          f"-> {diagnostics['cbam_cost_full_eur'] / 1e6:.1f} M EUR a terme")
    print(f"Skill prix vs marche aleat.: {diagnostics['price_skill_vs_random_walk']:+.3f}")
    print(f"Skill volatilite vs naif   : {diagnostics['volatility_skill_ewma_vs_naive']:+.3f}")
    print(f"Alertes                    : {diagnostics['alerts']}")
    print(f"Redaction                  : {diagnostics['brief_provider']} "
          f"({diagnostics['brief_numbers_checked']} nombres verifies, "
          f"{len(diagnostics['brief_violations'])} sans correspondance)")
    print()
    print(f"Sorties dans {written['brief_markdown'].parent}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    source = build_source(config.ingestion)
    store = IndexStore(config.path("cache_dir"))
    frame = source.fetch(
        config.ingestion["start"], config.ingestion["end"], config.index_names
    )
    store.upsert(frame)
    print(f"Source : {source.name}")
    print(store.coverage().to_string(index=False))
    return 0


def _cmd_brief(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    result = run_pipeline(config, quick=args.quick, verbose=not args.quiet)
    print(result.brief.text)
    return 0


def _cmd_diagnostics(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    result = run_pipeline(config, quick=True, verbose=False)
    print(json.dumps(result.diagnostics, ensure_ascii=False, indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rmi",
        description="Intelligence marche matieres premieres : collecte, analyse, "
                    "impact budgetaire, CBAM et note de synthese.",
    )
    parser.add_argument(
        "--config", default="config/settings.yaml", help="chemin du fichier de configuration"
    )
    parser.add_argument("--quiet", action="store_true", help="masque les etapes")
    subparsers = parser.add_subparsers(dest="command", required=True)

    runner = subparsers.add_parser("run", help="pipeline complet et ecriture des sorties")
    runner.add_argument("--quick", action="store_true", help="backtest reduit")
    runner.set_defaults(func=_cmd_run)

    ingest = subparsers.add_parser("ingest", help="collecte et mise a jour du cache")
    ingest.set_defaults(func=_cmd_ingest)

    brief = subparsers.add_parser("brief", help="affiche la note sans ecrire de fichier")
    brief.add_argument("--quick", action="store_true", help="backtest reduit")
    brief.set_defaults(func=_cmd_brief)

    diag = subparsers.add_parser("diagnostics", help="diagnostics JSON (mode rapide)")
    diag.set_defaults(func=_cmd_diagnostics)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
