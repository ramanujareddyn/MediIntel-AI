from .benchmark import benchmark_models, evaluate_reference_model, load_heart_dataset
from .metrics import evaluate
from .report import (
    benchmark_against_existing_systems,
    build_ablation_study,
    generate_research_report,
    FIGURE_CHECKLIST,
    PAPER_STRUCTURE,
)
from .publication import (
    analyze_subgroups,
    bootstrap_confidence_intervals,
    build_dataset_card,
    build_model_card,
    build_publication_markdown,
    build_reproducibility_manifest,
    calibration_summary,
    generate_publication_pack,
)

__all__ = [
    "benchmark_models",
    "evaluate_reference_model",
    "load_heart_dataset",
    "evaluate",
    "benchmark_against_existing_systems",
    "build_ablation_study",
    "generate_research_report",
    "FIGURE_CHECKLIST",
    "PAPER_STRUCTURE",
    "analyze_subgroups",
    "bootstrap_confidence_intervals",
    "build_dataset_card",
    "build_model_card",
    "build_publication_markdown",
    "build_reproducibility_manifest",
    "calibration_summary",
    "generate_publication_pack",
]
