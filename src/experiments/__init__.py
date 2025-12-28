"""
Experiment orchestration framework for systematic INR robustness studies.

This package provides tools for:
- Defining experiment suites via YAML configurations
- Orchestrating batches of experiments with progress tracking
- Aggregating results into centralized CSV databases
- Managing INR configurations for ablation studies
"""

from .inr_config_manager import INRConfig, INRConfigManager
from .results_collector import ResultsCollector
from .suite_runner import ExperimentConfig, ExperimentSuite, ProgressTracker

__all__ = [
    "INRConfig",
    "INRConfigManager",
    "ResultsCollector",
    "ExperimentConfig",
    "ExperimentSuite",
    "ProgressTracker",
]
