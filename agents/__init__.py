"""
Agent modules for the Lifeline CTG orchestration system.

Each agent encapsulates a distinct modality or decision-making component:

* :class:`IngestionQCAgent` — data loading, validation and quality control.
* :class:`CTGNumericsAgent` — tabular gradient-boosting classifier.
* :class:`StripVisionAgent` — CNN classifier operating on synthesised CTG strip images.
* :class:`AudioAnomalyAgent` — 1-D CNN classifier on synthesised FHR audio.
* :class:`FusionArbiter` / :class:`StackingFusionArbiter` — multi-agent fusion strategies.
* :class:`RLEscalationAgent` / :class:`SyntheticRLController` — RL-based escalation and augmentation policies.
"""

from .ingestion_qc import IngestionQCAgent
from .numerics import CTGNumericsAgent
from .vision import StripVisionAgent
from .audio import AudioAnomalyAgent
from .fusion import FusionArbiter, StackingFusionArbiter
from .rl import RLEscalationAgent, SyntheticRLController

__all__ = [
    "IngestionQCAgent",
    "CTGNumericsAgent",
    "StripVisionAgent",
    "AudioAnomalyAgent",
    "FusionArbiter",
    "StackingFusionArbiter",
    "RLEscalationAgent",
    "SyntheticRLController",
]
