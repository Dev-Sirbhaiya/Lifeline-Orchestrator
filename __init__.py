"""
Top‑level package initialization for the Lifeline V2 project.

This package exposes the core agent classes and utilities so that downstream
modules (CLI, Streamlit interface, etc.) can import them from a single
namespace. Keeping a clean `__all__` helps auto‑completion and avoids
exporting internal helpers unintentionally.

Exposed classes:
  - IngestionQCAgent: performs quality control and schema normalization for the CTG dataset.
  - CTGNumericsAgent: tabular classifier for CTG data with optional synthetic augmentation.
  - StripVisionAgent: CNN‑based classifier that converts CTG features into strip images.
  - AudioAnomalyAgent: CNN + feature fusion network for realistic FHR audio.
  - FusionArbiter: simple rule‑based probability fusion of multiple agents.
  - StackingFusionArbiter: learned meta‑classifier that fuses agent outputs with optional weighting.
  - RLEscalationAgent: reinforcement‑learning policy for triage actions with configurable profiles.
  - SyntheticRLController: reinforcement‑learning controller for deciding when to augment data.

See individual module docstrings for more details.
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