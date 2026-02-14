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

from agents.ingestion_qc import IngestionQCAgent
from agents.numerics import CTGNumericsAgent
from agents.vision import StripVisionAgent
from agents.audio import AudioAnomalyAgent
from agents.fusion import FusionArbiter, StackingFusionArbiter
from agents.rl import RLEscalationAgent, SyntheticRLController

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