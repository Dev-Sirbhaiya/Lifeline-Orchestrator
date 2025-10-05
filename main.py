"""
Command‑line interface for training CTG classifiers and fusion.

This script allows running the full pipeline from ingestion through model
training, fusion and RL escalation. It exposes optional flags to choose
"standard" or "high" modes for each agent and to select the RL profile.
Results are printed to stdout and written to ``reports/metrics.json``.
"""
import os
import argparse
from typing import Optional
from agents.ingestion_qc import IngestionQCAgent
from agents.numerics import CTGNumericsAgent
from agents.vision import StripVisionAgent
from agents.audio import AudioAnomalyAgent
from agents.fusion import FusionArbiter
from agents.rl import RLEscalationAgent
from utils.metrics import compute_core_metrics, save_metrics


def main(data_path: str, vision_mode: str, audio_mode: str, numerics_mode: str, rl_profile: str) -> None:
    df, quality = IngestionQCAgent().process(data_path)
    print(f"[QC] rows={len(df)} quality≈{quality.get('overall_quality_score', 0):.2f}")
    num = CTGNumericsAgent(use_synthetic=True, mode=numerics_mode)
    vis = StripVisionAgent(epochs=8, mode=vision_mode)
    aud = AudioAnomalyAgent(epochs=12, mode=audio_mode)
    m_num = num.train(df)
    m_vis = vis.train(df)
    m_aud = aud.train(df)
    proba = {
        "Numeric": num.predict_proba(df),
        "Vision": vis.predict_proba(df),
        "Audio": aud.predict_proba(df),
    }
    perf = {"Numeric": m_num, "Vision": m_vis, "Audio": m_aud}
    fus = FusionArbiter(); fus.fit_weights(perf)
    fused, unc, dis = fus.fuse_proba(proba)
    y_true = df['NSP'].values
    y_pred = fused.argmax(1)
    met = compute_core_metrics(y_true, y_pred)
    print("[FUSED]", met)
    os.makedirs("reports", exist_ok=True)
    save_metrics("reports/metrics.json", met)
    rl = RLEscalationAgent(profile=rl_profile)
    sample = rl.recommend(fused[:10], unc[:10])
    print("[RL sample]", sample[:3])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ctg.xlsx", help="Path to the CTG Excel file")
    ap.add_argument("--vision-mode", choices=["standard", "high"], default="standard", help="Training mode for the vision agent")
    ap.add_argument("--audio-mode", choices=["standard", "high"], default="standard", help="Training mode for the audio agent")
    ap.add_argument("--numerics-mode", choices=["standard", "high"], default="standard", help="Training mode for the numerics agent")
    ap.add_argument("--rl-profile", choices=["original", "conservative", "aggressive"], default="original", help="Escalation policy profile")
    args = ap.parse_args()
    if not os.path.exists(args.data):
        raise FileNotFoundError("Place ctg.xlsx under data/.")
    main(args.data, args.vision_mode, args.audio_mode, args.numerics_mode, args.rl_profile)