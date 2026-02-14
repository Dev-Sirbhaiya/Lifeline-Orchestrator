"""
Download the UCI CTG dataset and save it as an Excel file.

This utility script fetches the Cardiotocography dataset from the UCI
Machine Learning Repository and writes it to ``data/ctg.xlsx`` in the
format expected by the ingestion agent.

Usage::

    python make_ctg_excel.py
"""
import logging
from pathlib import Path

import pandas as pd


def fetch_ucimlrepo_to_excel(out_path: Path) -> None:
    """Fetch the CTG dataset from UCI and save as Excel."""
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        raise ImportError("Install ucimlrepo: pip install ucimlrepo")

    logging.info("Fetching CTG dataset from UCI ML Repository…")
    dataset = fetch_ucirepo(id=193)  # Cardiotocography
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out_path, sheet_name="Raw Data", index=False)
    logging.info("Saved %d rows to %s", len(df), out_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    out = Path("data") / "ctg.xlsx"
    fetch_ucimlrepo_to_excel(out)
