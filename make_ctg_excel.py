# utils/make_ctg_excel.py
import logging
from pathlib import Path
from utils.datasets import fetch_ucimlrepo_to_excel

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    out = Path("data") / "ctg.xlsx"
    fetch_ucimlrepo_to_excel(out)
