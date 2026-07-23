# Wind News Signal Pipeline

<p align="center">
  <a href="#license"><img src="https://img.shields.io/badge/license-pending-0E7C66.svg" alt="License"></a> <a href="#paper-or-reference"><img src="https://img.shields.io/badge/paper-reference-1F4E79.svg" alt="Paper or reference"></a> <img src="https://img.shields.io/badge/language-Python-3776AB.svg" alt="Python">
</p>

<p align="center">
  <strong>News ingestion, industry tagging, and signal backtesting for financial text analytics.</strong>
</p>

<p align="center">
  <img src="assets/readme-figure.png" alt="Wind News Signal Pipeline overview" width="100%">
</p>

The overview figure shows the news research flow: ingest articles, normalize text, tag entities and industries, aggregate sentiment signals, backtest them, and export reports.

## Overview

Wind News Signal Pipeline turns news data into structured industry signals. The repository includes conversion utilities, text-factor assets, industry duplicate handling, result folders, and a main script for running the end-to-end process.

## What Is Included

- `主函数.py`: main execution script.
- `convert_pickle.py`: data conversion utility.
- `news_factor`: news-factor construction asset.
- `indus_dup/`: industry duplicate handling resources.
- `results/`: saved backtest or signal outputs.
- `代码结构详细介绍.txt`: local code-structure notes.

## Quick Start

1. `git clone git@github.com:Hik289/wind-news.git`
2. `python -m venv .venv && source .venv/bin/activate`
3. `python -m pip install -U pip numpy pandas scipy matplotlib openpyxl`
4. Configure local data paths, then run `主函数.py` and inspect outputs under `results/`.

## Suggested Workflow

1. Start with the smallest runnable script or notebook listed above.
2. Keep raw data paths and credentials outside the repository.
3. Save generated figures, tables, and reports under the existing result folders.
4. When an experiment becomes stable, record the exact data window, parameters, and command used to reproduce it.

## Repository Map

- `assets/readme-figure.png`: README overview figure.
- Project scripts and notebooks: core research entry points.
- Result or report folders: generated artifacts used for analysis and review.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## License

No explicit license file is included yet. Add one before public reuse, redistribution, or package release.

## Maintenance Notes

- Add a pinned environment file if this project is prepared for external installation.
- Keep large datasets outside Git and document where each script expects them locally.
- Prefer small, named experiment outputs over overwriting shared result files.
