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

**Figure 1.** The overview figure shows the news research flow: ingest articles, normalize text, tag entities and industries, aggregate sentiment signals, backtest them, and export reports.

## Scope

This repository is organized as a conference-style research artifact for news ingestion, signal construction, and backtest reporting. Wind News Signal Pipeline turns news data into structured industry signals. The repository includes conversion utilities, text-factor assets, industry duplicate handling, result folders, and a main script for running the end-to-end process.

The README is structured for fast inspection by reviewers and future collaborators: it states the artifact scope, the main entry points, the reproduction path, and the outputs that should be checked after a run.

## Artifact Contents

| Component | Role |
| --- | --- |
| `主函数.py` | main execution script. |
| `convert_pickle.py` | data conversion utility. |
| `news_factor` | news-factor construction asset. |
| `indus_dup/` | industry duplicate handling resources. |
| `results/` | saved backtest or signal outputs. |
| `代码结构详细介绍.txt` | local code-structure notes. |

## Reproduction Guide

1. `git clone git@github.com:Hik289/wind-news.git`
2. `python -m venv .venv && source .venv/bin/activate`
3. `python -m pip install -U pip numpy pandas scipy matplotlib openpyxl`
4. Configure local data paths, then run `主函数.py` and inspect outputs under `results/`.

For a full rerun, record the data window, random seed, software versions, machine type, and command used for each experiment. Keep raw datasets outside Git unless they are small public fixtures.

## Experimental Workflow

| Stage | What to Check |
| --- | --- |
| Setup | Confirm local data paths, environment packages, and any MATLAB or notebook paths before running experiments. |
| Run | Execute the smallest script or notebook first, then scale to the full experiment once outputs match expectations. |
| Inspect | Compare generated figures, logs, tables, and saved result folders against the intended analysis. |
| Extend | Add new experiments as separate scripts or notebooks with explicit names instead of overwriting existing artifacts. |

## Expected Outputs

- Recreated figures, tables, notebooks, reports, or saved result files from the listed entry points.
- A clear mapping from each experiment command to its generated output location.
- Updated notes when a script depends on local data, private paths, or external software.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## Citation

If this repository supports academic work, cite the linked paper when available. Otherwise cite the repository version used in your experiment.

```bibtex
@misc{wind_news_artifact_2026,
  title = {{Wind News Signal Pipeline}},
  author = {Hik289},
  year = {2026},
  howpublished = {\url{https://github.com/Hik289/wind-news}},
  note = {Research artifact}
}
```

## License

No explicit license file is included yet. Add one before public reuse, redistribution, or package release.

## Reviewer Notes

| Item | Status |
| --- | --- |
| Code | Included in this repository. |
| Data | Expected to be configured locally unless a small fixture is committed. |
| Environment | Base dependencies are listed in the reproduction guide; pin a lockfile for archival release. |
| Results | Store generated artifacts under the existing result, report, log, or output folders. |
