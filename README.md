# Reasoning Search with Process Reward Models

An evaluation of test-time reasoning strategies for CS 5326 Advanced Generative AI and Agents.

## Approach

The implementation compares greedy decoding, self-consistency and process-reward-guided search. It extracts reasoning steps and answers, judges individual steps, and compares path aggregation strategies.

## Results

The included 50-problem GSM8K evaluation reports 30% accuracy for greedy decoding and 60% for self-consistency with five samples. See [results_summary.json](outputs/results_summary.json) for the complete comparisons and [REPORT.pdf](REPORT.pdf) for the analysis.

## Project layout

- `src/` contains generation, extraction, judging and search.
- `submission_adapter.py` exposes the evaluation interface.
- `run_all.py` runs the benchmark.
- `outputs/` contains evaluation records and audit results.
- `PA3_Kaggle_One_Notebook.ipynb` contains the Kaggle workflow.

## Running

Install dependencies from `requirements.txt`. Full evaluation requires GPU resources for the generator and judge. Run `python run_all.py` in a suitable environment. The original assignment notes are in [docs/assignment-readme.md](docs/assignment-readme.md).
