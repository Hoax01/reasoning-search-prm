# Reasoning Search with Process Reward Models

An evaluation of test-time reasoning strategies.

## Setup and running

Use Python 3.11 or newer. Install a compatible PyTorch build for your CUDA environment, then install the remaining dependencies.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell instead
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py --help
```

The included `outputs/per_problem.jsonl` contains the completed benchmark. Running `python run_all.py` resumes from it and regenerates summary files. For a fresh experiment, work in a separate copy and run `python run_all.py --no-resume`. This flag removes the existing per-problem checkpoint in that copy.

Fresh evaluation downloads Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct from Hugging Face. The script requires two CUDA GPUs with at least 4 and 7 GiB respectively, or one with at least 12 GiB. The judge uses 4-bit quantization. The Kaggle notebook provides the original GPU workflow.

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

Install dependencies from `requirements.txt`. Full evaluation requires GPU resources for the generator and judge. Run `python run_all.py` in a suitable environment. Additional implementation notes are in [docs/assignment-readme.md](docs/assignment-readme.md).

