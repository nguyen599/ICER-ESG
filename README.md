# ICER: coverage-aware evidence set retrieval

Code for the paper *Coverage-Aware Evidence Set Retrieval for Disclosure Requirements in Long Sustainability
Reports*. Sections, tables and figures numbered S1, S2, ... are in its Supplementary Material.

ICER retrieves evidence for one ESG disclosure requirement from a long report. It treats retrieval as
selecting a *set* of chunks:

1. An LLM decomposes the text of the reporting standard (GRI or ESRS) into weighted aspects, once per indicator.
2. Candidate chunks are scored against every aspect with a calibrated cross-encoder.
3. Greedy maximization of a monotone submodular objective selects the set. The objective combines page-grouped
   aspect coverage with a document-structure prior, under a budget of chunks or tokens.
4. Aspects that stay uncovered are rewritten and re-retrieved. A restart-or-continue rule keeps the greedy
   guarantee on the enlarged candidate pool.

The repository contains the method, every baseline of the paper, the evaluation, the interval estimates and the
per-requirement results of the ESG-CID runs.

Every script documents its arguments in its docstring (`python -I scripts/<stage>/<script>.py --help` for most
of them). Run all commands from the repository root. Scripts add the root to `sys.path` themselves, so
`python -I` (isolated mode) works.

## Installation

Python 3.12 and a CUDA GPU (we used NVIDIA L4).

```bash
pip install -r requirements.txt          # or requirements-lock.txt for the exact versions of the paper's runs
python -I tests/smoke_synthetic.py       # a few seconds on a CPU; exit status 0 when every check passes
```

The smoke test needs no data, models or GPU. On seeded synthetic requirements it checks that the objective is
monotone and submodular, the greedy guarantees under the chunk budget and both token-budget rules (against
exhaustive search), that restart-or-continue never lowers the objective, the certificate and the set metrics, and
it compares the selected sets and objective values with `tests/expected_smoke.json`.

`configs/models.json` lists the checkpoints (Qwen3.5-9B NVFP4, BGE-M3, bge-reranker-v2-m3, gte-large-en-v1.5 at a
fixed revision, Qwen3-Embedding-4B, Gemma-4-12B) with the SHA-256 of their weight files; gte-FT is not
distributed and is rebuilt in step 8. `configs/paper_settings.json` collects the settings of Section S6.

The paper used Qwen3.5-9B, served with vLLM 0.32:

```bash
vllm serve <Qwen3.5-9B checkpoint> --served-model-name qwen35 --port 8000 \
    --kv-cache-dtype fp8 --max-num-seqs 128
```

The scripts disable thinking and request JSON-schema output. For the backbone experiment, serve Gemma-4-12B as
`gemma4`; on T4 GPUs, run `python -I tools/patch_vllm_t4.py` once first. Several replicas can be passed as
`--url http://localhost:8000,http://localhost:8001`.

## Data

The benchmarks are not redistributed here. Download them from their sources and respect their licences.

| Data | Source | Used as |
|---|---|---|
| ESG-CID (CC BY-NC-ND 4.0) | `huggingface.co/datasets/airefinery/esg_cid_retrieval` | `DATA`: local snapshot with `documents/`, `queries/`, `qrels/` |
| ESRS | Commission Delegated Regulation (EU) 2023/2772, XHTML from EUR-Lex | `RAW/esrs/oj_32023R2772.xhtml` |
| GRI Standards | PDFs from globalreporting.org, 2016--2021 versions | `RAW/gri/GRI_<number>_<year>.pdf`, e.g. `GRI_305_2016.pdf` |
| ClimRetrieve | `github.com/tobischimanski/ClimRetrieve` | `scripts/data/prep_ext.py build climr` |
| MMESGBench | `github.com/Zhanglei1103/MMESGBench` | `prep_ext.py mmesg-links`, `fetch_mmesg.py`, `prep_ext.py build mmesg` |
| MMLongBench-Doc | `huggingface.co/datasets/yubo2333/MMLongBench-Doc` | `prep_ext.py build mmlb` |

`data/` holds three small files:

- `tune_reports.csv`: the eight ESG-CID training reports that form the tuning split together with the dev
  reports. Copy it into the output directory before preparing the corpus.
- `index_pages.csv`: the content-index pages removed from the retrieval corpus (split, report, page).
  `scripts/data/esgcid_stats.py` rebuilds this file; the copy is for checking.
- `decompositions/aspects_qwen35_std_s0.json`: the cached indicator decompositions used for all ESG-CID results
  (Qwen3.5-9B, seed 0, merged from three samples). Copying it into the output directory skips the LLM
  decomposition step.

## Notes

- All LLM calls use temperature 0, except the three decomposition samples (temperature 0.7). Batched LLM
  inference is not bit-exact, so rewritten queries, and the sets that depend on them, can differ slightly
  between runs.
- Decomposition, re-retrieval and the reader cache their LLM answers and skip finished work, so an interrupted run
  can be resumed. RAPTOR saves its summary trees; SetR-style and IRCoT-style rerun from the start.

## Citation

## License

The code is released under the Apache License 2.0 (see `LICENSE`). `icer/mmlb_eval_score.py` is the answer
scorer of MMLongBench-Doc (`github.com/mayubo2333/MMLongBench-Doc`, `eval/eval_score.py` at commit `263f15d`,
Apache License 2.0, copyright the MMLongBench-Doc authors), with the changes listed at the top of the file. The datasets and models used in the
experiments keep their own licences; ESG-CID (CC BY-NC-ND 4.0) in particular may not be redistributed in
modified form.
