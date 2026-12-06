# Gen-AI Assignment 2

This repository contains two related Gen-AI systems:

1. **Part A: Multimodal RAG for Banking and Finance** - indexes financial reports, presentations, tables, and OCR text, then answers domain questions with citations and guardrails.
2. **Part B: Versioned Prompt Registry** - manages prompt versions, typed schemas, model-specific parameters, golden-set evaluation, and model migration checks.

## Repository Layout

```text
Gen-AI-assignment 2/
├── part_a_multimodal_rag/
│   ├── mmrag/               # ingestion, chunking, embeddings, retrieval, memory, and LLM pipeline
│   ├── scripts/run.py       # Part A experiment runner
│   ├── ontology/            # ontology used for routing and metadata filtering
│   ├── artifacts/           # generated indexes, chunks, caches, and experiment results
│   └── requirements.txt
├── part_b_prompt_registry/
│   ├── registry/            # versioned YAML prompt definitions
│   ├── schemas/             # Pydantic input/output schemas
│   ├── models/              # OpenAI-compatible model client
│   ├── eval/                # evaluation results and report generator
│   ├── data/                # golden-set source/build scripts
│   └── notebooks/           # Colab notebook
├── financial files/         # banking and financial source documents
├── architecture_diagrams/   # high- and low-level architecture diagrams
└── ollama_models/           # local Ollama model data
```

## Practical Requirements

- Windows 10/11
- Python 3.10 or newer
- Ollama or another OpenAI-compatible local model server for live inference
- Tesseract OCR for OCR extraction
- Internet access for installing dependencies and downloading source documents

For GPU acceleration, ensure the selected PyTorch and Ollama installations are compatible with the available NVIDIA or AMD GPU.

## Part A Setup

Create and activate a virtual environment:

```powershell
cd "C:\Users\mekhl\Downloads\Gen-AI-assignment 2"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r "part_a_multimodal_rag\requirements.txt"
python -m pip install requests
```

Install Tesseract OCR and make sure `tesseract.exe` is on `PATH`.

The Part A runner expects a `part_a_multimodal_rag\config.yaml` file containing paths, parsing options, embeddings, retrieval, and LLM settings. If that file is not available, generate or restore it before running live experiments.

Run the existing experiment and query commands from the Part A directory:

```powershell
cd "C:\Users\mekhl\Downloads\Gen-AI-assignment 2\part_a_multimodal_rag"
python scripts/run.py ingest
python scripts/run.py e2
python scripts/run.py e5 --judge
python scripts/run.py e6
python scripts/run.py e8 --iterations 4
python scripts/run.py e9
python scripts/run.py report
python scripts/run.py ask "What was the gross NPA ratio in FY24?"
```

Use `--mock` for a no-model smoke test:

```powershell
python scripts/run.py e9 --mock
python scripts/run.py ask "What was the capital adequacy ratio?" --mock
```

Other supported experiments include:

```text
ingest/e1  Document parsing, chunking, indexing, and inventory
e2         Chunking and embedding configurations
e3         Text-only, hybrid, and metadata-aware retrieval
e4         Multi-turn memory
e5         Golden-set evaluation
e6         Consistency, latency, guardrail, DoS, and token tests
e7         Prompt ablations
e8         Prompt optimization
e9         Guardrails and ontology tests
ask/e10    Interactive or single-question inference
report     Consolidated Part A report
```

## Part B Setup

Part B requires Python packages used by the registry and evaluation scripts:

```powershell
cd "C:\Users\mekhl\Downloads\Gen-AI-assignment 2"
python -m pip install pyyaml jinja2 pydantic openai
```

Build the golden set:

```powershell
cd "C:\Users\mekhl\Downloads\Gen-AI-assignment 2\part_b_prompt_registry"
python data/build_golden.py
```

List registered prompt versions:

```powershell
python registry/registry.py
```

Generate the evaluation comparison report from existing or newly produced run summaries:

```powershell
python eval/compare.py
python eval/compare.py --baseline qwen2.5-7b-instruct --candidate gpt-oss-20b
```

The model client expects `part_b_prompt_registry\models\config.yaml`. Add the base URLs, API keys, model names, timeout, and provider settings for the Ollama or OpenAI-compatible endpoints you use.

## Existing Evaluation Artifacts

Generated outputs are already available in:

- `part_a_multimodal_rag\artifacts\results\`
- `part_b_prompt_registry\eval\results\`
- `part_b_prompt_registry\eval\results\leaderboard.csv`

For example, the repository includes Part A evidence for chunking and embedding tests, prompt optimization, guardrails, ontology routing, consistency, and latency. Part B contains result summaries for isolated prompt/model evaluation runs.

## Source Corpus

The `financial files` directory contains banking, RBI, and financial-services documents. Use the corpus downloader for a configured source list:

```powershell
cd "C:\Users\mekhl\Downloads\Gen-AI-assignment 2\part_a_multimodal_rag"
python scripts/download_corpus.py --check
```

For new downloads, restore or create `config.yaml` and add the source list at `corpus\sources.csv` if it is not present.

## Notes

- Review generated artifacts before relying on model answers.
- Keep source documents and model outputs separate from secrets or credentials.
- Do not commit API keys or private endpoint credentials.

## Ignore

.venv/
__pycache__/
*.pyc
*.pyo
.env
*.log
ollama_models/
