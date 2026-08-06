# SEMA-RAG: A Self-Evolving Multi-Agent Retrieval-Augmented Generation Framework for Medical Reasoning (Findings of ACL 2026)

Official implementation of our Findings of ACL 2026 paper.

[Paper](https://aclanthology.org/2026.findings-acl.917/)

SEMA-RAG consists of three agents:

1. **I-Agent** interprets the question and builds a clinical schema.
2. **E-Agent** retrieves evidence and refines queries when needed.
3. **A-Agent** adjudicates evidence and produces the final answer.

The implementation uses Textbooks and StatPearls with MedCPT and FAISS for
local retrieval, and supports Ollama Cloud inference.

## Method

![SEMA-RAG method](assets/method.png)

## Main results

Accuracy (%) on five medical QA benchmarks.

![Main experimental results](assets/main_results.png)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

Set your Ollama Cloud credential:

```bash
OLLAMA_API_KEY=your_key
OLLAMA_MODEL=deepseek-v3.1:671b-cloud
```

Set `MEDCPT_QUERY_ENCODER` if the MedCPT query encoder is stored locally.
See [`corpus/README.md`](corpus/README.md) for corpus preparation.

## Running

Prepare question and answer JSONL files, then run:

```bash
python -m sema_rag.runner \
  --questions data/questions.jsonl \
  --answers data/answers.jsonl \
  --corpus-dir corpus \
  --out-dir runs/sema_rag_deepseek \
  --question-ids "1" \
  --model deepseek-v3.1:671b-cloud
```

The default configuration follows the paper: `k=16`, `Tmax=2`, and `m=3`.

## Citation

```bibtex
@inproceedings{huang-etal-2026-sema,
  title={SEMA-RAG: A Self-Evolving Multi-Agent Retrieval-Augmented Generation Framework for Medical Reasoning},
  author={Huang, Yongfeng and Chen, Ruiying and Cheng, James},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2026},
  pages={18423--18442}, year={2026},
  doi={10.18653/v1/2026.findings-acl.917}
}
```
