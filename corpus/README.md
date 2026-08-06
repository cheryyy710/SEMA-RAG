# Data and retrieval corpus

This directory is the local data root for SEMA-RAG. The repository does **not**
redistribute medical documents, embeddings, or FAISS indexes. They are large
and retain the licenses and download terms of their original providers.

SEMA-RAG evaluates question-only retrieval on five MIRAGE medical QA
benchmarks:

- **MMLU-Med** — medical subjects from MMLU;
- **MedQA-US** — USMLE-style clinical questions;
- **MedMCQA** — Indian medical entrance-exam questions;
- **PubMedQA*** — biomedical research QA with the original abstract context removed;
- **BioASQ-Y/N** — yes/no biomedical literature questions.

`PubMedQA*` denotes the question-only setting used for retrieval experiments,
not the original context-provided task. The two local source collections are:

- **Textbooks** (Jin et al., 2021), reference medical textbooks;
- **StatPearls** (StatPearls Publishing), a broad clinical reference resource.

## Retrieval implementation

Following MedRAG, we retrieve from Textbooks and StatPearls using MedCPT and
FAISS.

The setup follows MedRAG's local-corpus practice (Xiong et al., Findings of
EMNLP 2024):

- Paper: <https://aclanthology.org/2024.findings-emnlp.936/>
- Code: <https://github.com/Teddy-XiongGZ/MedRAG>

## Expected local layout

```text
corpus/
|-- textbooks/index/ncbi/MedCPT-Article-Encoder/faiss.index
|-- textbooks/index/ncbi/MedCPT-Article-Encoder/metadatas.jsonl
|-- statpearls/index/ncbi/MedCPT-Article-Encoder/faiss.index
|-- statpearls/index/ncbi/MedCPT-Article-Encoder/metadatas.jsonl
|-- Textbooks_id2text.json
`-- StatPearls_id2text.json
```

Place authorized corpus files under this directory for development. The
resulting data remains ignored by Git; never commit it without confirming
redistribution rights. The runner expects benchmark
questions and answers supplied separately by the user; they are not bundled
in this repository.
