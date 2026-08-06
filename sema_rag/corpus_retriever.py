import os
import json
import faiss
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import torch
from transformers import AutoModel, AutoTokenizer
import threading


CORPUS_GROUPS = {
    "textbooks": ["textbooks"],
    "statpearls": ["statpearls"],
    "medtext": ["textbooks", "statpearls"],
}


class SingleCorpusMedCPTRetriever:
    """FAISS-based retriever over a single sub-corpus (e.g., textbooks or statpearls)."""
    def __init__(self, corpus_dir: str, sub_corpus: str):
        self.corpus_dir = corpus_dir
        self.sub_corpus = sub_corpus

        index_root = os.path.join(
            corpus_dir, sub_corpus, "index", "ncbi", "MedCPT-Article-Encoder"
        )
        faiss_index_path = os.path.join(index_root, "faiss.index")
        metadatas_path = os.path.join(index_root, "metadatas.jsonl")

        if not os.path.exists(faiss_index_path):
            raise FileNotFoundError(f"FAISS index file not found: {faiss_index_path}")
        self.index = faiss.read_index(faiss_index_path)

        if not os.path.exists(metadatas_path):
            raise FileNotFoundError(f"Metadata file not found: {metadatas_path}")
        with open(metadatas_path, "r", encoding="utf-8") as f:
            self.metadatas = [json.loads(line.strip()) for line in f if line.strip()]

        id2text_files = {
            "textbooks": "Textbooks_id2text.json",
            "statpearls": "StatPearls_id2text.json",
        }
        cache_path = os.path.join(corpus_dir, id2text_files.get(sub_corpus, ""))
        self.doc_cache: Dict[str, Dict[str, Any]] = {}
        # Some corpora store doc ids with a prefix (e.g., "statpearls_NBK...\\article-901_0")
        # while FAISS metadatas may only keep the short form ("article-901" + index).
        # Build an alias map from short_id -> full_id for robust cache hits.
        self._shortid_to_fullid: Dict[str, str] = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                id2text = json.load(f)
            for doc_id, content in id2text.items():
                # Normalize cached payload: may be a plain string or a dict with {id,title,content}.
                title = "Unknown"
                body = content
                if isinstance(content, dict):
                    title = content.get("title") or title
                    body = content.get("content") if content.get("content") is not None else content
                elif isinstance(content, str):
                    # best effort: derive a readable title from id
                    title = doc_id.split("_")[0] if "_" in doc_id else "Unknown"

                self.doc_cache[doc_id] = {
                    "id": doc_id,
                    "title": title,
                    "content": body,
                }
                # Alias: last path segment after slash/backslash.
                try:
                    short_id = str(doc_id).replace("/", "\\").split("\\")[-1]
                    if short_id and short_id not in self._shortid_to_fullid:
                        self._shortid_to_fullid[short_id] = doc_id
                except Exception:
                    pass

        # For StatPearls: cache the chunk directory path for direct file access
        self._chunk_dir = None
        if sub_corpus == "statpearls":
            self._chunk_dir = os.path.join(corpus_dir, sub_corpus, "chunk")

    def _load_statpearls_chunk(self, source: str, index: int) -> Optional[Dict[str, Any]]:
        """Load a specific StatPearls chunk directly from source file by line index."""
        if not self._chunk_dir:
            return None
        
        file_path = os.path.join(self._chunk_dir, f"{source}.jsonl")
        if not os.path.exists(file_path):
            return None
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i == index:
                        item = json.loads(line.strip())
                        return {
                            "id": item.get("id", f"{source}_{index}"),
                            "title": item.get("title", "Unknown"),
                            "content": item.get("content", ""),
                        }
            return None
        except Exception as e:
            import sys
            print(f"[Warning] Failed to load StatPearls chunk {source}:{index}: {e}", file=sys.stderr)
            return None

    def retrieve(
        self, query_embed: np.ndarray, k: int = 16
    ) -> Tuple[List[Dict[str, Any]], List[float]]:
        """Return top-k documents and comparable FAISS similarity scores.
        
        L2 distances are negated; inner-product similarities are unchanged:
        - METRIC_L2: negate raw distances (smaller distance becomes better).
        - METRIC_INNER_PRODUCT: keep raw similarities (larger is better).
        """
        raw_search_output, indices = self.index.search(query_embed, k)
        raw_scores_list = raw_search_output[0].tolist()
        indices = indices[0].tolist()

        # Determine metric type and convert scores accordingly
        metric_type = getattr(self.index, 'metric_type', None)
        if metric_type is None:
            # Fallback: check if it's an HNSW index with quantizer
            if hasattr(self.index, 'quantizer'):
                metric_type = getattr(self.index.quantizer, 'metric_type', 0)
            else:
                metric_type = 0  # Default to L2
        
        # Convert raw scores to final scores based on metric type
        if metric_type == faiss.METRIC_L2:
            # L2: smaller distances = more similar, so negate
            scores = [-s for s in raw_scores_list]
        elif metric_type == faiss.METRIC_INNER_PRODUCT:
            # IP: larger values = more similar, use as-is
            scores = list(raw_scores_list)
        else:
            # Unknown metric, try negating anyway
            scores = [-s for s in raw_scores_list]

        docs: List[Dict[str, Any]] = []
        valid_scores: List[float] = []

        for score, idx in zip(scores, indices):
            if idx == -1 or idx >= len(self.metadatas):
                continue
            metadata = self.metadatas[idx]
            
            # Special handling for StatPearls: load chunk directly from file
            if self.sub_corpus == "statpearls":
                chunk_data = self._load_statpearls_chunk(metadata["source"], metadata["index"])
                if chunk_data:
                    chunk_data["source_corpus"] = self.sub_corpus
                    docs.append(chunk_data)
                    valid_scores.append(float(score))
                continue
            
            # Textbooks: use cache-based approach
            doc_id_short = f"{metadata['source']}_{metadata['index']}"
            # Prefer exact cache hit; otherwise try alias mapping to full doc ids.
            doc_id = doc_id_short
            if self.doc_cache and doc_id not in self.doc_cache:
                mapped = self._shortid_to_fullid.get(doc_id_short)
                if mapped:
                    doc_id = mapped

            if self.doc_cache and doc_id in self.doc_cache:
                doc = self.doc_cache[doc_id].copy()
            else:
                doc = {
                    "id": doc_id,
                    "title": metadata.get("source", "Unknown"),
                    "content": f"Document ID: {doc_id}",
                }
            doc["source_corpus"] = self.sub_corpus
            docs.append(doc)
            valid_scores.append(float(score))

        return docs, valid_scores


class HybridMedTextRetriever:
    """Hybrid retriever over multiple sub-corpora using a shared MedCPT query encoder."""
    def __init__(
        self,
        corpus_dir: str = "./corpus",
        corpus_group: str = "medtext",
        query_max_length: int = 512,
    ):
        self.corpus_dir = corpus_dir
        corpus_group = (corpus_group or "medtext").lower()
        if corpus_group not in CORPUS_GROUPS:
            raise ValueError(
                f"Unknown corpus group: {corpus_group}, valid: {list(CORPUS_GROUPS.keys())}"
            )

        self.corpus_group = corpus_group
        self.sub_corpora = CORPUS_GROUPS[corpus_group]
        self.query_max_length = max(1, int(query_max_length))

        MODEL_DIR = os.getenv("MEDCPT_QUERY_ENCODER", "MedCPT/MedCPT-Query-Encoder")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Use the official HF format model and [CLS] pooling (as recommended by MedCPT).
        # This avoids sentence-transformers auto-wrapping warnings (mean pooling) and keeps embeddings consistent.
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModel.from_pretrained(MODEL_DIR).to(self.device)
        self.model.eval()

        self.retrievers: List[SingleCorpusMedCPTRetriever] = [
            SingleCorpusMedCPTRetriever(corpus_dir, sub) for sub in self.sub_corpora
        ]
        metric_types = {
            int(retriever.index.metric_type) for retriever in self.retrievers
        }
        if len(metric_types) > 1:
            raise ValueError(
                "Cannot merge raw retrieval scores from indexes with different "
                f"FAISS metrics: {sorted(metric_types)}"
            )

    def _encode_query(self, query: str) -> np.ndarray:
        encoded = self.tokenizer(
            [query],
            truncation=True,
            padding=True,
            return_tensors="pt",
            max_length=self.query_max_length,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            out = self.model(**encoded)
            # [CLS] representation as recommended by MedCPT README
            emb_t = out.last_hidden_state[:, 0, :]
        emb = emb_t.detach().cpu().numpy()
        if emb.dtype != np.float32:
            emb = emb.astype(np.float32, copy=False)
        return emb

    def retrieve(self, query: str, k: int = 16) -> Tuple[List[Dict[str, Any]], List[float]]:
        """Retrieve top-k documents across all sub-corpora by merging and global raw score sorting."""
        try:
            query_embed = self._encode_query(query)
            all_docs: List[Dict[str, Any]] = []
            all_scores: List[float] = []

            # 1. Merge results from all retrievers (concatenate)
            for retriever in self.retrievers:
                docs, scores = retriever.retrieve(query_embed, k=k)
                all_docs.extend(docs)
                all_scores.extend(scores)

            if not all_docs:
                return [], []

            # 1.5. Deduplication by document ID (keep highest score for each id)
            seen_ids: Dict[str, int] = {}  # id -> index in all_docs
            for i, doc in enumerate(all_docs):
                doc_id = doc.get("id")
                if doc_id not in seen_ids or all_scores[i] > all_scores[seen_ids[doc_id]]:
                    seen_ids[doc_id] = i
            
            # Keep only unique documents (with highest scores)
            valid_indices = list(seen_ids.values())
            all_docs = [all_docs[i] for i in valid_indices]
            all_scores = [all_scores[i] for i in valid_indices]

            # 2. Global sort by raw score (no per-corpus normalization)
            order = np.argsort(all_scores)[::-1]
            top_docs = [all_docs[i] for i in order[:k]]
            top_scores = [float(all_scores[i]) for i in order[:k]]
            return top_docs, top_scores
        except Exception as e:
            import sys
            print(f"[Hybrid] Error during hybrid retrieval: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return [], []

    def search_medical_knowledge(self, query: str, max_results: int = 16) -> List[Dict[str, Any]]:
        docs, scores = self.retrieve(query, k=max_results)

        results: List[Dict[str, Any]] = []
        for i, (doc, score) in enumerate(zip(docs, scores)):
            content = doc.get("content", "")
            if isinstance(content, dict):
                content = str(content)

            result = {
                "rank": i + 1,
                "title": doc.get("title", ""),
                "content": content,
                "relevance_score": score,
                "source_id": doc.get("id", ""),
                "source_type": "medical_corpus",
                "url": f"local://corpus/{doc.get('id', '')}",
            }
            results.append(result)

        return results


_global_retriever: Optional[object] = None
_global_retriever_lock = threading.Lock()


def get_corpus_retriever(corpus_dir: str = "./corpus"):
    global _global_retriever

    if _global_retriever is not None:
        return _global_retriever

    # LangGraph fans out web_research calls; protect one-time initialization.
    with _global_retriever_lock:
        if _global_retriever is not None:
            return _global_retriever
        group = "medtext"
        _global_retriever = HybridMedTextRetriever(corpus_dir, corpus_group=group)
        return _global_retriever
