"""Run the published SEMA-RAG inference protocol on user-provided QA data.

The adapter implements the paper's three-agent pipeline:

1. I-Agent maps the question to a clinical schema.
2. E-Agent performs sufficiency-driven local MedCPT retrieval.
3. A-Agent adjudicates the accumulated evidence and selects one MCQ label.

There is no Web retrieval, long-term memory, answer feedback, or parameter
update. All three roles share one model and differ only by their published
role prompts and temperatures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sema_rag.corpus_retriever import HybridMedTextRetriever  # noqa: E402
from sema_rag.ollama_client import (  # noqa: E402
    OllamaChatModel,
    get_token_counter,
    reset_token_counter,
)
from sema_rag.llm_call import call  # noqa: E402
from sema_rag.prompts import (  # noqa: E402
    A_AGENT_ADJUDICATOR_PROMPT,
    A_AGENT_ANSWER_PROMPT,
    E_AGENT_PROMPT,
    I_AGENT_PROMPT,
)
def classify_failure(text: str) -> str:
    value = str(text).lower()
    if any(x in value for x in ("401", "403", "unauthorized", "forbidden", "invalid api key")):
        return "auth"
    if any(x in value for x in ("429", "rate limit", "quota")):
        return "quota"
    if any(x in value for x in ("timeout", "connection error", "service unavailable", "502", "503", "504")):
        return "network"
    return "model_output"


CHOICES = {"A", "B", "C", "D"}
FINAL_PATTERN = re.compile(r"(?i)\bFinal\s+Answer\s*:\s*\[?\s*([A-D])\s*\]?")
PAPER_T_MAX = 2
PAPER_TOP_K = 16
PAPER_MAX_QUERIES = 3
PAPER_IE_TEMPERATURE = 1.0
PAPER_A_TEMPERATURE = 0.0
PAPER_ID = "2026.findings-acl.917"
PAPER_URL = "https://aclanthology.org/2026.findings-acl.917/"
USAGE_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "calls",
    "failed_calls",
)


class ModelOutputError(RuntimeError):
    """Raised when a role response violates its published output contract."""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_ids(raw: str, total: int, start: int, count: int) -> list[int]:
    if raw.strip():
        ids = [int(item.strip()) for item in raw.split(",") if item.strip()]
    else:
        stop = min(total, start - 1 + max(0, count))
        ids = list(range(start, stop + 1))
    if len(ids) != len(set(ids)) or any(item < 1 or item > total for item in ids):
        raise ValueError("Question ids must be unique and within the dataset")
    return ids


def parse_json_object(raw: str, stage: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, re.I)
    if fenced:
        text = fenced.group(1)
    else:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            text = match.group(0)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelOutputError(f"{stage} returned invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ModelOutputError(f"{stage} returned a non-object JSON value")
    return value


def clean_string_list(value: Any, limit: int | None = None) -> list[str]:
    if not isinstance(value, list):
        return []
    output: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item or "").strip()
        key = text.casefold()
        if not text or key in seen:
            continue
        seen.add(key)
        output.append(text)
        if limit is not None and len(output) >= limit:
            break
    return output


def validate_schema(raw: str) -> dict[str, Any]:
    value = parse_json_object(raw, "I-Agent")
    schema = {
        "intent": str(value.get("intent") or "").strip(),
        "entities": clean_string_list(value.get("entities")),
        "constraints": clean_string_list(value.get("constraints")),
        "q_init": str(value.get("q_init") or "").strip(),
    }
    if not schema["intent"] or not schema["q_init"]:
        raise ModelOutputError("I-Agent schema is missing intent or q_init")
    return schema


def linearize_schema(schema: dict[str, Any]) -> str:
    fields = [
        str(schema["q_init"]).strip(),
        str(schema["intent"]).strip(),
        ", ".join(schema["entities"]),
        ", ".join(schema["constraints"]),
    ]
    return "; ".join(value for value in fields if value)


def validate_explorer(raw: str, max_queries: int) -> dict[str, Any]:
    value = parse_json_object(raw, "E-Agent")
    try:
        sufficiency = int(value.get("sufficiency"))
    except (TypeError, ValueError) as exc:
        raise ModelOutputError("E-Agent sufficiency must be 0 or 1") from exc
    if sufficiency not in {0, 1}:
        raise ModelOutputError("E-Agent sufficiency must be 0 or 1")
    queries = clean_string_list(value.get("queries"), limit=max_queries)
    gap = str(value.get("gap") or "").strip()
    if sufficiency == 1:
        gap = "N/A"
        queries = []
    elif not gap:
        raise ModelOutputError(
            "E-Agent insufficient decision is missing a gap"
        )
    return {"sufficiency": sufficiency, "gap": gap, "queries": queries}


def validate_report(raw: str) -> dict[str, Any]:
    value = parse_json_object(raw, "A-Agent adjudicator")
    required = {
        "question_focus",
        "key_supporting_evidence",
        "key_conflicting_or_limiting_evidence",
        "evidence_synthesis",
    }
    if not required.issubset(value):
        missing = sorted(required - value.keys())
        raise ModelOutputError(f"A-Agent report is missing fields: {missing}")
    if not isinstance(value["key_supporting_evidence"], list):
        raise ModelOutputError(
            "A-Agent key_supporting_evidence must be a list"
        )
    if not isinstance(value["key_conflicting_or_limiting_evidence"], list):
        raise ModelOutputError(
            "A-Agent key_conflicting_or_limiting_evidence must be a list"
        )
    return value


def parse_final_choice(raw: str) -> str:
    match = FINAL_PATTERN.search(str(raw or ""))
    return match.group(1).upper() if match else ""


def empty_usage() -> dict[str, int]:
    return {field: 0 for field in USAGE_FIELDS}


def usage_delta(
    before: dict[str, int],
    after: dict[str, int],
) -> dict[str, int]:
    return {
        field: max(0, int(after.get(field, 0)) - int(before.get(field, 0)))
        for field in USAGE_FIELDS
    }


def add_usage(
    total: dict[str, int],
    increment: dict[str, int],
) -> None:
    for field in USAGE_FIELDS:
        total[field] = int(total.get(field, 0)) + int(
            increment.get(field, 0)
        )


def call_validated(
    llm: OllamaChatModel,
    prompt: str,
    validator: Callable[[str], Any],
    stage: str,
    max_retries: int,
    accepted_usage: dict[str, int],
    retry_errors: list[dict[str, Any]],
) -> tuple[str, Any]:
    """Retry only malformed role output and bill only the accepted response."""
    attempts = max(1, int(max_retries) + 1)
    last_error: ModelOutputError | None = None
    for attempt in range(1, attempts + 1):
        before = get_token_counter()
        raw = call(llm, prompt)
        after = get_token_counter()
        try:
            parsed = validator(raw)
        except ModelOutputError as exc:
            last_error = exc
            retry_errors.append(
                {
                    "stage": stage,
                    "attempt": attempt,
                    "failure_class": "model_output",
                    "failure_reason": str(exc)[:500],
                }
            )
            continue
        add_usage(accepted_usage, usage_delta(before, after))
        return raw, parsed
    raise ModelOutputError(
        f"{stage} failed its output contract after {attempts} attempts: "
        f"{last_error}"
    )


def validate_final_answer(raw: str) -> str:
    predicted = parse_final_choice(raw)
    if predicted not in CHOICES:
        raise ModelOutputError("model output has no valid final label")
    return predicted


def audit_report_citations(
    report: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    evidence_ids = {str(item["id"]) for item in evidence}
    references: list[str] = []
    for field in (
        "key_supporting_evidence",
        "key_conflicting_or_limiting_evidence",
    ):
        for item in report.get(field, []):
            if not isinstance(item, dict):
                continue
            references.extend(
                str(value).strip()
                for value in item.get("source_ids", [])
                if str(value).strip()
            )
    invalid = sorted(
        {
            reference
            for reference in references
            if reference not in evidence_ids
            and not (
                reference.isdigit()
                and 1 <= int(reference) <= len(evidence)
            )
        }
    )
    return {
        "reference_count": len(references),
        "valid_reference_count": len(references)
        - sum(reference in invalid for reference in references),
        "invalid_references": invalid,
        "all_references_valid": not invalid,
    }


def evidence_summaries(evidence: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for index, item in enumerate(evidence, 1):
        blocks.append(
            f"[{index}] Source ID: {item['id']}\n"
            f"Title: {item.get('title', '')}\n"
            f"Corpus: {item.get('source_corpus', '')}\n"
            f"Content: {item.get('content', '')}"
        )
    return "\n\n".join(blocks)


def retrieve_round(
    retriever: HybridMedTextRetriever,
    queries: list[str],
    top_k: int,
    evidence_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    round_retrievals: list[dict[str, Any]] = []
    for query in queries:
        docs, scores = retriever.retrieve(query, k=top_k)
        returned_ids: list[str] = []
        for rank, (doc, score) in enumerate(zip(docs, scores), 1):
            doc_id = str(doc.get("id") or f"{query}:{rank}")
            returned_ids.append(doc_id)
            if doc_id not in evidence_by_id:
                evidence_by_id[doc_id] = {
                    "id": doc_id,
                    "title": str(doc.get("title") or ""),
                    "content": str(doc.get("content") or ""),
                    "source_corpus": str(doc.get("source_corpus") or ""),
                    "first_query": query,
                    "first_rank": rank,
                    "retrieval_score": float(score),
                }
        round_retrievals.append({"query": query, "document_ids": returned_ids})
    return round_retrievals


def make_llm(
    args: argparse.Namespace,
    key: str,
    temperature: float,
) -> OllamaChatModel:
    return OllamaChatModel(
        model=args.model,
        host=args.host,
        api_key=key,
        temperature=temperature,
        reasoning_effort="off",
        max_tokens=args.max_tokens,
    )


def run_one(
    record: dict[str, Any],
    retriever: HybridMedTextRetriever,
    args: argparse.Namespace,
    key: str,
) -> dict[str, Any]:
    question = str(record["question"])
    ie_llm = make_llm(args, key, PAPER_IE_TEMPERATURE)
    a_llm = make_llm(args, key, PAPER_A_TEMPERATURE)
    accepted_usage = empty_usage()
    stage_retry_errors: list[dict[str, Any]] = []

    raw_schema, schema = call_validated(
        ie_llm,
        I_AGENT_PROMPT.format(research_topic=question),
        validate_schema,
        "I-Agent",
        args.stage_output_retries,
        accepted_usage,
        stage_retry_errors,
    )
    current_queries = [linearize_schema(schema)]
    evidence_by_id: dict[str, dict[str, Any]] = {}
    trajectory: list[dict[str, Any]] = []

    for round_index in range(1, args.max_iterations + 1):
        round_retrievals = retrieve_round(
            retriever,
            current_queries,
            args.k,
            evidence_by_id,
        )
        evidence = list(evidence_by_id.values())
        raw_explorer, explorer = call_validated(
            ie_llm,
            E_AGENT_PROMPT.format(
                clinical_schema=json.dumps(schema, ensure_ascii=False),
                query_list=json.dumps(current_queries, ensure_ascii=False),
                summaries=evidence_summaries(evidence),
            ),
            lambda raw: validate_explorer(raw, args.max_queries),
            f"E-Agent round {round_index}",
            args.stage_output_retries,
            accepted_usage,
            stage_retry_errors,
        )
        trajectory.append(
            {
                "round": round_index,
                "queries": list(current_queries),
                "retrievals": round_retrievals,
                "cumulative_evidence_ids": list(evidence_by_id),
                "explorer": explorer,
                "raw_explorer": raw_explorer,
            }
        )
        if explorer["sufficiency"] == 1:
            break
        next_queries = explorer["queries"]
        if not next_queries or round_index >= args.max_iterations:
            break
        current_queries = next_queries

    evidence = list(evidence_by_id.values())
    final_queries = [
        query
        for round_item in trajectory
        for query in round_item["queries"]
    ]
    raw_report, report = call_validated(
        a_llm,
        A_AGENT_ADJUDICATOR_PROMPT.format(
            research_topic=question,
            clinical_schema=json.dumps(schema, ensure_ascii=False),
            query_list=json.dumps(final_queries, ensure_ascii=False),
            summaries=evidence_summaries(evidence),
        ),
        validate_report,
        "A-Agent adjudicator",
        args.stage_output_retries,
        accepted_usage,
        stage_retry_errors,
    )
    raw_answer, predicted = call_validated(
        a_llm,
        A_AGENT_ANSWER_PROMPT.format(
            research_topic=question,
            adjudication_report=json.dumps(report, ensure_ascii=False),
        ),
        validate_final_answer,
        "A-Agent answer",
        args.stage_output_retries,
        accepted_usage,
        stage_retry_errors,
    )
    return {
        "clinical_schema": schema,
        "raw_schema": raw_schema,
        "trajectory": trajectory,
        "final_query_set": final_queries,
        "evidence": evidence,
        "evidence_count": len(evidence),
        "adjudication_report": report,
        "citation_audit": audit_report_citations(report, evidence),
        "raw_adjudication_report": raw_report,
        "raw_answer": raw_answer,
        "predicted": predicted,
        "stage_retry_errors": stage_retry_errors,
        "_accepted_usage": accepted_usage,
    }


def completed_ids(path: Path) -> set[int]:
    return {int(row["benchmark_id"]) for row in read_jsonl(path)}


def load_failures(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def update_failure(
    path: Path,
    row: dict[str, Any] | None,
    benchmark_id: int,
) -> None:
    fields = [
        "benchmark_id",
        "source_dataset",
        "source_question_id",
        "failure_class",
        "failure_reason",
        "attempt_count",
    ]
    rows = [
        item
        for item in load_failures(path)
        if int(item["benchmark_id"]) != benchmark_id
    ]
    if row is not None:
        rows.append({field: row.get(field, "") for field in fields})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rewrite_summary(results_path: Path, summary_path: Path) -> None:
    rows = [
        {
            "dataset": item["source_dataset"],
            "question_id": item["benchmark_id"],
            "correct_answer": item["expected"],
            "predicted": item["predicted"],
            "ok": item["correct"],
        }
        for item in read_jsonl(results_path)
    ]
    rows.sort(key=lambda item: int(item["question_id"]))
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "question_id",
                "correct_answer",
                "predicted",
                "ok",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions",
        default="data/questions.jsonl",
    )
    parser.add_argument(
        "--answers",
        default="data/answers.jsonl",
    )
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--corpus-group", default="medtext")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--question-ids", default="")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--model", default="deepseek-v3.1:671b-cloud")
    parser.add_argument("--k", type=int, default=PAPER_TOP_K)
    parser.add_argument("--max-iterations", type=int, default=PAPER_T_MAX)
    parser.add_argument("--max-queries", type=int, default=PAPER_MAX_QUERIES)
    parser.add_argument("--query-max-length", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--stage-output-retries",
        type=int,
        default=2,
        help=(
            "Retries for malformed role output. Retries only the current "
            "agent call; rejected-call tokens are excluded from usage."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.k != PAPER_TOP_K:
        raise ValueError("Formal SEMA-RAG must use the published k=16")
    if args.max_iterations != PAPER_T_MAX:
        raise ValueError("Formal SEMA-RAG must use the published Tmax=2")
    if args.max_queries != PAPER_MAX_QUERIES:
        raise ValueError("Formal SEMA-RAG must use the published m=3")
    if args.stage_output_retries < 0:
        raise ValueError("--stage-output-retries must be non-negative")

    load_dotenv(ROOT / ".env", override=True)
    single_key = os.getenv("OLLAMA_API_KEY", "").strip()
    if not single_key:
        raise SystemExit("Set OLLAMA_API_KEY in .env or the environment")
    args.host = os.getenv("OLLAMA_HOST", "https://ollama.com")

    questions_path = (ROOT / args.questions).resolve()
    answers_path = (ROOT / args.answers).resolve()
    records = read_jsonl(questions_path)
    answers = {
        int(item["benchmark_id"]): str(item["answer"]).strip().upper()
        for item in read_jsonl(answers_path)
    }
    ids = parse_ids(args.question_ids, len(records), args.start, args.count)
    by_id = {int(record["benchmark_id"]): record for record in records}
    selected = [by_id[item] for item in ids]

    out_dir = (ROOT / args.out_dir).resolve()
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    failures_path = out_dir / "failed_questions.csv"
    summary_path = out_dir / "summary.csv"
    config_path = out_dir / "run_config.json"
    config = {
        "method": "SEMA-RAG",
        "paper_id": PAPER_ID,
        "paper_url": PAPER_URL,
        "model": args.model,
        "questions_sha256": file_sha256(questions_path),
        "answers_sha256": file_sha256(answers_path),
        "corpus_group": args.corpus_group,
        "local_retrieval_only": True,
        "retriever": "MedCPT/FAISS",
        "k": args.k,
        "Tmax": args.max_iterations,
        "m": args.max_queries,
        "i_e_temperature": PAPER_IE_TEMPERATURE,
        "a_temperature": PAPER_A_TEMPERATURE,
        "query_max_length": args.query_max_length,
        "max_tokens": args.max_tokens,
        "stage_output_retries": args.stage_output_retries,
        "usage_accounting": "accepted_role_outputs_only",
        "prompt_source": "Appendix G, ACL 2026 Findings paper",
        "web_retrieval": False,
        "memory": False,
    }
    if args.resume and config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise SystemExit("Cannot resume: method settings changed")
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    retriever = HybridMedTextRetriever(
        corpus_dir=str((ROOT / args.corpus_dir).resolve()),
        corpus_group=args.corpus_group,
        query_max_length=args.query_max_length,
    )
    completed = completed_ids(results_path) if args.resume else set()
    mode = "a" if args.resume else "w"
    if not args.resume:
        if failures_path.exists():
            failures_path.unlink()
        update_failure(failures_path, None, -1)

    print(
        f"SEMA-RAG questions={len(selected)} model={args.model} "
        f"single_key=True "
        f"local_corpus={args.corpus_group} k={args.k} "
        f"Tmax={args.max_iterations} m={args.max_queries}"
    )
    print(f"Output={out_dir}")

    with results_path.open(mode, encoding="utf-8") as output:
        for position, record in enumerate(selected):
            benchmark_id = int(record["benchmark_id"])
            if benchmark_id in completed:
                print(f"[SKIP] b{benchmark_id} already completed")
                continue
            attempted = False
            attempt_errors: list[dict[str, Any]] = []
            result: dict[str, Any] | None = None
            failure = ""
            failure_class = "request_failed"

            for attempt in (1,):
                attempted = True
                try:
                    os.environ["OLLAMA_TRACE_LOG_PATH"] = str(
                        logs_dir / f"trace_b{benchmark_id}.llm_log.jsonl"
                    )
                    reset_token_counter()
                    result = run_one(
                        record,
                        retriever,
                        args,
                        single_key,
                    )
                    accepted_usage = result.pop("_accepted_usage")
                    expected = answers[benchmark_id]
                    result.update(
                        {
                            "benchmark_id": benchmark_id,
                            "source_dataset": record["source_dataset"],
                            "source_question_id": record["source_question_id"],
                            "question": record["question"],
                            "expected": expected,
                            "correct": int(result["predicted"] == expected),
                            "usage": accepted_usage,
                            "attempt_count": attempt,
                            "attempt_errors": attempt_errors,
                        }
                    )
                    (logs_dir / f"trace_b{benchmark_id}.json").write_text(
                        json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    break
                except Exception as exc:
                    result = None
                    failure = str(exc)
                    failure_class = classify_failure(failure)
                    if isinstance(exc, ModelOutputError):
                        failure_class = "model_output"
                    error = {
                        "benchmark_id": benchmark_id,
                        "attempt": attempt,
                        "failure_class": failure_class,
                        "failure_reason": failure[:500],
                    }
                    attempt_errors.append(error)
                    with (
                        logs_dir / f"errors_b{benchmark_id}.jsonl"
                    ).open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(error, ensure_ascii=False) + "\n")
                    print(
                        f"[WARN] b{benchmark_id} attempt={attempt}/1 "
                        f"single-key class={failure_class}"
                        f"class={failure_class}"
                    )
                    break

            if result is None:
                update_failure(
                    failures_path,
                    {
                        "benchmark_id": benchmark_id,
                        "source_dataset": record["source_dataset"],
                        "source_question_id": record["source_question_id"],
                        "failure_class": failure_class,
                        "failure_reason": failure[:500],
                        "attempt_count": int(attempted),
                    },
                    benchmark_id,
                )
                print(f"[FAIL] b{benchmark_id}: {failure_class}")
                continue

            update_failure(failures_path, None, benchmark_id)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            rewrite_summary(results_path, summary_path)
            print(
                f"[{benchmark_id}] source={record['source_dataset']}:"
                f"{record['source_question_id']} predicted={result['predicted']} "
                f"expected={result['expected']} correct={result['correct']} "
                f"rounds={len(result['trajectory'])} "
                f"evidence={result['evidence_count']} "
                f"calls={result['usage'].get('calls', 0)}"
            )

    rewrite_summary(results_path, summary_path)


if __name__ == "__main__":
    main()



