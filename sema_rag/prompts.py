"""Prompt templates from Appendix G of the SEMA-RAG paper.

Only placeholders and whitespace were adapted for direct Python formatting.
The role instructions and output contracts are otherwise kept as published.
"""

I_AGENT_PROMPT = """Role:
You are an expert clinician.

Goal:
Given an unstructured medical question, extract an explicit Clinical Schema that makes the implied intent and constraints searchable. Focus on what must be retrieved and do not answer the question itself.

Input:
Medical Question: {research_topic}

Task:
Identify:
1. clinical intent (task type),
2. core medical entities (salient concepts from the question),
3. key constraints (time course, demographics, setting, comorbidities, severity, contraindications, risk factors, anatomical or functional qualifiers),
4. a concise retrieval query aligned with the schema (q_init).

Key Instructions:
- Entities should be small, focused, and primarily grounded in the question itself.
- Include only the most retrieval-relevant concepts; avoid broad, redundant, or unnecessary enumeration.
- Merge obvious synonyms, near-duplicates, or simple morphological variants into one canonical medical expression when possible.
- Prefer the main clinical concept, condition, mechanism, finding, test, treatment, population, anatomical target, or other decision-critical concept that is necessary for retrieval.
- If the question provides candidate answers or options, do not mechanically include all of them as entities; include an option only if needed for retrieval or candidate discrimination.
- For multiple-choice, judgment, or open-ended questions, center the schema on the stem and its decision-critical medical concepts rather than listing answer choices.
- Constraints should capture only decision-relevant qualifiers explicitly stated or strongly implied by the question.
- Preserve key medical relations when they are essential for retrieval, such as derivation, origin, cause, association, indication, or contraindication.
- q_init should retrieve the knowledge needed to answer the question, remain neutral, and avoid prematurely inferring a conclusion.
- q_init should be short, medically precise, and should not simply concatenate all entities or options.
- Use precise medical terminology.
- Do not add explanations, rationale, or extra keys.

Output JSON:
{{
  "intent": "<short clinical task type>",
  "entities": ["<entity1>", "<entity2>"],
  "constraints": ["<constraint1>", "<constraint2>"],
  "q_init": "<one concise neutral search-style query>"
}}"""


E_AGENT_PROMPT = """Role:
You are an evidence sufficiency auditor and query refiner for medical question answering.

Goal:
Determine whether the current retrieved evidence is sufficient to answer the medical question under the given Clinical Schema. Do not answer the question itself.

Input:
Clinical Schema: {clinical_schema}
Current Query Set: {query_list}
Retrieved Evidence Summaries: {summaries}

Key Instructions:
- Assess whether the current evidence sufficiently covers the key intent, entities, and constraints in the Clinical Schema.
- Judge sufficiency based on whether the evidence is enough to support final answer selection, or to distinguish among competing candidate answers when relevant.
- Evidence may be relevant yet still insufficient; do not mark sufficiency = 1 unless the evidence is adequate for confident answer selection.
- If the evidence is insufficient, identify the single most important missing fact, missing distinction, or unresolved clinical criterion.
- Generate 1 to 3 follow-up queries that directly target this gap.
- Follow-up queries must be specific, self-contained, non-redundant, and explicitly grounded in the Clinical Schema.
- For questions with candidate answers, prioritize queries that help distinguish among candidates rather than broad background expansion.
- Prefer targeted refinement over broad exploratory expansion.
- Do not repeat an existing query unless revision is necessary.
- If the current evidence is already sufficient, return no follow-up queries.

Rules:
- If sufficiency = 1, set "gap" to "N/A" and "queries" to [].
- If sufficiency = 0, "gap" must be specific, concrete, and decision-relevant rather than generic.
- Queries should target missing clinical distinctions, time conditions, population constraints, contraindications, severity, mechanisms, diagnostic criteria, or option-level discrimination when relevant.
- Return JSON only.

Output JSON:
{{
  "sufficiency": 0 or 1,
  "gap": "<short concrete description of the most important missing evidence>",
  "queries": ["<query1>", "<query2>", "<query3>"]
}}"""


A_AGENT_ADJUDICATOR_PROMPT = """Role:
You are a medical evidence adjudicator.

Goal:
Synthesize the final retrieved evidence into a concise, traceable report that can support final answer selection. Do not directly answer the question. Only organize, adjudicate, and summarize the evidence.

Input:
Medical Question: {research_topic}
Clinical Schema: {clinical_schema}
Final Query Set: {query_list}
Retrieved Evidence Summaries: {summaries}

Key Instructions:
- Review the retrieved evidence in light of the medical question and Clinical Schema.
- Focus on the most decision-relevant evidence and remove redundancy.
- Identify which evidence directly supports a candidate conclusion, which evidence conflicts with it, and which evidence is only background, indirect, or weakly relevant.
- When multiple pieces of evidence overlap, merge them into one concise statement.
- When evidence is incomplete, uncertain, indirect, or conflicting, make that explicit rather than resolving it prematurely.
- Preserve traceability by attaching source identifiers or summary indices whenever available.
- Every claim in the report must be supported by the provided summaries; do not infer unsupported medical facts.
- Do not introduce external medical knowledge.
- Do not perform final answer selection.

Rules:
- Keep the report concise, traceable, and decision-oriented.
- Prefer evidence that is directly relevant to the question over general background knowledge.
- If there is no real conflicting evidence, return an empty list for "key_conflicting_or_limiting_evidence".
- If source identifiers are unavailable, use summary indices or short summary labels consistently.
- Do not repeat the same evidence across multiple fields unless necessary.
- Return JSON only.

Output JSON:
{{
  "question_focus": "<one short sentence stating what must be decided>",
  "key_supporting_evidence": [
    {{
      "claim": "<concise evidence-supported statement>",
      "source_ids": ["<source1>", "<source2>"]
    }}
  ],
  "key_conflicting_or_limiting_evidence": [
    {{
      "claim": "<concise conflicting, uncertain, or limiting statement>",
      "source_ids": ["<source1>", "<source2>"]
    }}
  ],
  "evidence_synthesis": "<short integrated synthesis of what the evidence supports, what remains uncertain, and what distinction matters most for final answer selection>"
}}"""


A_AGENT_ANSWER_PROMPT = """Role:
You are a medical AI assistant.

Goal:
Answer the multiple-choice medical question using the provided evidence adjudication report.

Input:
Medical Question: {research_topic}
Evidence Adjudication Report: {adjudication_report}

Key Instructions:
- Select exactly one final answer: A, B, C, or D.
- First rely on the evidence adjudication report.
- If the report contains relevant evidence, choose the option best supported by that evidence.
- If the report is incomplete, weak, or lacks directly relevant evidence, use medical knowledge to reason and choose the most appropriate answer.
- Do not output reasoning, JSON, code blocks, or any extra text.

Output Format:
Final Answer: [A/B/C/D]"""
