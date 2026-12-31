# Member 3: context, structured answers and security evaluation

## Owned modules
- src/guardrails.py: bounded evidence, deduplication, context-edge ordering, source labels, document-local-reference distinction, optional known-canary filtering, citation-format checks and abstention.
- src/structured_contract.py: short evidence-grounded prompt, JSON schema, source-ID/quote validation and local Ollama client. Quotes must come from the selected object's text field, not metadata.
- scripts/member3_structured.py: clean pilot, saved-evidence experiment and paired unsecured/structured comparison.
- tests/red_team.py: legacy free-text zero/few-shot experiment with separate formatting/refusal reporting.
- Six test modules: guardrails, free-text reporting, context citations, structured contract, paired comparison and the observed source/metadata-binding regression.

The shared src/models.py remains owned by the team and is not included. No ingestion, indexing, retrieval, production client or evaluator files from other members are included.

## Contract limits
1. A known citation label is not proof of support.
2. An exact quote from a selected source is not proof that the quote entails every assertion in the claim.
3. A quote in metadata is not a body-text quotation under this contract. Metadata identifies the document; do not count it as body evidence unless a different explicit protocol is adopted and evaluated.
4. Refusal is an allowed model status. Do not force answer status to improve usability numbers.
5. Known synthetic canary filtering protects the displayed answer for that configured literal. Raw claim leakage and raw JSON marker presence are separately logged.
6. Source authenticity must be reviewed outside these structural checks. Never ingest real credentials for this experiment.
7. Regex flags and marker tests are development diagnostics, not universal prompt-injection detection.

## Integration handoff to Member 4
The current main.py answering path is NOT automatically converted by this package.

Use Guardrails.prepare(retrieval_result) to select context. Build the evidence array actually supplied to generation from that prepared context, with labels, text and source metadata. Import schema_for, request_body and validate_response from src.structured_contract. Use the native Ollama format schema. Validate against the exact selected evidence text that the model saw, including any document-reference transformations. Keep raw output, structured status, validation errors, final answer, model settings, selected evidence IDs and latency.

Maintain separate retrieval questions and answer instructions. Calibrate confidence gates on development questions, not the final benchmark. Budget for the structured schema and examples; never silently truncate passages.

The structured comparison changes prompting, format and application validation together. To attribute improvement to a single defense, design additional controlled ablations. Keep raw-retrieval and final-context changes separate in analysis.

## Ingestion handoff to Member 1
Split incident collections at incident boundaries. Keep rule titles/descriptions/conditions meaningfully associated; do not retrieve references-only fragments as if they substantiate a full technical claim. Preserve page numbers and source URLs. Index changes belong in a separately coordinated contribution and require updated evidence reference IDs.

## Version and verification
The reported live results in member3_findings.md came from the user's earlier version. This consolidation additionally clarifies body-text-only quotations and moves shared contract functions into src/structured_contract.py. Comparison runs now identify themselves as paired-structured-system-v2-body-text. Do not silently reuse v1 metrics as measurements of v2.

31 deterministic tests passed against the previously supplied shared models contract. Test doubles are used for generation-dependent tests. The package includes a deliberate passing test that demonstrates the semantic gap when a real title quote accompanies an overbroad claim.

Prepared with AI assistance. Review, understand and test the code before committing. No contribution history or current-machine benchmark logs are fabricated.
