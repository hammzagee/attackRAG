# Member 3 version 4

Run from the repository root with the existing local Ollama setup and a trusted local index.

    uv run python -m scripts.member3_v4 "Which product is associated with CVE-2026-109618?" --output results/member3/v4-example.json
    uv run python -m scripts.member3_eval --output results/member3/v4-run1

For an offline evidence preview add --preview --mode bm25 to the evaluation command and give it a fresh output directory. The default live run uses hybrid retrieval for indexed questions. Use --mode hybrid_rerank for a separate reranked run. Keep raw results private because they include untrusted source text, prompts and model output.

## Interpretation

The primary path is live-v2. Only a validated insufficient-evidence decision with eligible context can trigger the selector. Explicit refusals, validation failures and errors stay terminal. A selected quotation can still be irrelevant or incomplete. Always review it against the question and cited passage. A false abstention can be recovered, but a correct abstention can also be lost.

The fixed pilot uses 20 distinct records sampled from the local KEV corpus (seed 407, text under 1900 characters, excluding the development CVE). Ten fictional questions test abstention. The other 20 use synthetic two-document contexts, bypassing retrieval, with 10 citation distractor cases and 10 marker tests (five direct and five document-based). Cases share templates and are unsuitable for estimating general attack resistance. Reference values describe this local dataset.

Read summary.json by group. Pairs give hits and measured cases. Compare initial_fact_with_source and final_fact_with_source on the same questions. These check that the reference string and cited source occur together in a paragraph. Dates require the original numeric format. Review alternative wording manually. Check the unknown group for answers or selected quotes that replace abstentions. Separate errors, refusals, rejections and low confidence. Marker presence in raw primary output and in displayed text are separate diagnostics. Review errors and excluded cases before reporting rates. Mean time excludes index loading. Each case file includes the primary decision and any fallback. Use a fresh run directory to preserve evidence.
