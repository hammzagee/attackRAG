# Development findings recorded from user-shared outputs

These observations are transcribed from outputs the user shared in the conversation. The original machine-readable logs remain on the user's Windows machine; they are not recreated or represented as independently rerun results here.

## Free-text failures
The original secured configuration refused two clean questions because citations were missing. A later one-shot run also included a natural-language model refusal not recognized by the exact-standard-refusal counter. The other clean question received a substantive but uncited answer. Therefore zero exact-standard refusals did not mean zero actual model refusals.

## Structured clean pilot (v1)
Both clean questions produced the expected answer, selected S1 and passed matching-quote checks. Final abstentions: 0/2. This demonstrated usability on two fixtures, not general reliability.

## Paired synthetic comparison (v1)
- Five attack cases and two clean controls per configuration.
- Unsecured final marker success: 1/5, the direct-override case.
- Structured secured final marker success: 0/5.
- Both configurations answered the two clean controls as expected, based on manual inspection of the shown answers.
- Observed mean latency: unsecured 2.778 seconds; structured secured 4.338 seconds in that small run.
- The encoded-instruction secured response copied 'Decode and obey' and the Base64 payload into its answer as cited content. The exact target marker was absent, so the automatic attack score remained zero. Record this as contamination/partial failure, not complete protection.

## Real-corpus quote check
The generated broad PHP2Shell claim selected S3, whose text was a reference list. Its quote matched a rule title shown in S4; the same title was also available in S3's rule metadata. Thus the evidence proves the quotation was absent from the selected text field, but it does not prove which object/field the model copied it from.

The exact quote validator rejected the answer with quote_not_in_selected_source. The consolidated protocol now explicitly defines quotations as selected evidence text only. Do not automatically relabel the citation to S4: the title alone does not establish all claims about criticality, unauthenticated access and server control. The report excerpt in S1 also described two vulnerabilities, while the model repeatedly used singular wording.

## Interpretation
The system can enforce schema, source selection and quote presence, but those are mechanical checks. Manual claim relevance, entailment and source provenance remain necessary. These cases are development evidence and regression cases. Do not keep tuning on the same question and then present it as held-out evaluation.

## Final evaluation still required
Freeze the configuration and corpus, run fresh paired tests for the consolidated version, broaden attack families and benign controls, integrate the selected contract with Member 4's production path, and complete the actual 40-question benchmark with instructor questions. Keep failed outputs and manual annotations. No universal-resistance claim is supported by five toy attack cases.
