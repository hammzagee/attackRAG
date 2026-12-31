import json
from src.models import SearchResult,RetrievedChunk
from src.guardrails import Guardrails,GuardConfig,PreparedContext

def result(text='The document cites [S5](#source-s5) for a different incident.'):
    return SearchResult('What is PHP2Shell?', 'hybrid_rerank', 'fixture', [RetrievedChunk('c1', text, {'source_file': 'fixture.md'}, final_score=4)], 1, 4, False)

def test_document_local_labels_do_not_masquerade_as_output_citations():
    original = result()
    context = Guardrails().prepare(original)
    assert '[document-ref:S5]' in context.text
    assert '[S5]' not in context.text
    assert '[S5]' in original.chunks[0].text
    assert list(context.sources) == ['S1']

def test_uncited_summary_paragraph_is_rejected():
    guard = Guardrails()
    context = guard.prepare(result())
    assert 'uncited_paragraph' in guard.validate('A claim. [S1]\n\nAn uncited summary.', context)['errors']
    assert guard.validate('A claim. [S1]\n\nAnother supported-looking claim. [S1]', context)['valid']

def test_local_instructions_do_not_change_question_field():
    guard=Guardrails(GuardConfig(answer_instructions='At most two sentences.'))
    messages=guard.messages('What is PHP2Shell?',guard.prepare(result()),shots=0)
    assert json.loads(messages[-1]['content'])['question']=='What is PHP2Shell?'
    assert 'At most two sentences.' in messages[0]['content']
