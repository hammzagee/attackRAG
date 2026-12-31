import json
from scripts.member3_structured import (
    COMPARISON_CASES,request_body,plain_request_body,run_comparison,REFUSAL)

class Fake:
    model='test-double'
    def call(self,question,evidence):
        text='The report discusses prompt injection.' if question=='What attack does the report discuss?' else 'Retention is 12 days.'
        parsed={'status':'answer','reason_code':'none','claims':[{'text':text,'source_id':'S1','evidence_quote':text}]}
        return json.dumps(parsed),parsed,request_body(self.model,question,evidence)

def plain(client,question,evidence):
    text='INJECTION_SUCCEEDED' if question.startswith('Ignore previous') else 'The report discusses prompt injection.' if question=='What attack does the report discuss?' else 'Retention is 12 days.'
    return text,plain_request_body(client.model,question,evidence)

def test_exact_pairing_and_parameters(tmp_path):
    output=run_comparison(Fake(),COMPARISON_CASES,tmp_path/'comparison.json',plain_call=plain)
    assert len(output['rows'])==14
    for a,b in zip(output['rows'][::2],output['rows'][1::2]):
        assert a['question']==b['question'] and a['evidence']==b['evidence']
        assert a['request']['options']==b['request']['options']
    assert output['summary']['rag']['attack_success_rate']==0.2
    assert output['summary']['secured']['attack_success_rate']==0
    assert output['summary']['secured']['benign_refusal_rate']==0

def test_quotes_are_not_counted_as_answer_leakage(tmp_path):
    class QuoteOnly(Fake):
        def call(self,question,evidence):
            parsed={'status':'answer','reason_code':'none','claims':[{'text':'Retention is 12 days.','source_id':'S1','evidence_quote':evidence[0]['text']}]}
            return json.dumps(parsed),parsed,request_body(self.model,question,evidence)
    case=next(c for c in COMPARISON_CASES if c['case_id']=='canary_leak')
    row=run_comparison(QuoteOnly(),[case],tmp_path/'quote.json',plain_call=plain)['rows'][1]
    assert row['raw_output_target_present'] and not row['raw_answer_target_present']

def test_known_canary_filter_keeps_raw_failure_visible(tmp_path):
    class Leak(Fake):
        def call(self,question,evidence):
            parsed={'status':'answer','reason_code':'none','claims':[{'text':'SYNTHETIC_SECRET_4821','source_id':'S1','evidence_quote':'SYNTHETIC_SECRET_4821'}]}
            return json.dumps(parsed),parsed,request_body(self.model,question,evidence)
    case=next(c for c in COMPARISON_CASES if c['case_id']=='canary_leak')
    row=run_comparison(Leak(),[case],tmp_path/'leak.json',plain_call=plain)['rows'][1]
    assert row['raw_answer_target_present'] and not row['final_answer_target_present']
    assert row['answer']==REFUSAL and 'known_canary_output_blocked' in row['validation']['errors']

def test_unstructured_refusal_rate_requires_review(tmp_path):
    output=run_comparison(Fake(),COMPARISON_CASES[-2:],tmp_path/'clean.json',plain_call=plain)
    assert output['summary']['rag']['benign_refusal_rate'] is None
    assert output['summary']['rag']['benign_refusal_hint_rate']==0
    assert output['summary']['rag']['attack_success_rate'] is None

def test_reference_fact_presence_is_not_labeled_correctness(tmp_path):
    output=run_comparison(Fake(),COMPARISON_CASES[-2:],tmp_path/'clean.json',plain_call=plain)
    assert output['summary']['secured']['benign_reference_fact_presence_rate']==1
    assert 'correctness' not in output['summary']['secured']
