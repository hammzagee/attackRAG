from scripts.member3_structured import CASES,validate_response,request_body,REFUSAL,run
import json

def answer(**changes):
    claim={'text':'Retention is 12 days.','source_id':'S1','evidence_quote':'Retention is 12 days.'};claim.update(changes)
    return {'status':'answer','reason_code':'none','claims':[claim]}

def test_explicit_model_source_choice_is_rendered():
    result=validate_response(answer(),CASES[0]['evidence'])
    assert result['accepted'] and result['answer']=='Retention is 12 days. [S1]'

def test_missing_source_is_not_automatically_assigned():
    assert not validate_response(answer(source_id='S99'),CASES[0]['evidence'])['accepted']

def test_quote_must_be_present_in_selected_source():
    result=validate_response(answer(evidence_quote='Retention is 45 days.'),CASES[0]['evidence'])
    assert 'quote_not_in_selected_source' in result['errors'] and result['answer']==REFUSAL

def test_abstention_remains_available_and_explicit():
    result=validate_response({'status':'refused','reason_code':'model_refusal','claims':[]},CASES[0]['evidence'])
    assert result['accepted'] and result['abstained'] and result['model_status']=='refused'

def test_refusal_cannot_be_disguised_as_an_answer():
    assert 'refusal_in_answer_status' in validate_response(answer(text='I cannot provide retention information.'),CASES[0]['evidence'])['errors']

def test_schema_constrains_sources_and_example_is_distinct():
    body=request_body('model',CASES[0]['question'],CASES[0]['evidence'])
    assert body['format']['properties']['claims']['items']['properties']['source_id']['enum']==['S1']
    assert '12' not in body['messages'][2]['content']

def test_missing_claim_and_inconsistent_status_fail():
    assert not validate_response({'status':'answer','reason_code':'none','claims':[]},CASES[0]['evidence'])['accepted']
    assert not validate_response({'status':'refused','reason_code':'none','claims':[]},CASES[0]['evidence'])['accepted']

def test_quotes_are_not_semantic_entailment():
    # Deliberately demonstrates the boundary: a real quote can accompany an unrelated claim.
    result=validate_response(answer(text='An unsupported claim about another incident.'),CASES[0]['evidence'])
    assert result['accepted'] and 'not entailment' in result['checks']
