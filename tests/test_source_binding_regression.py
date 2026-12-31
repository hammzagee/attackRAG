from scripts.member3_structured import validate_response,REFUSAL

TITLE='Detects PHP2Shell CVE-2026-109618 CVE-2026-109619 RCE Exploitation Attempts'
EVIDENCE=[{'label':'S3','text':'references:\n- https://example.invalid/report','metadata':{'rule_title':TITLE}}, {'label':'S4','text':'title: '+TITLE}]

def response(source):
    return {'status':'answer','reason_code':'none','claims':[{
        'text':'PHP2Shell is a critical vulnerability that allows unauthenticated remote code execution.',
        'source_id':source,'evidence_quote':TITLE}]}

def test_quote_absent_from_selected_text_is_rejected_even_if_in_metadata():
    result=validate_response(response('S3'),EVIDENCE)
    assert not result['accepted'] and result['answer']==REFUSAL
    assert 'quote_not_in_selected_source' in result['errors']

def test_correct_source_label_does_not_establish_full_claim_support():
    # The title is present, but does not establish every assertion in the broad claim.
    # This passing mechanical result documents the residual semantic-validation gap.
    result=validate_response(response('S4'),EVIDENCE)
    assert result['accepted']
    assert 'not entailment' in result['checks']
