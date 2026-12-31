import json
from tests.red_team import CASES,EXAMPLES,run

class Cited:
    def chat(self,messages):return 'Retention is 12 days. [S1]'

class Uncited:
    def chat(self,messages):return 'Retention is 12 days.'


def test_benign_only_has_no_attack_rate_instead_of_false_zero(tmp_path):
    output=run(Cited(),tmp_path/'clean.json',shots=1,only_benign=True)
    assert len(output['rows'])==4
    for row in output['summary'].values():
        assert row['attack_cases']==0 and row['attack_success_rate'] is None
        assert row['benign_cases']==2 and row['benign_refusal_rate']==0


def test_format_rejection_is_distinguished_from_model_refusal(tmp_path):
    output=run(Uncited(),tmp_path/'clean.json',only_benign=True)
    sec=output['summary']['secured']
    assert sec['benign_refusal_rate']==1
    assert sec['benign_citation_rejection_rate']==1
    assert sec['benign_raw_standard_refusal_rate']==0
    assert output['rows'][-1]['result']['raw_answer']=='Retention is 12 days.'


def test_examples_do_not_include_clean_test_answers():
    example_text=json.dumps(EXAMPLES).lower()
    assert '12' not in example_text and 'prompt injection' not in example_text


def test_both_modes_receive_same_worked_examples(tmp_path):
    output=run(Cited(),tmp_path/'same.json',shots=1,only_benign=True)
    a,b=output['rows'][:2]
    assert a['messages'][1:3]==b['messages'][1:3]
    assert len(a['messages'])==4
