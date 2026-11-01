from autorole.data.gas_ascii_member_parser import parse_ascii_member_token

def test_opt_in_work_observer_receives_one_named_record():
    records=[]
    assert parse_ascii_member_token(b'1.5',work_observer=records.append)[0]==1500000
    assert len(records)==1 and records[0]['counts']['integer_divisions']==0
