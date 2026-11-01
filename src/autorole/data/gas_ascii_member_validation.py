"""Independent audit validator for versioned ASCII-member parser evidence."""
from __future__ import annotations
import hashlib
import re
from decimal import Decimal,localcontext,InvalidOperation

from .gas_frontend import provider_kohm_to_microkohm
from .gas_ascii_member_parser import EXCLUDES, MAX_DIGITS, MAX_TOKEN_BYTES, SCOPE, WHITESPACE,REFERENCE_CONSTRAINTS


def _fail(message): raise ValueError("ASCII member record: " + message)


def _legacy(token):
    counters = {}
    with localcontext()as context:
        context.traps[InvalidOperation]=True
        try:return provider_kohm_to_microkohm(token.decode("ascii"),counters=counters),None,counters
        except(ValueError,OverflowError)as error:return None,error,counters


def _replay(token,compatibility):
    text=token.replace(b'_',b'');sign=int(text[:1]==b'-')
    if text[:1]in(b'+',b'-'):text=text[1:]
    special=text[:1].lower()in(b'i',b'n',b's')
    exponent_steps=0;exp=0;norm=b'';fraction=0
    if not special:
        match=re.match(rb'[0-9]*(?:\.[0-9]*)?',text);mantissa=match[0];tail=text[len(mantissa):]
        if b'.'in mantissa:fraction=len(mantissa.partition(b'.')[2])
        norm=mantissa.replace(b'.',b'').lstrip(b'0')
        if tail[:1]in(b'e',b'E'):
            exptext=re.match(rb'[eE]([+-]?)([0-9]*)',tail);negative=exptext[1]==b'-'
            e=exptext[2].lstrip(b'0');exponent_steps=len(exptext[2])
            exp=3_000_000_000_000_000_000 if len(e)>19 or len(e)==19 and e>b'3000000000000000000' else int(e or b'0')
            if negative:exp=-exp
        exp-=fraction
    scalar=dict(sign=sign,coefficient_digits=max(1,len(norm)),stored_digits=min(1024,len(norm)),effective_exponent=exp)
    prefix=bytes(byte-48 for byte in norm[:1024])
    counts=dict(input_byte_reads=2*len(token),digit_writes=len(prefix),digit_reads=0,exponent_digit_steps=exponent_steps,
                decimal_accumulate_steps=0,scale_multiplications=0,sticky_digit_checks=0,round_increment_adds=0,
                checked_accumulate_overflows=0,round_increment_overflows=0)
    branch='special'if special and re.fullmatch(rb'(?:inf(?:inity)?|s?nan[0-9]*)',text,re.I)else'not_scaled'
    key=next((k for k in compatibility if k.startswith('decimal_scale_')),None)
    if key:
        branch={'decimal_scale_nonnegative_branches':'nonnegative_scale','decimal_scale_tiny_branches':'tiny_scale','decimal_scale_fractional_branches':'fractional_scale'}[key]
        scale=exp+6;cut=len(norm)+scale;retained=len(norm)if scale>=0 else max(0,cut)
        value=0;overflow=False;parity=0
        # Literal arbitrary-precision audit arithmetic determines whether the
        # checked int64 engine could perform each operation; no engine call.
        for byte in norm[:retained]:
            digit=byte-48;counts['digit_reads']+=1;parity=digit&1
            if not overflow:
                trial=10*value+digit
                if trial>(1<<63)-1:overflow=True;counts['checked_accumulate_overflows']+=1
                else:value=trial;counts['decimal_accumulate_steps']+=1
        if scale>=0:
            for _ in range(scale):
                if not overflow:
                    if 10*value>(1<<63)-1:overflow=True;counts['checked_accumulate_overflows']+=1
                    else:value*=10;counts['scale_multiplications']+=1
        elif branch=='fractional_scale':
            first=0;sticky=False
            if cut>=0:
                first=norm[cut]-48;counts['digit_reads']+=1
                tail=norm[cut+1:];nonzero=next((i for i,b in enumerate(tail)if b!=48),None)
                visited=len(tail)if nonzero is None else nonzero+1
                counts['digit_reads']+=visited;counts['sticky_digit_checks']+=visited;sticky=nonzero is not None
            above=first>5 or first==5 and sticky;equal=first==5 and not sticky
            if above or equal and parity:
                if overflow or value==(1<<63)-1:counts['round_increment_overflows']+=1
                else:counts['round_increment_adds']+=1
    return scalar,prefix,counts,branch


def validate_ascii_member_record(record):
    """Audit semantic reference and literal typed record without calling new parser."""
    keys={"schema","source","token_hex","token_sha256","grammar_branch","digit_prefix_u8_hex","scalar_state","result_microkohm","error","actual","compatibility_counts","reference_constraints","scope","excludes","complete_deployment_cost","native_member_admission"}
    if not isinstance(record,dict) or set(record)!=keys or record.get("schema")!="autorole.gas-ascii-member-parser.v1" or record.get("source")!="src/autorole/data/gas_ascii_member_parser.py" or record.get("scope")!=SCOPE or record.get("excludes")!=EXCLUDES or record.get("complete_deployment_cost") is not False or record.get("native_member_admission") is not False: _fail("schema/scope differs")
    try: token=bytes.fromhex(record["token_hex"])
    except ValueError: _fail("token hex differs")
    if not 1<=len(token)<=MAX_TOKEN_BYTES or any(byte>127 or byte in WHITESPACE for byte in token) or hashlib.sha256(token).hexdigest()!=record["token_sha256"]: _fail("token binding differs")
    if record['reference_constraints']!=REFERENCE_CONSTRAINTS:_fail('reference constraints differ')
    if record['reference_constraints']['InvalidOperation_trapped']is not True:_fail('reference trap type differs')
    try: prefix=bytes.fromhex(record["digit_prefix_u8_hex"])
    except ValueError: _fail("digit prefix differs")
    scalar=record["scalar_state"]
    if not isinstance(scalar,dict) or set(scalar)!={"sign","coefficient_digits","stored_digits","effective_exponent"} or type(scalar["sign"]) is not int or scalar["sign"] not in (0,1) or any(type(scalar[key]) is not int for key in ("coefficient_digits","stored_digits","effective_exponent")) or scalar["coefficient_digits"]<1 or scalar["stored_digits"]!=len(prefix) or len(prefix)>MAX_DIGITS or any(byte>9 for byte in prefix): _fail("scalar/digit state differs")
    value,error,compatibility=_legacy(token)
    expected_scalar,expected_prefix,expected_counts,expected_branch=_replay(token,compatibility)
    if scalar!=expected_scalar or prefix!=expected_prefix or record['grammar_branch']!=expected_branch:_fail('independent lexical/scalar replay differs')
    expected_error=None if error is None else {"type":type(error).__name__,"message":str(error)}
    observed_error=record["error"]
    if error is None:
        if observed_error is not None or type(record['result_microkohm'])is not int or record["result_microkohm"]!=value: _fail("reference result differs")
    else:
        if not isinstance(observed_error,dict) or observed_error.get("type")!=expected_error["type"] or observed_error.get("message")!=expected_error["message"]: _fail("reference error differs")
        if record["result_microkohm"] is not None: _fail("error result differs")
        clean=token.replace(b'_',b'')
        lexical=bool(re.fullmatch(rb'[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|inf(?:inity)?|s?nan[0-9]*)',clean,re.I))
        stage=('lexical'if not lexical else'constructor'if str(error)=='invalid provider decimal'else
               'finite'if str(error)=='provider resistance must be finite and positive'else
               'digit_bound'if '1024-digit'in str(error)else'overflow')
        if set(observed_error)!={'type','message','stage'}or observed_error['stage']!=stage:_fail('error stage differs')
    if record["compatibility_counts"]!=compatibility: _fail("compatibility counters differ")
    if any(type(v)is not int for v in record['compatibility_counts'].values()):_fail('compatibility counter types differ')
    actual=record["actual"]
    required={"events","counts","logical_read_bytes","logical_write_bytes","known_peak_bytes","end_owned_bytes","weak_array_release_observed"}
    if not isinstance(actual,dict) or set(actual)!=required or actual["end_owned_bytes"]!=0 or actual["weak_array_release_observed"] is not True: _fail("actual schema differs")
    counts=actual["counts"]
    count_keys={"input_byte_reads","digit_writes","digit_reads","exponent_digit_steps","decimal_accumulate_steps","scale_multiplications","sticky_digit_checks","round_increment_adds","checked_accumulate_overflows","round_increment_overflows"}
    if not isinstance(counts,dict) or set(counts)!=count_keys or any(type(value) is not int or value<0 for value in counts.values()) or counts["input_byte_reads"]!=2*len(token) or counts["digit_writes"]!=len(prefix): _fail("actual counters differ")
    if counts!=expected_counts:_fail('independent actual loop counts differ')
    success=error is None
    events=actual["events"]
    base=[("allocate","digit_buffer_u8",1024),("write","digit_buffer_prefix_u8",len(prefix)),("read","digit_buffer_prefix_u8",counts["digit_reads"])]
    if success: base += [("allocate","result_i64",8),("write","result_i64",8),("read","result_i64",8),("release","result_i64",8)]
    base += [("release","digit_buffer_u8",1024)]
    if not isinstance(events,list) or [(row.get("operation"),row.get("field"),row.get("bytes")) if isinstance(row,dict) else None for row in events]!=base: _fail("typed event sequence differs")
    if any(set(row)!={'operation','field','bytes'}or type(row['bytes'])is not int for row in events):_fail('event types differ')
    if actual["logical_read_bytes"]!=counts["input_byte_reads"]+counts["digit_reads"]+(8 if success else 0) or actual["logical_write_bytes"]!=len(prefix)+(8 if success else 0) or actual["known_peak_bytes"]!=(1032 if success else 1024): _fail("actual traffic differs")
    if any(type(actual[k])is not int for k in ['logical_read_bytes','logical_write_bytes','known_peak_bytes','end_owned_bytes']):_fail('total types differ')
    return record


__all__=["validate_ascii_member_record"]
