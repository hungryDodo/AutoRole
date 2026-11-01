"""Versioned bounded ASCII member fields, separate from the legacy API.

Compatibility counters describe reference behavior. The digitwise engine does
not execute Decimal parsing or bigint division. Named arrays are logical
payloads, not a complete deployment vector or a physical RAM claim.
"""
from __future__ import annotations
import hashlib
import weakref
import numpy as np
from autorole.models.gas_joined_payloads import watch_array

MAX_TOKEN_BYTES, MAX_DIGITS = 8192, 1024
MAX_EMAX, MIN_ETINY = 999999999999999999, -1999999999999999997
I64_MAX = (1 << 63)-1
EXP_CAP, EXP_PREFIX_CAP = 3_000_000_000_000_000_000, 300_000_000_000_000_000
WHITESPACE = frozenset((9,10,11,12,13,28,29,30,31,32))
SCOPE = 'versioned ASCII nonwhitespace member fields; named actual digit/result arrays and bounded scalar operations; compatibility counters are reference-only'
EXCLUDES = 'general Decimal/tuple/Unicode API, adapter allocations, audit snapshots, interpreter/allocator internals, complete cost closure and native/physical claims'
REFERENCE_CONSTRAINTS = dict(MAX_EMAX=MAX_EMAX,MIN_ETINY=MIN_ETINY,InvalidOperation_trapped=True,
                             scope='fixed member-reference semantics; not ambient Decimal API side effects')
WORK_CONVENTION = {
    'lexical_control': 'named lexical classification, sign/exponent normalization and bounded exponent accumulation; excludes Python loop/index mechanics',
    'numeric_value': 'checked coefficient multiply/add, decimal scaling multiply, ties-even comparisons/increment; integer_divisions is always zero',
    'parser_preparation': 'compound byte grammar/underscore/digit/index/length/fraction maintenance, adjusted exponent, constructor/positivity/digit/range checks, scale/cut setup and branch selection; not summed into numeric arithmetic',
    'scope': 'named byte-parser primitives only; not Decimal compatibility, VM instructions, inference MACs, full deployment cost, or physical memory',
}


def parse_ascii_member_token(token, *, retain_record=True, work_observer=None):
    """Return (integer micro-kOhm, evidence); errors carry parser_record.

    Scalar values stay in int64. Exponent saturation is beyond every valid
    constructor value in this bounded interface. Only the written prefix of
    the real 1024-byte uninitialized digit store is inspected.
    """
    if type(retain_record)is not bool: raise ValueError('retain_record must be boolean')
    if work_observer is not None and not callable(work_observer): raise ValueError('work_observer must be callable or None')
    if type(token)is not bytes or not 1 <= len(token) <= MAX_TOKEN_BYTES:
        raise ValueError('member token must be exact bytes within1..8192')
    for byte in token:
        if byte>127 or byte in WHITESPACE: raise ValueError('member token must be ASCII without whitespace')
    counts=dict(input_byte_reads=len(token),digit_writes=0,digit_reads=0,exponent_digit_steps=0,
                decimal_accumulate_steps=0,scale_multiplications=0,sticky_digit_checks=0,round_increment_adds=0,
                checked_accumulate_overflows=0,round_increment_overflows=0)
    compatibility=dict(decimal_parse_calls=1)
    digits=watch_array(np.empty(MAX_DIGITS,dtype=np.uint8),'parser_digits');weak_digits=weakref.ref(digits)
    index=0;stored=0;length=0;fraction=0;exponent=0;sign=0
    branch='not_scaled';stage='lexical';output=None;failure=None
    work=dict(exponent_accumulate_steps=0,saturated_exponent_steps=0, exponent_sign_normalizations=0,
              exponent_fraction_normalizations=0, coefficient_multiplications=0,coefficient_adds=0,
              checked_accumulator_comparisons=0,decimal_scale_multiplications=0,decimal_scale_guard_comparisons=0,
              ties_even_comparisons=0,ties_even_increment_attempts=0,ties_even_increment_adds=0,
              round_overflow_comparisons=0,integer_divisions=0,adjusted_exponent_preparations=0,
              constructor_bound_validations=0,positivity_validations=0,digit_bound_validations=0,
              microkohm_range_validations=0,scale_cut_preparations=0,scale_branch_selections=0,fractional_rounding_preparations=0)
    def next_byte():
        nonlocal index
        while index<len(token):
            byte=token[index];index+=1;counts['input_byte_reads']+=1
            if byte!=95:return byte
        return None
    def fail(kind,message,at):
        nonlocal failure,stage
        failure=(kind,message);stage=at
    char=next_byte()
    if char in (43,45):sign=int(char==45);char=next_byte()
    if char is not None and char|32 in (105,110,115):
        target=b'inf'if char|32==105 else b'nan'if char|32==110 else b'snan'
        good=True
        for expected in target:
            if char is None or char|32!=expected:good=False;break
            char=next_byte()
        if good and target==b'inf'and char is not None:
            for expected in b'inity':
                if char is None or char|32!=expected:good=False;break
                char=next_byte()
        if good and target!=b'inf':
            while char is not None and 48<=char<=57:char=next_byte()
        if good and char is None:
            branch='special';fail(ValueError,'provider resistance must be finite and positive','finite')
        else:fail(ValueError,'invalid provider decimal','lexical')
    else:
        dot=False;seen=False;significant=False
        while char is not None and (48<=char<=57 or char==46 and not dot):
            if char==46:dot=True
            else:
                seen=True;fraction+=int(dot);digit=char-48
                if significant or digit:
                    significant=True;length+=1
                    if stored<MAX_DIGITS:
                        digits[stored]=digit;stored+=1;counts['digit_writes']+=1
            char=next_byte()
        exp_negative=False
        if char in (69,101):
            char=next_byte()
            if char in (43,45):exp_negative=char==45;char=next_byte()
            exp_seen=False
            while char is not None and 48<=char<=57:
                exp_seen=True;counts['exponent_digit_steps']+=1
                if exponent>=EXP_PREFIX_CAP:
                    exponent=EXP_CAP;work['saturated_exponent_steps']+=1
                else:
                    exponent=exponent*10+char-48;work['exponent_accumulate_steps']+=1
                char=next_byte()
            if not exp_seen:seen=False
        if not seen or char is not None:fail(ValueError,'invalid provider decimal','lexical')
        if exp_negative:exponent=-exponent;work['exponent_sign_normalizations']+=1
        exponent-=fraction;work['exponent_fraction_normalizations']+=1
        normalized=max(1,length);adjusted=exponent+normalized-1;work['adjusted_exponent_preparations']+=1
        if failure is None:work['constructor_bound_validations']+=1
        if failure is None and(exponent<MIN_ETINY or adjusted>MAX_EMAX):fail(ValueError,'invalid provider decimal','constructor')
        if failure is None:work['positivity_validations']+=1
        if failure is None and(sign or not significant):fail(ValueError,'provider resistance must be finite and positive','finite')
        if failure is None:
            compatibility['decimal_digits']=length
            work['digit_bound_validations']+=1
            if length>MAX_DIGITS:fail(ValueError,'provider decimal exceeds the 1024-digit parser bound','digit_bound')
        if failure is None:work['microkohm_range_validations']+=1
        if failure is None and adjusted+6>18:fail(OverflowError,'decimal micro-kOhm is outside signed int64','overflow')
        if failure is None:
            scale=exponent+6;cut=length+scale;work['scale_cut_preparations']+=1
            branch='nonnegative_scale'if scale>=0 else'tiny_scale'if -scale>length+1 else'fractional_scale'
            work['scale_branch_selections']+=1
            compatibility['decimal_scale_'+{'nonnegative_scale':'nonnegative','tiny_scale':'tiny','fractional_scale':'fractional'}[branch]+'_branches']=1
            value=0;overflow=False;parity=0
            for at in range(length if scale>=0 else max(0,cut)):
                digit=int(digits[at]);counts['digit_reads']+=1;parity=digit&1
                if not overflow:
                    work['checked_accumulator_comparisons']+=1
                    if value>922337203685477580:
                        overflow=True
                    else:
                        work['checked_accumulator_comparisons']+=1
                        if value==922337203685477580:
                            work['checked_accumulator_comparisons']+=1
                            if digit>7:overflow=True
                    if overflow:counts['checked_accumulate_overflows']+=1
                    else:
                        value=value*10+digit;counts['decimal_accumulate_steps']+=1;work['coefficient_multiplications']+=1;work['coefficient_adds']+=1
            if scale>=0:
                for _ in range(scale):
                    if not overflow:
                        work['decimal_scale_guard_comparisons']+=1
                        if value>922337203685477580:overflow=True;counts['checked_accumulate_overflows']+=1
                        else:value*=10;counts['scale_multiplications']+=1;work['decimal_scale_multiplications']+=1
            elif branch=='fractional_scale':
                work['fractional_rounding_preparations']+=1
                first=0;sticky=False
                if cut>=0:
                    first=int(digits[cut]);counts['digit_reads']+=1
                    for at in range(cut+1,length):
                        digit=int(digits[at]);counts['digit_reads']+=1;counts['sticky_digit_checks']+=1
                        if digit:sticky=True;break
                work['ties_even_comparisons']+=1
                if first>5:above=True
                else:
                    work['ties_even_comparisons']+=1
                    above=first==5 and sticky
                work['ties_even_comparisons']+=1
                equal=first==5 and not sticky
                compatibility.update(integer_divisions=1,ratio_rounding_half_checks=1,rounding_complement_subtracts=1,
                                     ratio_nearest_even_branches=1 if above else 2,rounding_sign_comparisons=1)
                if equal:compatibility['rounding_parity_checks']=1
                if above or equal and parity:
                    work['ties_even_increment_attempts']+=1
                    compatibility['rounding_increment_adds']=1
                    if not overflow:work['round_overflow_comparisons']+=1
                    if overflow or value==I64_MAX:overflow=True;counts['round_increment_overflows']+=1
                    else:value+=1;counts['round_increment_adds']+=1;work['ties_even_increment_adds']+=1
            if overflow:fail(OverflowError,'decimal micro-kOhm is outside signed int64','overflow')
            else:output=value;stage='accepted'
    # Finish the byte scan even for malformed syntax. No numeric rejection is
    # substituted for an already established grammar error.
    while index<len(token):next_byte()
    prefix=digits[:stored].tobytes()if retain_record else b''
    events=[dict(operation='allocate',field='digit_buffer_u8',bytes=MAX_DIGITS),
            dict(operation='write',field='digit_buffer_prefix_u8',bytes=stored),
            dict(operation='read',field='digit_buffer_prefix_u8',bytes=counts['digit_reads'])]
    if failure is None:
        cell=watch_array(np.empty(1,dtype='<i8'),'parser_result');weak_cell=weakref.ref(cell);cell[0]=output;output=int(cell[0]);del cell
        if weak_cell()is not None:raise RuntimeError('parser result array remains live')
        events.extend([dict(operation='allocate',field='result_i64',bytes=8),dict(operation='write',field='result_i64',bytes=8),
                       dict(operation='read',field='result_i64',bytes=8),dict(operation='release',field='result_i64',bytes=8)])
    del digits
    if weak_digits()is not None:raise RuntimeError('parser digit array remains live')
    events.append(dict(operation='release',field='digit_buffer_u8',bytes=MAX_DIGITS))
    record=None
    if retain_record:
        record=dict(schema='autorole.gas-ascii-member-parser.v1',source='src/autorole/data/gas_ascii_member_parser.py',
            token_hex=token.hex(),token_sha256=hashlib.sha256(token).hexdigest(),grammar_branch=branch,digit_prefix_u8_hex=prefix.hex(),
            scalar_state=dict(sign=sign,coefficient_digits=max(1,length),stored_digits=stored,effective_exponent=exponent),
            result_microkohm=output,error=None if failure is None else dict(type=failure[0].__name__,message=failure[1],stage=stage),
            actual=dict(events=events,counts=counts,logical_read_bytes=counts['input_byte_reads']+counts['digit_reads']+(8 if failure is None else 0),
                        logical_write_bytes=stored+(8 if failure is None else 0),known_peak_bytes=1032 if failure is None else 1024,
                        end_owned_bytes=0,weak_array_release_observed=True),
            compatibility_counts=compatibility,reference_constraints=dict(REFERENCE_CONSTRAINTS),
            scope=SCOPE,excludes=EXCLUDES,complete_deployment_cost=False,native_member_admission=False)
    if failure is not None:
        if work_observer is not None: work_observer(dict(source='src/autorole/data/gas_ascii_member_parser.py',token_sha256=hashlib.sha256(token).hexdigest(),outcome='error',error_type=failure[0].__name__,grammar_branch=branch,counts=work,convention=WORK_CONVENTION))
        error=failure[0](failure[1]);error.parser_record=record;raise error
    if work_observer is not None: work_observer(dict(source='src/autorole/data/gas_ascii_member_parser.py',token_sha256=hashlib.sha256(token).hexdigest(),outcome='accepted',result_microkohm=output,grammar_branch=branch,counts=work,convention=WORK_CONVENTION))
    return output,record


__all__=['parse_ascii_member_token','WORK_CONVENTION']
