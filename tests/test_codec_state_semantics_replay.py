from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import replay_codec_state_semantics as replay


def test_compiled_delta_is_exact_base_state_relabeling():
    for bits,F,U in replay.delta_codebooks():
        assert replay.compiled_delta(bits)==(F,U)


def test_fraction_dp_keeps_probability_mass_and_base_delta_tie():
    for book,base_f,base_u in replay.base_codebooks():
        delta_f,delta_u=replay.compiled_delta(book)
        base=replay.evaluate(base_f,base_u)
        delta=replay.evaluate(delta_f,delta_u)
        assert base['correct_windows']==delta['correct_windows']
        assert base['NLL_nats_per_window']==delta['NLL_nats_per_window']
        assert sum(v['numerator']/v['denominator'] for v in base['terminal_state_mass'].values())==1


def test_no_grant_silence_is_uninformative_but_authorized_zero_is_not():
    F,U=next((F,U) for book,F,U in replay.base_codebooks() if book==0)
    accuracy,nll,_=replay.epoch_value(F,U,(0,0))
    assert accuracy > 1/4
    assert nll < __import__('math').log(4)


def test_expired_reference_is_reset_before_selecting_a_conditional_partition():
    F,U=replay.bits(16,6),replay.bits(15,4)
    a=replay.epoch_value(F,U,(1,2))
    b=replay.epoch_value(F,U,(0,3))
    assert a==b and a[0]==replay.Fraction(3,8)


def test_four_families_have_the_frozen_1104_literal_rows():
    assert sum(1 for _ in replay.base_codebooks())==8
    assert sum(1 for _ in replay.ordinary_codebooks())==64
    assert sum(1 for _ in replay.delta_codebooks())==8
    assert sum(1 for _ in replay.generic_codebooks())==1024
