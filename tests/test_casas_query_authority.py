import pytest

from autorole.data.casas_query_authority import (
    TokenAuthority, decode_grant, encode_grant, explicit_grants, lease_grants,
)


def test_canonical_packet_roundtrip_and_uint32_end_boundary():
    packet = encode_grant(30, (1 << 32) - 30, 30, 1)
    grant = decode_grant(packet)
    assert (grant.node, grant.valid_from, grant.span, grant.schedule) == (30, (1 << 32) - 30, 30, 1)
    assert grant.end == 1 << 32
    with pytest.raises(ValueError):
        encode_grant(0, (1 << 32) - 29, 30, 0)


@pytest.mark.parametrize("packet", [b"", b"\0" * 5, b"\0" * 7, bytes([31]) + b"\0" * 5,
                                     (1 << 43).to_bytes(6, "little")])
def test_decode_rejects_bad_width_node_span_or_padding(packet):
    with pytest.raises(ValueError):
        decode_grant(packet)
    with pytest.raises(ValueError):
        encode_grant(True, 1, 1, 0)


def test_receipt_is_causal_and_foreign_or_missing_tokens_do_not_authorize():
    authority = TokenAuthority()
    authority.receive(encode_grant(4, 11, 3, 1), 10)
    assert not authority.allowed(4, 10)
    assert authority.allowed(4, 11)
    assert not authority.allowed(3, 11)
    assert authority.active_queries(11) == (4,)
    assert not authority.allowed(4, 14)
    assert authority.packed_state(14)[4 * 6:5 * 6] == b"\0" * 6


def test_replay_live_replacement_and_batch_validation_are_atomic():
    authority = TokenAuthority()
    first = encode_grant(2, 6, 4, 1)
    authority.receive(first, 5)
    before = authority.packed_state()
    with pytest.raises(ValueError):
        authority.receive(encode_grant(2, 7, 1, 1), 6)
    with pytest.raises(ValueError):
        authority.receive(first, 10)
    with pytest.raises(ValueError):
        authority.receive(encode_grant(2, 10, 1, 1), 10)
    assert authority.packed_state() == before
    with pytest.raises(ValueError):
        authority.receive_batch((encode_grant(5, 12, 1, 1), encode_grant(5, 13, 1, 1)), 11)
    assert not authority.has_grant(5)


def test_future_token_cannot_be_overwritten_and_expired_replay_is_stale():
    authority = TokenAuthority()
    authority.receive(encode_grant(7, 20, 2, 1), 10)
    with pytest.raises(ValueError):
        authority.receive(encode_grant(7, 21, 1, 1), 11)
    # After expiry, a delayed original packet is still rejected by its start.
    with pytest.raises(ValueError):
        authority.receive(encode_grant(7, 20, 2, 1), 23)
    assert authority.packed_state(23)[7 * 6:8 * 6] == b"\0" * 6


def test_schedule_semantics_and_explicit_controller_grants():
    authority = TokenAuthority()
    cyclic = lease_grants("cyclic", (2, 8), 0)
    for packet in cyclic:
        authority.receive(packet, 0)
    assert authority.active_queries(16) == ((2 * 16) % 31, (2 * 16 + 1) % 31)
    assert not authority.allowed(0, 15)
    private = TokenAuthority()
    private.receive_batch(explicit_grants((2, 8), 40), 40)
    assert private.active_queries(41) == (2, 8)
    assert private.active_queries(42) == ()
