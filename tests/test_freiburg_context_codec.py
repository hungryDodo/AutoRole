import struct

import numpy as np
import pytest

from autorole.models.freiburg_context_codec import decode_context, encode_context, reconstruct_frames


def _frame(sender: int, tick: int, code: int, valid: int) -> bytes:
    """Independent scalar reference: little-endian fields, not the codec's structs."""
    return bytes((sender & 255, sender >> 8)) + tick.to_bytes(4, "little") + bytes((code & 255, valid))


@pytest.mark.parametrize("code", [-127, 0, 127])
@pytest.mark.parametrize("valid", [False, True, 0, 1])
def test_compact_codec_reconstructs_public_header(code: int, valid: bool | int) -> None:
    if not valid and code:
        with pytest.raises(ValueError):
            encode_context(code, valid)
        return
    payload = encode_context(code, valid)
    assert payload == bytes((code & 255, int(valid)))
    assert decode_context(payload, 65535, 2**32 - 1) == _frame(65535, 2**32 - 1, code, int(valid))


def test_absence_is_not_an_invalid_present_payload() -> None:
    assert decode_context(None, 9, 4) == b"\0" * 8
    invalid = encode_context(0, False)
    assert decode_context(invalid, 9, 4) == _frame(9, 4, 0, 0)


def test_context_changes_reconstructed_header() -> None:
    payload = encode_context(-7, True)
    assert decode_context(payload, 3, 11) != decode_context(payload, 4, 11)
    assert decode_context(payload, 3, 11) != decode_context(payload, 3, 12)


@pytest.mark.parametrize("payload", [b"", b"\0", b"\0\0\0", b"\x80\x01", b"\x01\x02", b"\x01\x00"])
def test_decoder_rejects_bad_lengths_flags_and_nonzero_invalid_code(payload: bytes) -> None:
    with pytest.raises(ValueError):
        decode_context(payload, 0, 0)


@pytest.mark.parametrize("sender,tick", [(True, 0), (0.0, 0), (0, False), (0, 1.5), (-1, 0), (0, 2**32)])
def test_public_context_domains_are_strict(sender: object, tick: object) -> None:
    with pytest.raises(ValueError):
        decode_context(None, sender, tick)  # type: ignore[arg-type]


@pytest.mark.parametrize("code,valid", [(-128, True), (128, True), (0.0, True), (0, 2), (0, 1.0)])
def test_encoder_domains_are_strict(code: object, valid: object) -> None:
    with pytest.raises(ValueError):
        encode_context(code, valid)  # type: ignore[arg-type]


def test_reconstruct_frames_uses_only_compact_bytes_and_public_context() -> None:
    compact = np.array([[[[127, 1], [0, 0]]], [[[129, 1], [99, 1]]]], dtype=np.uint8)
    present = np.array([[[True, False]], [[True, True]]])
    actual = reconstruct_frames(compact, present, np.array([513], dtype=np.int64))
    expected = np.array(
        [[[_frame(513, 0, 127, 1), b"\0" * 8]], [[_frame(513, 1, -127, 1), _frame(513, 1, 99, 1)]]],
        dtype="|S8",
    ).view(np.uint8).reshape(2, 1, 2, 8)
    assert actual.dtype == np.uint8
    assert np.array_equal(actual, expected)


def test_reconstruct_rejects_invalid_present_bytes_and_wrong_shapes() -> None:
    compact = np.zeros((1, 1, 1, 2), dtype=np.uint8)
    present = np.ones((1, 1, 1), dtype=bool)
    with pytest.raises(ValueError):
        reconstruct_frames(np.zeros((1, 1, 1, 8), dtype=np.uint8), present, np.array([0]))
    compact[0, 0, 0] = (128, 1)
    with pytest.raises(ValueError):
        reconstruct_frames(compact, present, np.array([0]))


def test_poisoned_legacy_header_is_not_a_compact_payload() -> None:
    with pytest.raises(ValueError):
        decode_context(struct.pack("<HIbB", 7, 8, 9, 1), 7, 8)
