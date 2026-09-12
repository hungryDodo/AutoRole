from __future__ import annotations

import numpy as np
import pytest
import torch

from autorole.data.local_receipt_history import LocalReceiptHistory
from autorole.data.local_set_decoder import LocalSetBatch, LocalSetDecoder, snapshot_batch


def _frame(receipts=(("a", [2.0]), ("b", [3.0])), own=None):
    history = LocalReceiptHistory(1, 4)
    return history.advance(0, own, receipts)


def test_set_order_padding_nan_and_gradient_are_inert() -> None:
    torch.manual_seed(2)
    model = LocalSetDecoder(1, 5, mode="direct")
    left = snapshot_batch([_frame()], 1, 3)
    right = snapshot_batch([_frame((("b", [3.0]), ("a", [2.0])) )], 1, 3)
    tokens = left.receipt_tokens.detach().clone().requires_grad_()
    tokens.data[0, 2] = float("nan")
    padded = LocalSetBatch(left.own_features, tokens, left.receipt_mask)
    actual, _ = model(padded)
    expected, _ = model(right)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert torch.all(tokens.grad[0, 2] == 0)


def test_unknown_own_and_prior_slots_are_canonicalized_before_transforms() -> None:
    torch.manual_seed(22)
    model = LocalSetDecoder(1, 5, mode="direct")
    base = snapshot_batch([_frame((("a", [2.0]),))], 1)
    altered_own = base.own_features.clone().requires_grad_()
    altered_tokens = base.receipt_tokens.clone().requires_grad_()
    # Both masks are zero in this first frame.  These are placeholders, not observations.
    altered_own.data[0, 0] = float("nan")
    altered_own.data[0, 1] = 1e30
    altered_own.data[0, -1] = float("nan")
    altered_tokens.data[0, 0, 1] = float("nan")
    altered_tokens.data[0, 0, -2] = 1e30
    altered = LocalSetBatch(altered_own, altered_tokens, base.receipt_mask)
    expected, _ = model(base)
    actual, _ = model(altered)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert altered_own.grad[0, 0] == 0 and altered_own.grad[0, 1] == 0
    assert altered_tokens.grad[0, 0, 1] == 0 and altered_tokens.grad[0, 0, -2] == 0


def test_empty_receipts_and_batching_independence() -> None:
    torch.manual_seed(3)
    model = LocalSetDecoder(1, 4, mode="direct")
    empty = snapshot_batch([_frame(())], 1, 2)
    other = snapshot_batch([_frame((("a", [7.0]),))], 1, 2)
    both = snapshot_batch([_frame(()), _frame((("a", [7.0]),))], 1, 2)
    assert both.receipt_mask[0].sum() == 0
    one, _ = model(empty)
    batched, _ = model(both)
    torch.testing.assert_close(one[0], batched[0])
    assert torch.isfinite(model(other)[0]).all()


def test_prefix_causality_external_state_and_reset() -> None:
    torch.manual_seed(4)
    model = LocalSetDecoder(1, 4, mode="gru")
    sequence = [(0, [1.0], [("a", [2.0])]), (1, None, []), (2, None, [("a", [4.0])])]
    whole, replay = LocalReceiptHistory(1, 2), LocalReceiptHistory(1, 2)
    state = None
    for step, own, receipts in sequence[:-1]:
        _, state = model(snapshot_batch([whole.advance(step, own, receipts)], 1), state)
        replay.advance(step, own, receipts)
    prediction, after = model(snapshot_batch([whole.advance(*sequence[-1])], 1), state)
    expected, expected_state = model(snapshot_batch([replay.advance(*sequence[-1])], 1), state)
    torch.testing.assert_close(prediction, expected)
    torch.testing.assert_close(after, expected_state)
    reset_prediction, reset_state = model(snapshot_batch([_frame(())], 1), state, torch.tensor([True]))
    zero_prediction, zero_state = model(snapshot_batch([_frame(())], 1), torch.zeros_like(state))
    torch.testing.assert_close(reset_prediction, zero_prediction)
    torch.testing.assert_close(reset_state, zero_state)


def test_current_own_value_is_an_exact_copy_while_gru_updates() -> None:
    torch.manual_seed(5)
    model = LocalSetDecoder(2, 4, mode="gru")
    history = LocalReceiptHistory(2, 1)
    frame = history.advance(0, [8.0, -3.0])
    prediction, state = model(snapshot_batch([frame], 2))
    torch.testing.assert_close(prediction[0], torch.tensor([8.0, -3.0]))
    assert state is not None and not torch.equal(state, torch.zeros_like(state))


def test_adapter_relabeling_drops_node_ids() -> None:
    left, right = LocalReceiptHistory(1, 2), LocalReceiptHistory(1, 2)
    a = left.advance(0, received=[("node-a", [1.0]), (17, [2.0])])
    b = right.advance(0, received=[("renamed", [1.0]), (99, [2.0])])
    first, second = snapshot_batch([a], 1), snapshot_batch([b], 1)
    torch.testing.assert_close(first.own_features, second.own_features)
    torch.testing.assert_close(first.receipt_tokens, second.receipt_tokens)
    assert not hasattr(first, "node_ids")


def test_malformed_inputs_are_rejected() -> None:
    frame = _frame()
    with pytest.raises(ValueError):
        snapshot_batch([frame], 1, 1)
    batch = snapshot_batch([frame], 1)
    bad_tokens = batch.receipt_tokens.clone()
    bad_tokens[0, 0, 0] = float("nan")
    bad_valid = LocalSetBatch(batch.own_features, bad_tokens, batch.receipt_mask)
    with pytest.raises(ValueError, match="valid receipt"):
        LocalSetDecoder(1, 3)(bad_valid)
    with pytest.raises(ValueError, match="direct mode"):
        LocalSetDecoder(1, 3, mode="direct")(batch, torch.zeros(1, 3))
    with pytest.raises(ValueError, match="reset"):
        LocalSetDecoder(1, 3)(batch, reset=torch.ones(1))
    bad_own = LocalSetBatch(torch.full_like(batch.own_features, float("nan")), batch.receipt_tokens, batch.receipt_mask)
    with pytest.raises(ValueError, match="own known masks"):
        LocalSetDecoder(1, 3)(bad_own)


def test_direct_mode_is_deterministic_and_parameter_count_is_available() -> None:
    torch.manual_seed(6)
    model = LocalSetDecoder(1, 4, mode="direct")
    batch = snapshot_batch([_frame(())], 1)
    first, state = model(batch)
    second, again = model(batch)
    torch.testing.assert_close(first, second)
    assert state is again is None
    assert model.parameter_count() == sum(p.numel() for p in model.parameters()) > 0


def test_recurrent_loss_backpropagates_through_history_without_mutating_input_state() -> None:
    torch.manual_seed(91)
    model = LocalSetDecoder(1, 8, mode='gru')
    history = LocalReceiptHistory(1, 2)
    first = snapshot_batch([history.advance(0, [2.], [('a', [3.])])], 1)
    _, state = model(first)
    state.retain_grad()
    saved = state.detach().clone()
    second = snapshot_batch([history.advance(1)], 1)
    prediction, _ = model(second, state)
    prediction.square().sum().backward()
    assert torch.isfinite(state.grad).all() and state.grad.abs().sum() > 0
    assert torch.isfinite(model.cell.weight_hh.grad).all()
    torch.testing.assert_close(state, saved)
    empty = snapshot_batch([LocalReceiptHistory(1, 0).advance(0)], 1, 0)
    assert torch.isfinite(model(empty)[0]).all()


@pytest.mark.parametrize('mode', ['direct', 'gru'])
def test_zero_head_hold_residual_is_the_legal_local_hold(mode: str) -> None:
    model = LocalSetDecoder(1, 4, mode=mode, prediction_mode='hold_residual', zero_head=True)
    history = LocalReceiptHistory(1, 1)
    unknown = snapshot_batch([history.advance(0)], 1)
    torch.testing.assert_close(model(unknown)[0], torch.zeros(1, 1))
    receipt_only = snapshot_batch([history.advance(1, received=[('other', [9.0])])], 1)
    torch.testing.assert_close(model(receipt_only)[0], torch.zeros(1, 1))
    held = snapshot_batch([history.advance(2, [2.5]), history.advance(3)], 1)
    prediction, _ = model(held)
    # The observed current row remains an exact copy; the next unsensed row holds its prior.
    torch.testing.assert_close(prediction[:, 0], torch.tensor([2.5, 2.5]))


@pytest.mark.parametrize('mode', ['direct', 'gru'])
def test_zero_head_absolute_and_residual_correction(mode: str) -> None:
    absolute = LocalSetDecoder(1, 4, mode=mode, prediction_mode='absolute', zero_head=True)
    residual = LocalSetDecoder(1, 4, mode=mode, prediction_mode='hold_residual', zero_head=True)
    history = LocalReceiptHistory(1, 1)
    history.advance(0, [2.5])
    batch = snapshot_batch([history.advance(1)], 1)
    torch.testing.assert_close(absolute(batch)[0], torch.zeros(1, 1))
    torch.testing.assert_close(residual(batch)[0], torch.tensor([[2.5]]))
    with torch.no_grad():
        residual.head.bias.fill_(1.25)
    torch.testing.assert_close(residual(batch)[0], torch.tensor([[3.75]]))


@pytest.mark.parametrize('mode', ['direct', 'gru'])
def test_prediction_options_add_no_parameters_and_validate(mode: str) -> None:
    baseline = LocalSetDecoder(1, 4, mode=mode)
    residual = LocalSetDecoder(1, 4, mode=mode, prediction_mode='hold_residual', zero_head=True)
    assert baseline.parameter_count() == residual.parameter_count()
    with pytest.raises(ValueError, match='prediction_mode'):
        LocalSetDecoder(1, 4, mode=mode, prediction_mode='invalid')
    with pytest.raises(ValueError, match='prediction_mode'):
        LocalSetDecoder(1, 4, mode=mode, prediction_mode=[])
    with pytest.raises(ValueError, match='zero_head'):
        LocalSetDecoder(1, 4, mode=mode, zero_head=1)


def test_residual_mode_does_not_change_gru_state() -> None:
    torch.manual_seed(77)
    absolute = LocalSetDecoder(1, 4, mode='gru', prediction_mode='absolute')
    torch.manual_seed(77)
    residual = LocalSetDecoder(1, 4, mode='gru', prediction_mode='hold_residual')
    history = LocalReceiptHistory(1, 1)
    batch = snapshot_batch([history.advance(0, [2.5]), history.advance(1)], 1)
    _, absolute_state = absolute(batch)
    _, residual_state = residual(batch)
    torch.testing.assert_close(absolute_state, residual_state)
