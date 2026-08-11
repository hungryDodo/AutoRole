import numpy as np
import pytest
from pathlib import Path
import shutil
import subprocess
from autorole.graph.mailbox import Mailbox


def test_mailbox_update_and_ttl():
    mb = Mailbox(num_nodes=3, max_neighbors=2, message_dim=4, ttl=1)
    outgoing = np.ones((3,4), dtype=np.float32)
    neighbors = np.array([[1,-1],[0,2],[-1,-1]], dtype=np.int32)
    mb.update_from_topology(outgoing, neighbors)
    assert mb.state.valid[0,0] == 1
    mb.update_from_topology(outgoing * 2, neighbors)
    assert mb.state.payload[0, 0, 0] == 2
    mb.tick(); mb.tick()
    assert mb.state.valid[0,0] == 0


def test_mailbox_rejects_equal_or_stale_sequence_and_accepts_uint16_wrap():
    mailbox = Mailbox(num_nodes=1, max_neighbors=2, message_dim=2, ttl=4)
    assert mailbox.accept(0, sender=7, sequence=65534, payload=np.array([1.0, 2.0]))
    assert not mailbox.accept(0, sender=7, sequence=65534, payload=np.array([3.0, 4.0]))
    assert not mailbox.accept(0, sender=7, sequence=65533, payload=np.array([3.0, 4.0]))
    assert mailbox.accept(0, sender=7, sequence=0, payload=np.array([5.0, 6.0]))
    np.testing.assert_array_equal(mailbox.state.payload[0, 0], [5.0, 6.0])


def test_mailbox_rejects_out_of_domain_sender_sequence_and_payload_shape():
    mailbox = Mailbox(num_nodes=1, max_neighbors=2, message_dim=2, ttl=4)
    with pytest.raises(ValueError, match="sender"):
        mailbox.accept(0, sender=65535, sequence=1, payload=np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="sequence"):
        mailbox.accept(0, sender=1, sequence=65536, payload=np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="payload"):
        mailbox.accept(0, sender=1, sequence=1, payload=np.array([0.0]))
    with pytest.raises(ValueError, match="sender"):
        mailbox.accept(0, sender=1.5, sequence=1, payload=np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="sequence"):
        mailbox.accept(0, sender=1, sequence=True, payload=np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="receiver"):
        mailbox.accept(False, sender=1, sequence=1, payload=np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="payload"):
        mailbox.accept(0, sender=1, sequence=1, payload=np.array([0.0, np.nan]))


def test_full_mailbox_replaces_oldest_valid_slot():
    mailbox = Mailbox(num_nodes=1, max_neighbors=2, message_dim=1, ttl=8)
    assert mailbox.accept(0, sender=10, sequence=1, payload=np.array([1.0]))
    assert mailbox.accept(0, sender=11, sequence=1, payload=np.array([2.0]))
    mailbox.state.age[0] = [3.0, 7.0]
    assert mailbox.accept(0, sender=12, sequence=1, payload=np.array([3.0]))
    assert mailbox.state.sender[0].tolist() == [10, 12]


def test_mailbox_canonicalizes_sender_slots_after_arrival_expiry_and_replacement():
    """The neural slot index is a sender identity order, never arrival order."""
    forward = Mailbox(num_nodes=1, max_neighbors=2, message_dim=1, ttl=1)
    reverse = Mailbox(num_nodes=1, max_neighbors=2, message_dim=1, ttl=1)
    deliveries = ((3, 11), (1, 21))
    for sender, value in deliveries:
        assert forward.accept(0, sender=sender, sequence=4, payload=np.array([value]))
    for sender, value in reversed(deliveries):
        assert reverse.accept(0, sender=sender, sequence=4, payload=np.array([value]))
    for mailbox in (forward, reverse):
        assert mailbox.state.sender[0].tolist() == [1, 3]
        assert mailbox.state.payload[0, :, 0].tolist() == [21.0, 11.0]
        mailbox.tick()
        assert mailbox.accept(0, sender=1, sequence=5, payload=np.array([22]))
        assert mailbox.accept(0, sender=2, sequence=5, payload=np.array([31]))
        assert mailbox.state.sender[0].tolist() == [1, 2]
        mailbox.tick()
        assert mailbox.accept(0, sender=2, sequence=6, payload=np.array([32]))
        mailbox.tick()
        assert mailbox.state.sender[0].tolist() == [2, 0xFFFF]
        assert mailbox.state.valid[0].tolist() == [1.0, 0.0]
    np.testing.assert_array_equal(forward.state.payload, reverse.state.payload)
    np.testing.assert_array_equal(forward.state.age, reverse.state.age)
    np.testing.assert_array_equal(forward.state.valid, reverse.state.valid)
    np.testing.assert_array_equal(forward.state.sender, reverse.state.sender)


def test_cpp_mailbox_rejects_stale_sequence_and_accepts_uint16_wrap(tmp_path: Path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the mailbox contract test")
    harness = tmp_path / "mailbox_contract.cpp"
    binary = tmp_path / "mailbox_contract"
    harness.write_text(
        """
#include <stdint.h>
#include <string.h>
#include "mailbox.h"
int main() {
  Mailbox box;
  int8_t initial[AUTOROLE_MESSAGE_DIM] = {};
  int8_t replacement[AUTOROLE_MESSAGE_DIM] = {};
  replacement[0] = 9;
  mailbox_init(&box);
  if (!mailbox_update(&box, 7U, 65534U, initial)) return 1;
  if (mailbox_update(&box, 7U, 65534U, replacement)) return 2;
  if (mailbox_update(&box, 7U, 65533U, replacement)) return 3;
  if (!mailbox_update(&box, 7U, 0U, replacement)) return 4;
  if (box.slots[0].payload[0] != 9 || box.slots[0].seq != 0U) return 5;
  if (mailbox_update(&box, kAutoRoleMailboxEmptySenderId, 1U, replacement)) return 6;
  Mailbox full;
  mailbox_init(&full);
  if (!mailbox_update(&full, 10U, 1U, initial)) return 7;
  if (!mailbox_update(&full, 11U, 1U, initial)) return 8;
  full.slots[0].age = 3U;
  full.slots[1].age = 7U;
  if (!mailbox_update(&full, 12U, 1U, replacement)) return 9;
  if (full.slots[0].sender_id != 10U || full.slots[1].sender_id != 12U) return 10;
  Mailbox first;
  Mailbox second;
  mailbox_init(&first);
  mailbox_init(&second);
  int8_t sender_one[AUTOROLE_MESSAGE_DIM] = {};
  int8_t sender_three[AUTOROLE_MESSAGE_DIM] = {};
  int8_t sender_two[AUTOROLE_MESSAGE_DIM] = {};
  sender_one[0] = 21;
  sender_three[0] = 11;
  sender_two[0] = 31;
  if (!mailbox_update(&first, 3U, 4U, sender_three)) return 11;
  if (!mailbox_update(&first, 1U, 4U, sender_one)) return 12;
  if (!mailbox_update(&second, 1U, 4U, sender_one)) return 13;
  if (!mailbox_update(&second, 3U, 4U, sender_three)) return 14;
  if (memcmp(&first, &second, sizeof(Mailbox)) != 0) return 15;
  mailbox_tick(&first, 1U);
  if (!mailbox_update(&first, 1U, 5U, sender_one)) return 16;
  if (!mailbox_update(&first, 2U, 5U, sender_two)) return 16;
  if (first.slots[0].sender_id != 1U || first.slots[1].sender_id != 2U) return 17;
  mailbox_tick(&first, 1U);
  if (!mailbox_update(&first, 2U, 6U, sender_two)) return 18;
  mailbox_tick(&first, 1U);
  if (first.slots[0].sender_id != 2U ||
      first.slots[1].sender_id != kAutoRoleMailboxEmptySenderId ||
      !first.slots[0].valid || first.slots[1].valid) return 19;
  return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-DAUTOROLE_MAX_NEIGHBORS=2",
            f"-I{Path('firmware/nrf52840/include').resolve()}",
            str(harness),
            str(Path("firmware/nrf52840/src/mailbox.cpp").resolve()),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)
