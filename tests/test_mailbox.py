import numpy as np
from autorole.graph.mailbox import Mailbox


def test_mailbox_update_and_ttl():
    mb = Mailbox(num_nodes=3, max_neighbors=2, message_dim=4, ttl=1)
    outgoing = np.ones((3,4), dtype=np.float32)
    neighbors = np.array([[1,-1],[0,2],[-1,-1]], dtype=np.int32)
    mb.update_from_topology(outgoing, neighbors)
    assert mb.state.valid[0,0] == 1
    mb.tick(); mb.tick()
    assert mb.state.valid[0,0] == 0
