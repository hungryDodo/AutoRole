"""Fixed-slot logical rendezvous accounting; no measured radio or energy."""
import struct

import numpy as np

RENDEZVOUS_POLICIES = ('fixed_dense', 'fixed_sparse2', 'fixed_sparse3', 'paid_watch')
LEASE_POLICIES = (*RENDEZVOUS_POLICIES, 'ack_clear2')
PROMISE_POLICIES = (*LEASE_POLICIES, 'ack_promise2')
BEACON = struct.Struct('<IB')
BEACON_BYTES = BEACON.size + 8


class Rendezvous:
    """Receiver uses its expired cache; each source sees only its own state and ACKs."""
    def __init__(self, policy, shape, budget, beacon_erased):
        self.hours, self.nodes = shape
        if policy not in PROMISE_POLICIES or self.nodes != 8 or budget != 4:
            raise ValueError('rendezvous requires declared N8 K4 policy')
        if policy == 'ack_promise2' and self.hours + 5 > 2**32 - 1:
            raise ValueError('promise deadline exceeds uint32 clock')
        self.policy, self.budget = policy, budget
        self.erased = np.asarray(beacon_erased)
        if self.erased.dtype != np.bool_ or self.erased.shape != shape:
            raise ValueError('beacon erasures must be boolean T-by-N')
        self.known = np.full(self.nodes, 7, dtype=np.uint8)
        self.plan = 7
        self.awake, self.control, self.plans, self.known_history = [], [], [], []
        self.listen, self.decode = [], []
        self.deferred_masks = [0] * self.hours
        self.deferred = 0
        self.tx = np.zeros((self.hours, 2 * budget), dtype=np.int64)
        self.rx = np.zeros_like(self.tx)
        self.beacon_attempts = self.beacon_rx = self.sink_listens = 0
        if policy == 'ack_clear2':
            self.lease_until = np.full(self.nodes, -1, dtype=np.int64)
            self.lease_grants = self.lease_revocations = 0
        if policy == 'ack_promise2':
            self.known_until = np.full(self.nodes, -1, dtype=np.int64)
            self.sink_until = 0
            self.binding_history = []
            self.offered_deadlines = np.zeros(shape, dtype=np.uint32)
            self.promise_offers = self.promise_decodes = self.promise_extensions = 0

    def owner(self, hour, slot):
        return (self.budget * hour + slot + hour // 6) % self.nodes

    def begin(self, hour, cache, flags, ack_flags, pending):
        slot = hour % 6
        listen = decode = 0
        if self.policy == 'paid_watch' and slot == 0:
            self.plan = 63 if np.any(cache == 2) else 7
            self.known[:] = 7
            BEACON.pack(hour // 6, self.plan)
            self.beacon_attempts += 1
            sink = 1 << self.nodes
            self.tx[hour, 0] |= sink
            self.rx[hour, 1] |= sink
            for node in range(self.nodes):
                if flags[node] != ack_flags[node] or pending[node] or flags[node] == 2:
                    bit = 1 << node
                    listen |= bit
                    self.rx[hour, 0] |= bit
                    if not self.erased[hour, node]:
                        decode |= bit
                        self.known[node] = self.plan
                        self.beacon_rx += 1
        elif self.policy == 'ack_promise2':
            self.plan = 63 if np.any(cache == 2) or hour < self.sink_until else 3
            self.known[:] = np.where(hour < self.known_until, 63, 3)
            self.binding_history.append(self.sink_until if hour < self.sink_until else 0)
        elif self.policy == 'ack_clear2':
            self.plan = 63 if np.any(cache == 2) else 3
            self.known[:] = np.where(hour < self.lease_until, 63, 3)
        elif self.policy != 'paid_watch':
            self.plan = {'fixed_dense': 63, 'fixed_sparse2': 3, 'fixed_sparse3': 7}[self.policy]
            self.known[:] = self.plan
        awake = bool(self.plan & (1 << slot))
        control = self.policy == 'paid_watch' and slot == 0
        self.awake.append(awake)
        self.control.append(control)
        self.plans.append(self.plan)
        self.listen.append(listen)
        self.decode.append(decode)
        self.known_history.append(self.known.tolist())

    def slot(self, hour, slot, node, wants, flag=None):
        if self.control[-1] and slot == 0:
            if wants:
                self.deferred += 1
                self.deferred_masks[hour] |= 1 << node
            return False
        active = self.awake[-1]
        if active:
            sink = 1 << self.nodes
            self.rx[hour, 2 * slot] |= sink
            self.sink_listens += 1
        if self.policy == 'ack_promise2':
            permitted = hour % 6 < 2 or hour < self.known_until[node]
        elif self.policy == 'ack_clear2':
            permitted = hour % 6 < 2 or (flag != 2 and hour < self.lease_until[node])
        else:
            permitted = active and bool(int(self.known[node]) & (1 << (hour % 6)))
        if wants and not permitted:
            self.deferred += 1
            self.deferred_masks[hour] |= 1 << node
        return bool(wants and permitted)

    def attempt(self, node, flag):
        if self.policy == 'ack_clear2' and flag != 2:
            if self.lease_until[node] >= 0:
                self.lease_revocations += 1
            self.lease_until[node] = -1

    def offer_ack(self, hour, node, cache):
        if self.policy != 'ack_promise2':
            return 0
        if np.any(cache == 2):
            new_until = max(self.sink_until, hour + 6)
            self.promise_extensions += new_until > self.sink_until
            self.sink_until = new_until
        deadline = self.sink_until if hour < self.sink_until else 0
        self.offered_deadlines[hour, node] = deadline
        self.promise_offers += 1
        return deadline

    def acknowledge(self, hour, node, flag, deadline=0):
        if self.policy == 'ack_clear2' and flag == 2:
            self.lease_until[node] = hour + 6
            self.lease_grants += 1
        elif self.policy == 'ack_promise2':
            self.known_until[node] = deadline
            self.promise_decodes += 1

    def transaction(self, hour, slot, node, sent, delivered):
        if self.control[-1] and slot == 0:
            return
        sink = 1 << self.nodes
        if sent:
            self.tx[hour, 2 * slot] |= 1 << node
            self.rx[hour, 2 * slot + 1] |= 1 << node
        if not self.awake[-1]:
            return
        if delivered:
            self.tx[hour, 2 * slot + 1] |= sink
        else:
            self.rx[hour, 2 * slot + 1] |= sink

    def finish(self):
        wakes = sleeps = switches = 0
        for hour in range(self.hours):
            for node in range(self.nodes + 1):
                previous = 0
                for tx, rx in zip(self.tx[hour], self.rx[hour]):
                    mode = 1 if tx & (1 << node) else 2 if rx & (1 << node) else 0
                    wakes += previous == 0 and mode != 0
                    sleeps += previous != 0 and mode == 0
                    switches += previous != 0 and mode != 0 and previous != mode
                    previous = mode
                sleeps += previous != 0
        result = {'awake_hours': self.awake, 'control_hours': self.control, 'plan_masks': self.plans,
                'known_plan_masks': self.known_history, 'beacon_listen_masks': self.listen,
                'beacon_decode_masks': self.decode, 'radio_tx_masks': self.tx.tolist(),
                'radio_rx_masks': self.rx.tolist(), 'deferred_masks': self.deferred_masks, 'cost': {
                    'beacon_tx_attempts': self.beacon_attempts, 'beacon_tx_bytes': self.beacon_attempts * BEACON_BYTES,
                    'beacon_rx_successes': self.beacon_rx, 'beacon_rx_bytes': self.beacon_rx * BEACON_BYTES,
                    'beacon_tx_payload_bytes': self.beacon_attempts * BEACON.size,
                    'beacon_tx_header_bytes': self.beacon_attempts * 8,
                    'beacon_rx_payload_bytes': self.beacon_rx * BEACON.size,
                    'beacon_rx_header_bytes': self.beacon_rx * 8,
                    'beacon_listen_attempts': sum(int(x).bit_count() for x in self.listen),
                    'beacon_decode_attempts': sum(int(x).bit_count() for x in self.listen),
                    'receiver_plan_updates': self.beacon_attempts,
                    'source_beacon_decisions': self.nodes * self.beacon_attempts,
                    'source_slot_decisions': self.hours * self.budget,
                    'deferred_opportunities': self.deferred, 'sink_data_listen_slots': self.sink_listens,
                    'radio_tx_subslots': sum(int(x).bit_count() for x in self.tx.flat),
                    'radio_rx_subslots': sum(int(x).bit_count() for x in self.rx.flat),
                    'radio_wake_events': int(wakes), 'radio_sleep_events': int(sleeps),
                    'radio_tx_rx_switches': int(switches), 'cca_attempts': 0, 'active_wait_subslots': 0},
                'encoding': {'radio_masks': 'bit j is source j; bit N is sink; 2*K ordered subslots per hour',
                             'plan_masks': 'six low bits denote public cycle-hour awake plans',
                             'beacon_masks': 'bit j denotes source j'},
                'scope_warnings': ['synchronous_public_clock', 'forced_off_gap_after_each_hour',
                    'synthetic_fixed_13_byte_beacon', 'exclusive_tdma_no_cca_or_active_wait',
                    'not_ri_mac_implementation', 'not_measured_energy_or_joules']}
        if self.policy == 'ack_clear2':
            result['cost'].update(receiver_plan_updates=self.hours,
                lease_grants=self.lease_grants, lease_revocations=self.lease_revocations)
            result['scope_warnings'].append('unannounced_sink_reset_invalidates_ack_lease_guarantee')
        if self.policy == 'ack_promise2':
            result['binding_sink_until'] = self.binding_history
            result['offered_deadlines'] = self.offered_deadlines.tolist()
            tail = max(0, self.sink_until - self.hours)
            result['boundary'] = {'phase_hours': self.hours,
                'outstanding_promise_until': self.sink_until if tail else 0,
                'unpaid_tail_hours': tail, 'costs_horizon_censored': bool(tail)}
            result['encoding']['plan_masks'] = 'current-hour 3/63 state, not an announced future cycle; ACK deadlines are exclusive'
            result['cost'].update(receiver_plan_updates=self.hours, promise_offers=self.promise_offers,
                                  promise_decodes=self.promise_decodes, promise_extensions=self.promise_extensions)
            result['scope_warnings'].extend(['unannounced_sink_reset_invalidates_promise_guarantee',
                                             'outstanding_tail_disclosed_not_charged_or_truncated',
                                             'synthetic_15_byte_ack_fits_fixed_16_byte_subslot'])
        return result
