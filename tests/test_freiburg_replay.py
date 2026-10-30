"""Source-free causal cuts and genuinely distinct controls for forecast replay."""
import unittest
import numpy as np
from autorole.models.freiburg_forecast import replay,scoring_masks,clock_curve,fit_models,metrics,ARMS,COSTS


class FreiburgReplayTests(unittest.TestCase):
    def setUp(self):
        t=np.arange(220,dtype=float)
        self.values=np.column_stack((5+0.03*t+np.sin(t/5),8+0.02*t+np.cos(t/7)))
        self.observed=np.ones_like(self.values,dtype=bool)
        self.route=np.array([1,0])
        self.curve=dict(float=[0.0]*24,codes=[0]*24)

    def test_exact_next_hour_mask_does_not_skip_gap(self):
        self.observed[10,0]=False
        trace=replay(self.values,self.observed,self.route,self.curve)
        own,common=scoring_masks(self.observed,trace)
        self.assertFalse(own[9,0]);self.assertFalse(common[9,0])
        self.assertFalse(own[-1].any())
        self.assertFalse(trace['ready'][:5].any())

    def test_future_values_and_masks_never_change_past_prediction_or_paid_work(self):
        base=replay(self.values,self.observed,self.route,self.curve)
        models,_=fit_models(self.values,self.observed,base,self.curve)
        base=replay(self.values,self.observed,self.route,self.curve,models)
        changed=self.values.copy();changed[100:]=1000
        mask=self.observed.copy();mask[100:]=False
        other=replay(changed,mask,self.route,self.curve,models)
        for key in ('predictions','packets','codes','costs','state','local_state'):
            np.testing.assert_equal(base[key][:100],other[key][:100])

    def test_peer_delay_and_no_report_frontier(self):
        trace=replay(self.values,self.observed,self.route,self.curve)
        models,_=fit_models(self.values,self.observed,trace,self.curve)
        trace=replay(self.values,self.observed,self.route,self.curve,models)
        np.testing.assert_array_equal(trace['codes'][6:,0,2,4],trace['codes'][5:-1,0,1,4])
        np.testing.assert_equal(trace['predictions'][:,:,0],trace['predictions'][:,:,5])
        for field in ('payload_bytes_sent','payload_bytes_received','peer_cache_writes','packet_receipts'):
            c=trace['costs'][:,:,:,COSTS.index(field)]
            self.assertEqual(int(c[:,:,5].sum()),0)
            np.testing.assert_array_equal(c[:,:,1],c[:,:,2])
        self.assertEqual(int(trace['costs'][:,:,:,COSTS.index('sensing_attempts')].sum()),220*2*len(ARMS))

    def test_missing_payload_and_last_anchor(self):
        self.observed[10:12,1]=False
        trace=replay(self.values,self.observed,self.route,self.curve)
        self.assertEqual(int(trace['codes'][10,0,1,4]),0)
        self.assertFalse(trace['peer_valid'][10,0,0])
        self.assertAlmostEqual(trace['predictions'][11,1,0],round(self.values[9,1]*1000)/1000)
        self.assertEqual(bytes(trace['packets'][10,1])[-2:],b'\x00\x00')

    def test_clock_curve_is_node_balanced_and_training_only(self):
        curve=clock_curve(self.values,self.observed)
        self.assertEqual(len(curve['float']),24)
        self.assertTrue(all(sum(x)>0 for x in curve['support']))
        changed=self.values.copy();changed[170:]+=200
        a=clock_curve(self.values[:160],self.observed[:160])
        b=clock_curve(changed[:160],self.observed[:160])
        self.assertEqual(a,b)

    def test_support_failure_is_explicit(self):
        trace=replay(self.values[:100],self.observed[:100],self.route,self.curve)
        with self.assertRaisesRegex(ValueError,'insufficient common training support'):
            fit_models(self.values[:100],self.observed[:100],trace,self.curve)

    def test_direct_curve_contract_rejects_nonfinite_and_out_of_domain(self):
        for curve in (dict(float=[float('nan')]*24,codes=[0]*24),
                      dict(float=[0.]*24,codes=[128]*24),
                      dict(float=[0.]*24,codes=[0.5]*24)):
            with self.assertRaisesRegex(ValueError,'finite clock increments'):
                replay(self.values,self.observed,self.route,curve)

    def test_persistence_sender_curve_is_part_of_provisioning(self):
        trace=replay(self.values,self.observed,self.route,self.curve)
        report=metrics(self.values,self.observed,trace)
        self.assertEqual(report['arms']['PERSISTENCE']['model_provision_bytes_per_node'],24)


if __name__=='__main__':unittest.main()
