"""Train-only VAR1 attribution under frozen received-only reporting schedules."""
from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np

from autorole.data.indoor_spatial_bounded_refresh import refresh_trace
from autorole.data.indoor_spatial_coverage_control import residual_audit
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_innovation_covariance import prepare_fields, risk_summary
from autorole.data.indoor_spatial_patterns_reporting import FieldModel, _psd_covariance, decode_action_trace
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule


@dataclass(frozen=True)
class LinearFieldModel:
    """Full-matrix adapter for the unchanged full received Kalman evaluator."""
    mean: np.ndarray
    transition: np.ndarray
    initial_covariance: np.ndarray
    process_covariance: np.ndarray
    measurement_variance: np.ndarray

    def __post_init__(self):
        n = len(self.mean)
        arrays = (self.mean, self.transition, self.initial_covariance, self.process_covariance, self.measurement_variance)
        if (n < 2 or self.mean.shape != (n,) or self.transition.shape != (n, n)
                or self.initial_covariance.shape != (n, n) or self.process_covariance.shape != (n, n)
                or self.measurement_variance.shape != (n,) or not all(np.isfinite(x).all() for x in arrays)
                or np.any(self.measurement_variance <= 0)):
            raise ValueError('invalid full dynamics dimensions or values')
        if np.max(np.abs(np.linalg.eigvals(self.transition))) >= 1:
            raise ValueError('unstable full dynamics are not silently clipped')
        for p in (self.initial_covariance, self.process_covariance):
            if not np.allclose(p, p.T, atol=1e-12, rtol=0) or np.linalg.eigvalsh(p).min() < -1e-12:
                raise ValueError('invalid full dynamics covariance')
        for x in arrays:
            x.setflags(write=False)

    @property
    def node_count(self):
        return len(self.mean)

    def predict_mean(self, state):
        return self.mean + (state - self.mean) @ self.transition.T

    def predict_covariance(self, covariance, *, diagonal):
        if diagonal:
            raise ValueError('full dynamics adapter requires full received covariance')
        p = self.transition @ covariance @ self.transition.T + self.process_covariance
        return (p + p.T) * .5


def fit_crossnode_model(train, base: FieldModel):
    train = np.asarray(train)
    if train.ndim != 2 or train.shape[1] != base.node_count or len(train) < 100 or not np.isfinite(train).all():
        raise ValueError('invalid VAR1 training view')
    centered = train - base.mean
    coef, _, rank, singular = np.linalg.lstsq(centered[:-1], centered[1:], rcond=None)
    transition = coef.T
    radius = float(np.max(np.abs(np.linalg.eigvals(transition))))
    audit = {'transition': transition.tolist(), 'rank': int(rank), 'spectral_radius': radius,
             'condition_number': float(singular[0] / singular[-1]) if singular[-1] > 0 else None,
             'train_rows': len(train), 'mean_frozen': True, 'clipping_or_ridge': False}
    reason = 'rank_deficient' if rank < base.node_count else 'unstable_transition' if radius >= 1 else None
    audit.update({'accepted': reason is None, 'reason': reason})
    if reason is not None:
        return None, audit
    residual = centered[1:] - centered[:-1] @ coef
    q = _psd_covariance(residual, shrinkage=0.0, minimum=1e-8)
    audit['process_covariance'] = q.tolist()
    return LinearFieldModel(base.mean, transition, base.initial_covariance, q, base.measurement_variance), audit


def run_dynamics(fit_native, replication_native, empirical, bridge, coverage, config):
    names = config['channels']
    models, splits, scales, _, covariances = prepare_fields(fit_native, replication_native, empirical, bridge, config)
    fitted, audits, residuals = {}, {}, {}
    for name in names:
        train = split_and_bin(fit_native[name], config['rows_per_bin'])[0]
        train = (train - bridge['result']['fits'][name]['train_mean']) / scales[name]
        base = models[name]['empirical']
        model, audits[name] = fit_crossnode_model(train, base)
        fitted[name] = {'legacy': models[name]['legacy'], 'empirical': base}
        if model is None:
            continue
        fitted[name]['var_transition'] = LinearFieldModel(base.mean, model.transition, base.initial_covariance,
                                                          base.process_covariance, base.measurement_variance)
        fitted[name]['var_joint'] = model
        residuals[name] = {phase: {variant: residual_audit(x, m) for variant, m in
                                   (('diagonal', base), ('var', model))}
                          for phase, x in {'train': train, **splits[name]}.items()}
    if not all(a['accepted'] for a in audits.values()):
        return {'status': 'FULL_VAR_FIT_REJECTED_BEFORE_PAIRED_MATRIX', 'fits': audits, 'held_opened': False,
                'source_residual_audit': residuals, 'independent_reproduction': False}
    # Source-free synthetic input checks solver cost, not model selection or accuracy.
    pilot_seconds = {}
    for name in names:
        trace = covariance_schedule(128, [models[n]['legacy'] for n in names], count=3, policy='coverage_covariance')
        started = time.perf_counter()
        decode_action_trace(np.zeros(trace.actions.shape), fitted[name]['var_joint'], trace,
                            'full_received', block_steps=32, retain_squared_error=True, retain_posterior_variance=True)
        pilot_seconds[name] = time.perf_counter() - started
    total_steps = sum(len(x) for x in splits[names[0]].values())
    if sum(pilot_seconds.values()) * total_steps / 128 * 12 > config['maximum_decoder_projection_seconds']:
        raise RuntimeError('synthetic solver pilot exceeds declared cost')
    phases, selected_decoder = {}, None
    for phase in ('selection', 'replication'):
        steps = len(splits[names[0]][phase])
        traces = {'refresh': refresh_trace(steps, covariances, anchor_count=2)[0]}
        for arm, policy in (('exact_legacy', 'exact_covariance'), ('coverage_legacy', 'coverage_covariance')):
            traces[arm] = covariance_schedule(steps, [models[n]['legacy'] for n in names], count=3, policy=policy)
        rows, losses = {}, {}
        for arm, trace in traces.items():
            channels, errors = {}, {v: [] for v in ('legacy', 'empirical', 'var_transition', 'var_joint')}
            for name in names:
                channels[name] = {}
                for variant, model in fitted[name].items():
                    decoded = decode_action_trace(splits[name][phase], model, trace, 'full_received',
                        block_steps=config['day_block_steps'], retain_squared_error=True, retain_posterior_variance=True)
                    channels[name][variant] = {'loss': _summary(decoded.squared_error, trace.actions, scales[name]),
                        'risk': risk_summary(decoded.squared_error, decoded.posterior_variance, trace.actions, model.measurement_variance)}
                    errors[variant].append(decoded.squared_error)
            retained = coverage['result']['phases'][phase]['arms'][arm]
            if trace.action_sha256 != retained['action_sha256'] or any(
                channels[n][q] != retained['channels'][n][q] for n in names for q in ('legacy', 'empirical')):
                raise ValueError('frozen parent action/loss/risk replay differs')
            losses[arm] = {v: np.stack(x, axis=-1) for v, x in errors.items()}
            rows[arm] = {'channels': channels, 'action_sha256': trace.action_sha256,
                'work': vector_work(trace.actions, channels=len(names), bytes_per_channel=config['bytes_per_channel'],
                                    overhead=config['packet_overhead_bytes'])}
        if phase == 'selection':
            selected_decoder = min(('var_transition', 'var_joint'),
                                   key=lambda v: (float(losses['coverage_legacy'][v].mean()), v))
        contrasts = {}
        for arm, trace in traces.items():
            for variant in ('var_transition', 'var_joint'):
                contrasts[arm + '__' + variant + '_vs_empirical'] = _contrast(
                    losses[arm]['empirical'], losses[arm][variant], trace.actions, trace.actions, names, config)
            contrasts[arm + '__var_joint_vs_var_transition'] = _contrast(
                losses[arm]['var_transition'], losses[arm]['var_joint'], trace.actions, trace.actions, names, config)
        phases[phase] = {'arms': rows, 'contrasts': contrasts}
    success = all(p['contrasts']['coverage_legacy__' + selected_decoder + '_vs_empirical']['pooled']['3']['absolute_95_interval'][0] > 0
                  for p in phases.values())
    return {'status': 'CROSSNODE_DYNAMICS_SURVIVE_FIXED_ACTION_CONTROL' if success else 'CROSSNODE_DYNAMICS_NOT_ROBUSTLY_SUPERIOR',
        'fits': audits, 'phases': phases, 'source_residual_audit': residuals,
        'selected_on_sample00': {'decoder': selected_decoder, 'schedule_frozen_from_parent': 'coverage_legacy'},
        'synthetic_solver_pilot_seconds': pilot_seconds, 'parents_actions_losses_and_risks_reproduced_exactly': True,
        'held_opened': False, 'independent_reproduction': False, 'role_or_deployable_local_model_claim': False}
