"""Gate-only CPU-frequency compatibility; production SRA arithmetic is untouched.

The actual A100/50K diagnosis isolated the old GPU-frequency reference path.
Reuse the entire original forward/Adam gate with its original tolerances,
temporarily changing only newly constructed legacy reference instances.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import math

from experiments.sra_warm50k_1k import source50k as source


_ORIGINAL_GATE = source.gpu_mapping_gate
COMPATIBILITY = dict(
    version='legacy_reference_cpu_frequency_v1',
    reference='legacy timestep_embedding temporarily uses pinned official CPU positional_embedding',
    production='official SRA student/teacher and training arithmetic unchanged',
    thresholds='original forward atol=rtol=1e-4 and relativeL2<=2e-5; Adam atol=1e-6 rtol=1e-5 unchanged',
    scope='factory and instance overrides exist only during the real-source conversion gate',
)


@contextmanager
def frequency_compatible_legacy():
    """Restore both the factory and every instance override, including failures.

    Keep only embedder references, not full discarded models. No class method,
    upstream source file, model state tensor, optimizer or production native
    model is modified. Model construction still consumes its ordinary RNG.
    """
    original = source.legacy_model
    official = source.base.upstream()[1].TimestepEmbedder.positional_embedding
    instances = []

    def reference(*args, **kwargs):
        model = original(*args, **kwargs)
        embedder = model.t_embedder
        had_own = 'timestep_embedding' in embedder.__dict__
        previous = embedder.__dict__.get('timestep_embedding')
        instances.append((embedder, had_own, previous))
        embedder.timestep_embedding = official
        return model

    source.legacy_model = reference
    try:
        yield
    finally:
        source.legacy_model = original
        for embedder, had_own, previous in reversed(instances):
            if had_own:
                embedder.timestep_embedding = previous
            elif 'timestep_embedding' in embedder.__dict__:
                delattr(embedder, 'timestep_embedding')
        instances.clear()


def validate_gate_receipt(value, cfg):
    """Reject old cached gates, incomplete comparisons and foreign source state."""
    if (cfg.get('mapping_compatibility') != COMPATIBILITY
            or value.get('mapping_compatibility') != COMPATIBILITY
            or value.get('status') != 'PASS'
            or value.get('signature') != source.base.signature(cfg)
            or value.get('initialization') != cfg.get('source_receipt')):
        raise ValueError('Missing, stale or incompatible warm50K v2 mapping gate')
    expected = {str(t)+'_'+name for t in (.1,.5,.9) for name in ('velocity','h2','h7','h10')}
    checks = value.get('checks', {})
    if set(checks) != expected:
        raise ValueError('Incomplete original forward mapping checks')
    for result in checks.values():
        if (result.get('atol') != 1e-4 or result.get('rtol') != 1e-4
                or result.get('failed_elements') != 0 or result.get('elements',0) <= 0
                or not math.isfinite(result.get('relative_l2',float('inf')))
                or not 0 <= result['relative_l2'] <= 2e-5
                or not math.isfinite(result.get('max_abs',float('inf')))
                or result['max_abs'] < 0):
            raise ValueError('Original forward threshold or verdict differs')
    adam = value.get('common_gradient_adam', {})
    inherited = cfg['source_receipt']['mapping']['inherited_adam_states']
    if (adam.get('step') != source.ORIGIN_STEP+1
            or adam.get('checked_state_fields') != inherited*3
            or any(not math.isfinite(adam.get(key,float('inf'))) or adam[key] < 0
                   for key in ('max_abs','max_model_abs'))):
        raise ValueError('Incomplete common-gradient mature Adam mapping check')
    return value


def gpu_mapping_gate(root, cfg, arrays, rows):
    if cfg.get('mapping_compatibility') != COMPATIBILITY:
        raise ValueError('v2 mapping compatibility must be explicit in the signed protocol')
    with frequency_compatible_legacy():
        value = _ORIGINAL_GATE(root,cfg,arrays,rows)
    value = copy.deepcopy(value)
    value['mapping_compatibility'] = copy.deepcopy(COMPATIBILITY)
    return validate_gate_receipt(value,cfg)
