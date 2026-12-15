"""Read-only control receipts and complete 1K resume-source gate.

The old fast-EMA workflow is checked by its unchanged JSON verifier. Unlike
that historical-results verifier, continuation additionally requires the two
real ``latest.pt`` files. They are streamed for hashes here, not deserialized.
The trainer owns safe loading and validation of model/Adam/RNG payloads.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.sra_residual_target import reference as historical


ARMS = ('baseline', 'sra')
SOURCE_STEP = 1000


def verify_controls(root, reference, expected_cfg):
    """Require unchanged 1K controls and both exact full resume checkpoints.

    ``files`` retains the 227 root-relative JSON receipts from the historical
    gate. ``resume_sources`` separately identifies each large checkpoint by
    root-relative POSIX path, actual streamed SHA256, byte count, old training
    signature and completed optimizer step. There is deliberately no fallback
    to ``checkpoint_final.pt`` and no implicit replay from step zero.
    """
    root = Path(root).resolve()
    receipt = historical.verify_reference(root, reference, expected_cfg)
    reference_dir = historical._inside(root/receipt['reference_relative'], root/'results')
    sources = {}
    for arm in ARMS:
        folder = historical._inside(reference_dir/'train'/arm, reference_dir)
        # This JSON has already passed the immutable workflow gate. Reading it
        # again only retrieves its checkpoint hash/signature for the new gate.
        done_path = historical._inside(folder/'TRAIN_DONE.json', folder)
        payload = done_path.read_bytes()
        historical._require(
            hashlib.sha256(payload).hexdigest()
            == receipt['files'][done_path.relative_to(root).as_posix()],
            'source completion receipt changed during verification: '+arm)
        done = json.loads(payload, object_pairs_hook=historical._object)
        historical._require(done.get('step') == SOURCE_STEP,
                            'source optimizer step is not exactly 1000: '+arm)
        expected = historical._digest(done['files']['latest.pt'])
        latest = historical._inside(folder/'latest.pt', folder)
        historical._require(latest.is_file(),
            'missing complete 1K resume checkpoint: '+str(latest)
            +'; latest.pt is required; checkpoint_final.pt cannot replace it')
        before = latest.stat()
        historical._require(before.st_size > 0,
                            'empty complete 1K resume checkpoint: '+arm)
        actual = historical._sha(latest)
        after = latest.stat()
        historical._require(
            (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            'complete 1K resume checkpoint changed while hashing: '+arm)
        historical._require(actual == expected,
                            'complete 1K resume checkpoint hash differs: '+arm)
        sources[arm] = dict(relative=latest.relative_to(root).as_posix(),
            sha256=actual, bytes=after.st_size, signature=done['signature'],
            step=SOURCE_STEP)
    result = dict(receipt)
    result['resume_sources'] = sources
    result['verification'] = (
        'Exact historical JSON provenance/metric consistency plus streamed hashes '
        'of the two real complete 1K latest.pt sources; not independent FID reproduction')
    result['limitations'] = [
        'Both latest.pt payloads are required and streamed for actual hashes; this module does not deserialize them.',
        'The continuation trainer must additionally validate full model, EMA, Adam, RNG, optimizer-step and protocol payloads before loading.',
        'Historical final checkpoints and NPZ image payloads are not opened or required; their linked evaluation JSON receipts are checked.',
        'Current source code, workflow/environment/input receipts, training JSON and evaluation JSON must match exactly.',
    ]
    return result
