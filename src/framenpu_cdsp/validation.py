"""Completion validators for supported custom-job protocols.

These checks establish resource and transport integrity, not numerical
accuracy. Linked-image and uncached jobs have different marker and fault-PC
rules and must not use the cached-entry validator below.
"""

import struct

from .errors import RecoveryRequired
from .profile import PROFILE
from .resident import SSR

__all__ = ["validate_cached_completion"]


def validate_cached_completion(result, job, *, fault=False, reject=False, output_bytes=512):
    """Validate a cached-entry custom-job completion before reclamation.

    worker 0 must show the cached-entry cleanup markers and any fault PC must
    lie in job.code. Set fault for the SDK guarded trap and reject for a native
    argument rejection; an expected native error is still raised as JobFailed
    by Device after ordinary cleanup and acknowledgment.
    """
    try:
        if len(result.workers) != 3 or len(result.output) != output_bytes:
            raise ValueError("incomplete result")
        for i, row in enumerate(result.workers):
            if (
                len(row) != 16
                or not row[0]
                or row[0] != result.workers[0][0]
                or row[1] != i
                or row[7] != SSR[i]
                or tuple(row[14:16]) != ((1, 1) if i == 0 else (0, 0))
            ):
                raise ValueError("worker identity/SSR/cache cleanup differs")
            if i and (row[2] or any(row[3:6])):
                raise ValueError("unexpected idle-worker fault")
        row = result.workers[0]
        if (
            row[8] != 0x87000000
            or result.kernel_reference_ticks is None
            or not 0 < result.kernel_reference_ticks < 768000
        ):
            raise ValueError("EVB/timing differs")
        cached_code = 0x87000000 + PROFILE.code
        if row[2] == 2:
            if not cached_code <= row[4] < cached_code + len(job.code):
                raise ValueError("native fault PC outside cached code")
            if fault and (
                row[3] & 255 != 37 or struct.unpack_from("<I", result.output)[0] != 0xDECAFBAD
            ):
                raise ValueError("guarded trap/sentinel differs")
        elif row[2] != (1 if reject else 0) or any(row[3:6]):
            raise ValueError("native status differs")
    except Exception as exc:
        raise RecoveryRequired(
            "cached-entry completion integrity invalid; retain resources"
        ) from exc
