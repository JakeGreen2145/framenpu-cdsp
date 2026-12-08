"""Cached-entry completion validation; no device access."""

from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from framenpu_cdsp import Job, JobResult, RecoveryRequired
from framenpu_cdsp.profile import PROFILE
from framenpu_cdsp.resident import SSR
from framenpu_cdsp.validation import validate_cached_completion


def make_result(*, output_bytes=512):
    rows = []
    for worker in range(3):
        row = [0] * 16
        row[0], row[1], row[7], row[8] = 7, worker, SSR[worker], 0x87000000
        row[10], row[12] = 1, 19200
        row[14], row[15] = (1, 1) if worker == 0 else (0, 0)
        rows.append(row)
    return JobResult(bytes(output_bytes), 1.0, tuple(rows))


class CachedCompletionTests(unittest.TestCase):
    def test_valid_completion_rejection_and_guarded_fault(self):
        job = Job(b"\x12" * 4)
        validate_cached_completion(make_result(), job)
        rejected = make_result()
        rejected.workers[0][2] = 1
        validate_cached_completion(rejected, job, reject=True)
        fault = make_result()
        fault.workers[0][2:5] = [2, 37, 0x87000000 + PROFILE.code]
        object.__setattr__(fault, "output", struct.pack("<I", 0xDECAFBAD) + bytes(508))
        validate_cached_completion(fault, job, fault=True)

    def test_integrity_failures_require_recovery(self):
        job = Job(b"\x12" * 4)
        cases = []
        cases.append(lambda r: object.__setattr__(r, "output", bytes(4)))
        cases.append(lambda r: r.workers[0].__setitem__(0, 0))
        cases.append(lambda r: r.workers[1].__setitem__(1, 2))
        cases.append(lambda r: r.workers[0].__setitem__(7, 0))
        cases.append(lambda r: r.workers[0].__setitem__(14, 0))
        cases.append(lambda r: r.workers[1].__setitem__(2, 2))
        cases.append(lambda r: r.workers[0].__setitem__(8, 0))
        cases.append(lambda r: r.workers[0].__setitem__(12, 1))
        cases.append(lambda r: r.workers[0].__setitem__(2, 9))
        cases.append(lambda r: r.workers[0].__setitem__(3, 1))
        for index, mutate in enumerate(cases):
            with self.subTest(case=index):
                result = make_result()
                mutate(result)
                with self.assertRaises(RecoveryRequired):
                    validate_cached_completion(result, job)

    def test_fault_pc_and_guarded_sentinel_are_checked(self):
        job = Job(b"\x12" * 4)
        result = make_result()
        result.workers[0][2:5] = [2, 37, 0x87000000 + PROFILE.code + len(job.code)]
        object.__setattr__(result, "output", struct.pack("<I", 0xDECAFBAD) + bytes(508))
        with self.assertRaises(RecoveryRequired):
            validate_cached_completion(result, job, fault=True)
        result.workers[0][4] -= 1
        object.__setattr__(result, "output", bytes(512))
        with self.assertRaises(RecoveryRequired):
            validate_cached_completion(result, job, fault=True)


if __name__ == "__main__":
    unittest.main()
