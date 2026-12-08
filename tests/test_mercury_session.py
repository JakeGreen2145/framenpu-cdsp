"""Model-independent sealed Mercury session lifecycle checks."""

import hashlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from framenpu_cdsp import mercury_device as D
from framenpu_cdsp.errors import RecoveryRequired
from framenpu_cdsp.job import Job
from framenpu_cdsp.profile import PROFILE
from framenpu_cdsp.research.resident_gemm import RECORD
from framenpu_cdsp.research.resident_landmark import CONTROL
from test_mercury_runtime import _Device, _Lease


def features():
    return D.ImageFeatures(
        sha256="ab" * 32,
        heads=False,
        resident=False,
        res_slots=False,
        cbias=False,
        multi=False,
        stream=False,
        max_crops=4,
        tiles=False,
        deep8=False,
        code_bytes=0x5000,
        seal_at=D.CODE + 0x5000 - 128,
    )


def make_session(device_factory=_Device):
    lease = _Lease()
    result = D.MercuryLease(
        Job(b"\x5a" * 16, requires_hmx=True, supports_direct=True),
        b"\xa5" * 64,
        features(),
        [],
        False,
        device_factory=device_factory,
        device_options=dict,
        lease_factory=lambda: lease,
    )
    return result, lease


class MercurySessionTests(unittest.TestCase):
    def test_open_pins_loader_and_close_restores_every_borrowed_byte(self):
        session, lease = make_session()
        session.open()
        dev = session.device
        before = list(session.saved)
        mem = dev._transport.memory
        self.assertEqual(mem[PROFILE.code : PROFILE.code + PROFILE.code_size], session.loader_code)
        self.assertIn(hashlib.sha256(session.loader.code).digest(), session.marker)
        session.close()
        for off, data in before:
            self.assertEqual(mem[off : off + len(data)], data, hex(off))
        self.assertTrue(dev.closed and lease.closed and session.closed)

    def test_direct_removal_succeeds_before_control_is_retired(self):
        session, _ = make_session()
        session.open()
        dev = session.device
        before = dict(session.saved)
        calls = []

        class Direct:
            installed = True

            def remove(self, device):
                mem = device._transport.memory
                self_code = bytes(mem[PROFILE.code : PROFILE.code + PROFILE.code_size])
                assert self_code == before[PROFILE.code]
                assert bytes(mem[CONTROL : CONTROL + len(RECORD)]) == RECORD
                calls.append("removed")

        dev._direct = Direct()
        session.close()
        self.assertEqual(calls, ["removed"])
        for off, data in before.items():
            self.assertEqual(dev._transport.memory[off : off + len(data)], data, hex(off))

    def test_direct_removal_failure_retains_refusal_and_never_retries(self):
        session, lease = make_session()
        session.open()
        dev = session.device
        calls = []

        class Direct:
            installed = True

            def remove(self, _device):
                calls.append("failed")
                raise RecoveryRequired("simulated direct removal failure")

        dev._direct = Direct()
        with self.assertRaises(RecoveryRequired):
            session.close()
        mem = dev._transport.memory
        self.assertTrue(dev._transport.poisoned)
        self.assertEqual(bytes(mem[CONTROL : CONTROL + len(RECORD)]), RECORD)
        self.assertEqual(bytes(mem[CONTROL : CONTROL + len(session.marker)]), session.marker)
        self.assertEqual(calls, ["failed"])
        self.assertTrue(dev.closed and lease.closed and session.closed)
        session.close()
        self.assertEqual(calls, ["failed"])

    def test_session_admin_uses_the_preloaded_loader_contract(self):
        class RecordingDevice(_Device):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.preloaded = []

            def _submit(self, job, data, **kwargs):
                self.preloaded.append(kwargs.get("_preloaded_code"))
                return super()._submit(job, data, **kwargs)

        session, _ = make_session(RecordingDevice)
        session.open()
        session.close()
        self.assertEqual(session.device.preloaded, [True, True])

    def test_changed_loader_is_refused_before_another_submission(self):
        session, _ = make_session()
        session.open()
        dev = session.device
        submitted = len(dev.submitted)
        dev._transport.memory[PROFILE.code] ^= 1
        with self.assertRaises(RecoveryRequired):
            session._admin(7)
        self.assertEqual(len(dev.submitted), submitted)
        self.assertTrue(dev._transport.poisoned)
        session.close()


if __name__ == "__main__":
    unittest.main()
