"""Private preloaded-code submission used by the sealed Mercury session."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from framenpu_cdsp import Device, Job, RecoveryRequired
from framenpu_cdsp.profile import PROFILE
from test_library import FakePower, FakeTransport, Memory


class DirectStub:
    installed = True

    def verify(self, _transport):
        return None


class RecordingMemory(Memory):
    def __init__(self, size):
        super().__init__(size)
        self.code_writes = 0

    def __setitem__(self, key, value):
        if isinstance(key, slice) and key.start == PROFILE.code:
            self.code_writes += 1
        super().__setitem__(key, value)


class DirectTransport(FakeTransport):
    def __init__(self, *, change_on_wait=False, **kwargs):
        super().__init__(**kwargs)
        self.memory = RecordingMemory(PROFILE.size)
        self.change_on_wait = change_on_wait

    def publish(self, direct=False):
        super().publish()

    def wait_complete(self, seq, timeout):
        super().wait_complete(seq, timeout)
        if self.change_on_wait:
            self.memory[PROFILE.code] ^= 1


def make_device(transport):
    device = Device(
        dispatch="direct",
        _transport=transport,
        _power_factory=lambda: FakePower(transport.events),
    )
    device._direct = DirectStub()
    return device


def make_job():
    return Job(b"\x5a" * 16, requires_hmx=True, supports_direct=True)


class PreloadedSubmitTests(unittest.TestCase):
    def test_preloaded_submission_never_writes_the_code_slot(self):
        transport = DirectTransport()
        job = make_job()
        transport.memory[PROFILE.code : PROFILE.code + PROFILE.code_size] = job.code.ljust(
            PROFILE.code_size, b"\0"
        )
        transport.memory.code_writes = 0
        before = bytes(transport.memory[PROFILE.code : PROFILE.code + PROFILE.code_size])
        device = make_device(transport)
        device._submit(
            job,
            b"payload",
            output_size=4,
            use_direct=True,
            _preloaded_code=True,
        )
        self.assertEqual(transport.memory.code_writes, 0)
        self.assertEqual(
            transport.memory[PROFILE.code : PROFILE.code + PROFILE.code_size], before
        )
        self.assertEqual(transport.events, ["claim", "power_on", "publish", "power_off", "ack"])

    def test_changed_loader_before_publication_is_refused_without_repair(self):
        transport = DirectTransport()
        job = make_job()
        before = bytes(transport.memory[PROFILE.code : PROFILE.code + PROFILE.code_size])
        device = make_device(transport)
        with self.assertRaises(RecoveryRequired):
            device._submit(job, use_direct=True, _preloaded_code=True)
        self.assertTrue(transport.poisoned)
        self.assertEqual(transport.events, ["claim"])
        self.assertEqual(
            transport.memory[PROFILE.code : PROFILE.code + PROFILE.code_size], before
        )

    def test_changed_loader_before_acknowledgment_retains_resources(self):
        transport = DirectTransport(change_on_wait=True)
        job = make_job()
        transport.memory[PROFILE.code : PROFILE.code + PROFILE.code_size] = job.code.ljust(
            PROFILE.code_size, b"\0"
        )
        device = make_device(transport)
        calls = []
        with self.assertRaises(RecoveryRequired):
            device._submit(
                job,
                use_direct=True,
                _preloaded_code=True,
                _completion_validator=calls.append,
            )
        self.assertTrue(transport.poisoned)
        self.assertEqual(calls, [])
        self.assertNotIn("power_off", transport.events)
        self.assertNotIn("ack", transport.events)

    def test_ordinary_submission_still_uploads_and_restores_the_pinned_loader(self):
        transport = DirectTransport()
        job = make_job()
        transport.memory[PROFILE.code : PROFILE.code + PROFILE.code_size] = job.code.ljust(
            PROFILE.code_size, b"\0"
        )
        transport.memory.code_writes = 0
        device = make_device(transport)
        device._submit(job, output_size=4, use_direct=True)
        self.assertGreater(transport.memory.code_writes, 0)
        self.assertEqual(
            transport.memory[PROFILE.code : PROFILE.code + PROFILE.code_size],
            job.code.ljust(PROFILE.code_size, b"\0"),
        )


if __name__ == "__main__":
    unittest.main()
