import unittest
from collections import defaultdict, deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

from sglang.srt.distributed.parallel_state import PP_SHARDED_KEYS, GroupCoordinator
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.observability.scheduler_stage_metrics import SchedulerStageMetricsRecorder
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class FakeStream:
    def __init__(self, stream_id):
        self.cuda_stream = stream_id


class FakeEvent:
    def __init__(self):
        self.recorded_stream = None

    def record(self, stream):
        self.recorded_stream = stream


def _make_scheduler(**attrs):
    scheduler = object.__new__(SchedulerPPMixin)
    scheduler.scheduler_stage_metrics = SchedulerStageMetricsRecorder(enabled=False)
    scheduler.__dict__.update(attrs)
    return scheduler


class TestPPCommOverlap(CustomTestCase):
    def test_graph_proxy_send_records_forward_reuse_fence(self):
        comm_stream = FakeStream(4)
        work = Mock()
        works = [SimpleNamespace(work=work)]
        scheduler = _make_scheduler(
            pp_comm_stream=comm_stream,
            pp_comm_stream_ctx=nullcontext(),
            pp_send_done_event=None,
            device_module=SimpleNamespace(Event=FakeEvent),
        )

        scheduler._pp_commit_comm_work(works, fence_next_forward=True)

        work.wait.assert_called_once_with()
        self.assertEqual(works, [])
        self.assertIs(scheduler.pp_send_done_event.recorded_stream, comm_stream)

    def test_no_fence_event_without_comm_stream(self):
        scheduler = _make_scheduler(
            pp_comm_stream=None,
            pp_comm_stream_ctx=nullcontext(),
            pp_send_done_event=None,
        )

        scheduler._pp_commit_comm_work([SimpleNamespace(work=Mock())], True)

        self.assertIsNone(scheduler.pp_send_done_event)

    def test_forward_waits_for_graph_send_and_proxy_receive(self):
        schedule_stream = FakeStream(1)
        send_done_event = object()
        recv_event = object()
        forward_stream = Mock()
        scheduler = _make_scheduler(
            schedule_stream=schedule_stream,
            forward_stream=forward_stream,
            pp_send_done_event=send_done_event,
            pp_proxy_recv_event=recv_event,
        )

        scheduler._pp_wait_forward_dependencies()

        forward_stream.wait_stream.assert_called_once_with(schedule_stream)
        self.assertEqual(
            forward_stream.wait_event.call_args_list,
            [call(send_done_event), call(recv_event)],
        )
        self.assertIsNone(scheduler.pp_send_done_event)
        self.assertIsNone(scheduler.pp_proxy_recv_event)

    def test_inbox_returns_original_receive_event(self):
        recv_event = object()
        tensor_dict = {"__msg_type__": "output", "value": torch.arange(2)}
        scheduler = _make_scheduler(
            _pp_tensor_dict_inbox=defaultdict(
                deque, {"output": deque([(tensor_dict, recv_event)])}
            ),
        )

        received, event = scheduler._pp_recv_typed_dict("output")

        self.assertIs(received, tensor_dict)
        self.assertIs(event, recv_event)

    def test_recv_tensor_dict_host_part_matches_a_plain_receive(self):
        """The host half takes only the CPU-group messages (metadata, CPU tensors);
        the device half then receives the device tensors and returns the same dict
        a single recv_tensor_dict would."""
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size):
                self._check_host_part(tp_size)

    def _check_host_part(self, tp_size):
        mailboxes = defaultdict(deque)
        work = SimpleNamespace(wait=lambda: None)
        cpu_group, device_group = object(), object()
        active = {"rank": 0}

        def send(tensor, dst, group=None, tag=0):
            mailboxes[active["rank"], dst, group].append(tensor.clone())
            return work

        def recv(tensor, src, group=None, tag=0):
            sent = mailboxes[src, active["rank"], group].popleft()
            self.assertEqual((tensor.shape, tensor.dtype), (sent.shape, sent.dtype))
            tensor.copy_(sent)
            return work

        groups = []
        for rank in (0, 1):
            group = object.__new__(GroupCoordinator)
            group.__dict__.update(
                rank=rank,
                rank_in_group=rank,
                ranks=[0, 1],
                world_size=2,
                cpu_group=cpu_group,
                device_group=device_group,
            )
            groups.append(group)
        all_gather_group = SimpleNamespace(
            world_size=tp_size,
            rank_in_group=0,
            all_gather=lambda tensor, dim=0: tensor.repeat(tp_size),
        )
        message = {
            "__msg_type__": "proxy",
            "seq_lens": torch.arange(4),
            PP_SHARDED_KEYS: ("shard",),
            "shard": torch.arange(6),
            "empty": torch.empty(0, dtype=torch.int32),
            "hidden_states": torch.empty(4, 8, device="meta"),
            # Not divisible by tp_size 2, so it is sent whole.
            "odd": torch.arange(10, 13),
            "flag": True,
        }
        with patch.multiple(
            torch.distributed, is_initialized=lambda: True, isend=send, irecv=recv
        ):
            received = []
            for split in (False, True):
                active["rank"] = 0
                groups[0].send_tensor_dict(
                    dict(message), all_gather_group=all_gather_group, async_send=True
                )
                active["rank"] = 1
                host_part = None
                if split:
                    host_part = groups[1].recv_tensor_dict_host_part(
                        all_gather_group=all_gather_group
                    )
                    self.assertEqual(
                        list(host_part.cpu_tensors), ["seq_lens", "shard", "odd"]
                    )
                    # Only the device tensor is left, on the device group.
                    pending = {k[2] for k, q in mailboxes.items() if q}
                    self.assertEqual(pending, {device_group})
                received.append(
                    groups[1].recv_tensor_dict(
                        all_gather_group=all_gather_group, host_part=host_part
                    )
                )
                self.assertTrue(all(not q for q in mailboxes.values()))

        plain, split = received
        self.assertEqual(list(plain), list(split))
        for key, value in plain.items():
            if isinstance(value, torch.Tensor):
                self.assertEqual(
                    (value.shape, value.dtype, value.device),
                    (split[key].shape, split[key].dtype, split[key].device),
                )
                if value.device.type == "cpu":
                    torch.testing.assert_close(value, split[key])
            else:
                self.assertEqual(value, split[key])
        # This rank's slice gathered with the fake's copy of it.
        torch.testing.assert_close(
            split["seq_lens"], torch.arange(4 // tp_size).repeat(tp_size)
        )
        torch.testing.assert_close(split["shard"], torch.arange(6))
        torch.testing.assert_close(split["odd"], torch.arange(10, 13))


if __name__ == "__main__":
    unittest.main()
