"""Unit tests for DeepSeek-V4.1-Flash serve-side restore-point spread."""
from __future__ import annotations

import io
import os
import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

TERM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERM))

from serve import dsv41_kind  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine  # noqa: E402

USER_ID = 9001
SYS_ID = 9002
EOS_ID = 1


class DsTok(ByteTokenizer):
    def __init__(self):
        super().__init__()
        self.special_ids = {"bos": 0, "eos": EOS_ID}

    def encode(self, text, parse_special=True):
        if parse_special and text == dsv41_kind.USER_TURN_TEXT:
            return [USER_ID]
        if parse_special and text == dsv41_kind.SYSTEM_TURN_TEXT:
            return [SYS_ID]
        if parse_special and text == dsv41_kind.END_TEXTS[0]:
            return [EOS_ID]
        return super().encode(text, parse_special=parse_special)


class RecordingEngine:
    dsv41_engine = True
    max_context = 32768

    def __init__(self, tok):
        self.tok = tok
        self.seen_sampling = []
        self.last = None
        self.info = {}

    def alive(self):
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.seen_sampling.append(dict(sampling or {}))
        self.last = {
            "finish": "stop",
            "prompt_tokens": len(ids),
            "generated": 1,
            "reused": 0,
            "prompt_ms": 1.0,
            "decode_ms": 1.0,
        }
        yield ord("a")
        yield EOS_ID


class RestorePointSettingsTests(unittest.TestCase):
    def test_defaults_and_clamping_to_kmarks_max(self):
        self.assertEqual(dsv41_kind.restore_point_settings({}), (True, 512, 4))
        self.assertEqual(
            dsv41_kind.restore_point_settings({"STRATA_DS4_RESTORE_POINTS": "0"}),
            (False, 512, 0),
        )
        self.assertEqual(
            dsv41_kind.restore_point_settings(
                {"STRATA_DS4_RESTORE_POINTS": "99", "STRATA_DS4_RESTORE_TAIL": "256"}
            ),
            (True, 256, dsv41_kind.RESTORE_POINTS_MAX),
        )
        self.assertEqual(
            dsv41_kind.restore_point_settings({"DS4_RESTORE_POINTS": "8", "DS4_RESTORE_TAIL": "0"}),
            (True, 0, 8),
        )
        self.assertEqual(
            dsv41_kind.restore_point_settings(
                {"STRATA_DS4_RESTORE_POINTS": "bad", "STRATA_DS4_RESTORE_TAIL": "-5"}
            ),
            (True, 0, 4),
        )


class RestorePointsLogicTests(unittest.TestCase):
    def test_empty_for_missing_user_id_or_short_prompt(self):
        self.assertEqual(dsv41_kind.restore_points([10] * 4000, None), {})
        self.assertEqual(dsv41_kind.restore_points([USER_ID], USER_ID), {})
        self.assertEqual(dsv41_kind.restore_points([10] * 800, USER_ID), {})

    def test_shared_last_user_tail_and_spread(self):
        ids = [10] * 1200 + [USER_ID] + [11] * 1500 + [USER_ID] + [12] * 3000
        pts = dsv41_kind.restore_points(ids, USER_ID, SYS_ID, tail=512, least=1024, cap=6)
        self.assertEqual(pts["shared"], 1200)
        self.assertEqual(pts["tail"], len(ids) - 512)
        self.assertIn(2701, pts["marks"])
        total = len(pts["marks"]) + 2
        self.assertEqual(total, 6)
        self.assertEqual(pts["marks"], sorted(pts["marks"]))
        self.assertNotIn(pts["shared"], pts["marks"])
        self.assertTrue(all(1024 <= p < len(ids) - 512 for p in pts["marks"]))

    def test_system_after_first_user_updates_last(self):
        ids = [10] * 1100 + [USER_ID] + [11] * 500 + [SYS_ID] + [12] * 1000
        pts = dsv41_kind.restore_points(ids, USER_ID, SYS_ID, tail=512, least=1024, cap=4)
        self.assertEqual(pts["shared"], 1100)
        self.assertIn(1601, pts["marks"])
        self.assertEqual(pts["tail"], len(ids) - 512)

    def test_cap_clamped_to_16(self):
        ids = [10] * 1100 + [USER_ID] + [11] * 20000
        pts = dsv41_kind.restore_points(ids, USER_ID, SYS_ID, tail=512, least=1024, cap=64)
        total = len(pts.get("marks", [])) + (1 if "shared" in pts else 0) + (1 if "tail" in pts else 0)
        self.assertLessEqual(total, dsv41_kind.RESTORE_POINTS_MAX)
        self.assertEqual(total, 16)

    def test_restore_keys_formatting_and_filtering(self):
        self.assertEqual(dsv41_kind.restore_keys(None), "")
        self.assertEqual(dsv41_kind.restore_keys({}), "")
        got = dsv41_kind.restore_keys(
            {
                "marks": [3000, 1500, 3000, 0, -2, True, "bad"],
                "tail": 4000,
                "shared": 1200,
            }
        )
        self.assertEqual(got, " marks=1500,3000 tail=4000 shared=1200")
        many = {"marks": list(range(1000, 1025))}
        formatted = dsv41_kind.restore_keys(many)
        self.assertTrue(formatted.startswith(" marks="))
        vals = formatted[len(" marks=") :].split(",")
        self.assertEqual(len(vals), dsv41_kind.RESTORE_POINTS_MAX)

    def test_trailing_boundary_marker_does_not_emit_or_consume_cap(self):
        # Trailing <|User|> at the final token must not emit a dead mark or consume a cap slot.
        ids = [10] * 1200 + [USER_ID] + [11] * 2500 + [USER_ID]
        pts = dsv41_kind.restore_points(ids, USER_ID, SYS_ID, tail=512, least=1024, cap=4)
        self.assertEqual(pts.get("shared"), 1200)
        self.assertEqual(pts.get("tail"), len(ids) - 512)
        self.assertNotIn(len(ids) - 1, pts.get("marks", []))
        total = len(pts.get("marks", [])) + (1 if "shared" in pts else 0) + (1 if "tail" in pts else 0)
        self.assertEqual(total, 4)

        # Earlier interior turn boundary is still kept when a trailing <|System|> sits at the end.
        ids_sys = [10] * 1200 + [USER_ID] + [11] * 1500 + [USER_ID] + [12] * 1500 + [SYS_ID]
        pts_sys = dsv41_kind.restore_points(ids_sys, USER_ID, SYS_ID, tail=512, least=1024, cap=4)
        self.assertEqual(pts_sys.get("shared"), 1200)
        self.assertIn(2701, pts_sys.get("marks", []))
        self.assertNotIn(len(ids_sys) - 1, pts_sys.get("marks", []))
        self.assertEqual(pts_sys.get("tail"), len(ids_sys) - 512)

        # Single boundary marker at the final token must not emit shared at len(ids) - 1.
        self.assertEqual(
            dsv41_kind.restore_points([10] * 1200 + [USER_ID], USER_ID, SYS_ID, tail=512, least=1024, cap=4),
            {},
        )

        # Tail=1 would point at len(ids) - 1 and must not be emitted.
        pts_tail1 = dsv41_kind.restore_points(
            [10] * 1200 + [USER_ID] + [11] * 1500, USER_ID, SYS_ID, tail=1, least=1024, cap=4
        )
        self.assertEqual(pts_tail1.get("shared"), 1200)
        self.assertNotIn("tail", pts_tail1)


class RestorePointWiringTests(unittest.TestCase):
    def test_sampling_keys_only_emits_for_dsv41(self):
        sampling = {"_dsv41_restore": {"marks": [1500, 2500], "tail": 3500, "shared": 1200}}
        self.assertEqual(StrataEngine.sampling_keys(sampling, dsv41=False), "")
        self.assertEqual(
            StrataEngine.sampling_keys(sampling, dsv41=True),
            " marks=1500,2500 tail=3500 shared=1200",
        )
        self.assertEqual(StrataEngine.sampling_keys(sampling, hy4=True, dsv41=True), "")
        self.assertEqual(StrataEngine.sampling_keys(sampling, inkling=True, dsv41=True), "")

    def test_service_run_computes_restore_and_strips_client_key(self):
        tok = DsTok()
        eng = RecordingEngine(tok)
        tpl = ChatTemplate(TERM / "serve" / "chat_template.jinja")
        svc = Service(eng, tok, tpl)
        ids = [10] * 1200 + [USER_ID] + [11] * 3000
        with mock.patch.dict(
            os.environ,
            {"STRATA_DS4_RESTORE_POINTS": "6", "STRATA_DS4_RESTORE_TAIL": "512"},
            clear=False,
        ):
            list(svc.run(ids, False, None, 16, {"_dsv41_restore": {"shared": 42}}, threading.Event()))
        self.assertEqual(len(eng.seen_sampling), 1)
        pts = eng.seen_sampling[0].get("_dsv41_restore")
        self.assertIsInstance(pts, dict)
        self.assertEqual(pts.get("shared"), 1200)
        self.assertEqual(pts.get("tail"), len(ids) - 512)
        self.assertTrue(pts.get("marks"))

        with mock.patch.dict(os.environ, {"STRATA_DS4_RESTORE_POINTS": "0"}, clear=False):
            list(svc.run(ids, False, None, 16, {"_dsv41_restore": {"shared": 42}}, threading.Event()))
        self.assertNotIn("_dsv41_restore", eng.seen_sampling[1])

    def _make_stub_engine(self, *, dsv41: bool, multi: int):
        eng = object.__new__(StrataEngine)
        eng.gen = 1
        eng.dsv41_engine = dsv41
        eng.dsv41_multi = multi
        eng.batch = multi if multi > 1 else 0
        eng.hy4_engine = False
        eng.inkling_engine = False
        eng.ling32_engine = False
        eng.nemochonk_engine = False
        eng.muse_engine = False
        eng.split_engine = False
        eng.silence_s = 0
        eng.wlock = threading.Lock()
        eng.lines = queue.Queue()
        eng.last = {}
        eng.progress = None
        eng.progress_ms = 0
        eng.reused = 0
        eng.prefill_tok_s_mean = None
        eng.stat = {}
        eng.alive = lambda: True
        if multi > 1:
            eng.slot_busy = [False] * multi
            eng.slot_claims = set()
            eng.slot_releasing = set()
            eng.slot_live = [None] * multi
            eng.slot_used = [0.0] * multi
            eng.slot_held = [[] for _ in range(multi)]
            eng.slot_cv = threading.Condition()
            eng.slot_q = [queue.Queue() for _ in range(multi)]
            eng._dsv41_rids = {}
        return eng

    def test_strata_engine_generate_solo_and_multislot_rid_emit_restore_keys(self):
        restore = {"marks": [1500, 2000], "tail": 2500, "shared": 1200}

        # Solo path: emits marks/tail/shared only when dsv41_engine=True.
        solo = self._make_stub_engine(dsv41=True, multi=0)
        stdin = io.StringIO()
        solo.proc = type("Proc", (), {"stdin": stdin})()
        solo.lines.put("T 65")
        solo.lines.put("DONE 1 3 1.0 1.0 stop 0 0 0 0 0")
        got_solo = list(solo.generate([1, 2, 3], 16, {"_dsv41_restore": restore}, threading.Event()))
        self.assertEqual(got_solo, [65])
        line_solo = stdin.getvalue().strip()
        self.assertIn(" marks=1500,2000 tail=2500 shared=1200", line_solo)
        self.assertNotIn("rid=", line_solo)

        non_ds = self._make_stub_engine(dsv41=False, multi=0)
        stdin_non_ds = io.StringIO()
        non_ds.proc = type("Proc", (), {"stdin": stdin_non_ds})()
        non_ds.lines.put("T 65")
        non_ds.lines.put("DONE 1 3 1.0 1.0 stop 0 0 0 0 0")
        list(non_ds.generate([1, 2, 3], 16, {"_dsv41_restore": restore}, threading.Event()))
        line_non_ds = stdin_non_ds.getvalue().strip()
        self.assertNotIn("marks=", line_non_ds)
        self.assertNotIn("shared=", line_non_ds)

        # Multi-slot path (--parallel N): emits marks/tail/shared alongside rid=.
        multi = self._make_stub_engine(dsv41=True, multi=2)
        sent = []

        def fake_send(born, cmd):
            sent.append((born, cmd))
            multi.slot_q[0].put("T 1 65")
            multi.slot_q[0].put("DONE 1 1 3 1.0 1.0 stop 0 0 0 0 0")

        multi._send_for = fake_send
        got_multi = list(multi.generate([1, 2, 3], 16, {"_dsv41_restore": restore}, threading.Event()))
        self.assertEqual(got_multi, [65])
        self.assertEqual(len(sent), 1)
        self.assertIn(" marks=1500,2000 tail=2500 shared=1200 rid=1 1,2,3", sent[0][1])


if __name__ == "__main__":
    unittest.main()
