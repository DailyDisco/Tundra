"""Unit tests for DeepSeek-V4.1-Flash serve-side restore-point spread."""
from __future__ import annotations

import os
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


if __name__ == "__main__":
    unittest.main()
