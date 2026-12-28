"""Unit tests for the 8x BOS loop guard holding BOS runs from token 1."""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

TERM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERM))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, EngineNonFinite, Service  # noqa: E402
from serve.server_parts.base import (  # noqa: E402
    BOS_LOOP_ID,
    BOS_LOOP_STOP_NOTE,
    BOS_LOOP_STOP_TOKENS,
    BosLoopGuard,
)


class SeqEngine:
    max_context = 4096

    def __init__(self, tok, seq):
        self.tok = tok
        self.seq = list(seq)
        self.last = None
        self.info = {}

    def alive(self):
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        emitted = 0
        for t in self.seq[:max_new]:
            emitted += 1
            yield t
        self.last = {
            "finish": "length" if emitted == max_new else "stop",
            "prompt_tokens": len(ids),
            "generated": emitted,
            "reused": 0,
            "prompt_ms": 1.0,
            "decode_ms": 1.0,
        }


class DeepTok(ByteTokenizer):
    def __init__(self):
        super().__init__()
        self.special_ids = {"bos": 0, "eos": 1}

    def encode(self, text, parse_special=True):
        if parse_special and text == "<|im_end|>":
            return [1]
        return super().encode(text, parse_special=parse_special)


class BosLoopGuardUnitTests(unittest.TestCase):
    def test_holds_from_token_one_and_releases_short_run(self):
        g = BosLoopGuard(bos_id=BOS_LOOP_ID, bos_reps=BOS_LOOP_STOP_TOKENS)
        self.assertEqual(g.hold, 0)
        for i in range(1, 4):
            tripped, emit = g.push(BOS_LOOP_ID)
            self.assertFalse(tripped)
            self.assertEqual(emit, [])
            self.assertEqual(g.hold, i)
        tripped, emit = g.push(42)
        self.assertFalse(tripped)
        self.assertEqual(emit, [0, 0, 0, 42])
        self.assertEqual(g.hold, 0)

    def test_trips_on_eighth_consecutive_bos(self):
        g = BosLoopGuard(bos_id=0, bos_reps=8)
        for i in range(1, 8):
            tripped, emit = g.push(0)
            self.assertFalse(tripped)
            self.assertEqual(emit, [])
            self.assertEqual(g.hold, i)
        tripped, emit = g.push(0)
        self.assertTrue(tripped)
        self.assertEqual(emit, [])

    def test_disabled_when_bos_id_none_or_reps_zero(self):
        g_none = BosLoopGuard(bos_id=None, bos_reps=8)
        self.assertEqual(g_none.push(0), (False, [0]))
        g_zero = BosLoopGuard(bos_id=0, bos_reps=0)
        self.assertEqual(g_zero.push(0), (False, [0]))

    def test_flush_releases_partial_run(self):
        g = BosLoopGuard(bos_id=0, bos_reps=8)
        g.push(0)
        g.push(0)
        self.assertEqual(g.flush(), [0, 0])
        self.assertEqual(g.hold, 0)
        self.assertEqual(g.flush(), [])


class ServiceBosLoopGuardTests(unittest.TestCase):
    def _tpl(self):
        return ChatTemplate(TERM / "serve" / "chat_template.jinja")

    def test_service_aborts_on_eight_bos_at_start_of_thinking(self):
        tok = DeepTok()
        eng = SeqEngine(tok, [0] * 20)
        svc = Service(eng, tok, self._tpl())
        events, done = [], None
        for kind, val in svc.run(tok.encode("go"), True, None, 200, {}, threading.Event()):
            if kind == "event":
                events.append(val)
            elif kind == "done":
                done = val
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(content, BOS_LOOP_STOP_NOTE)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["completion_tokens"], 0)

    def test_service_aborts_after_text_without_counting_dropped_bos(self):
        tok = DeepTok()
        seq = list(tok.encode("hi")) + [0] * 10
        eng = SeqEngine(tok, seq)
        svc = Service(eng, tok, self._tpl())
        events, done = [], None
        for kind, val in svc.run(tok.encode("go"), False, None, 200, {}, threading.Event()):
            if kind == "event":
                events.append(val)
            elif kind == "done":
                done = val
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(content, "hi")
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["completion_tokens"], 2)

    def test_service_allows_seven_bos_followed_by_eos(self):
        tok = DeepTok()
        seq = [0] * 7 + [1]
        eng = SeqEngine(tok, seq)
        svc = Service(eng, tok, self._tpl())
        events, done = [], None
        for kind, val in svc.run(tok.encode("go"), False, None, 200, {}, threading.Event()):
            if kind == "event":
                events.append(val)
            elif kind == "done":
                done = val
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertNotIn(BOS_LOOP_STOP_NOTE, content)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["completion_tokens"], 8)

    def test_service_guard_bos_id_selection(self):
        tok = DeepTok()
        svc = Service(SeqEngine(tok, []), tok, self._tpl())
        self.assertEqual(svc._guard_bos_id(), 0)
        tok_gguf = ByteTokenizer()
        tok_gguf.special_ids = {"tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1}
        svc_gguf = Service(SeqEngine(tok_gguf, []), tok_gguf, self._tpl())
        self.assertEqual(svc_gguf._guard_bos_id(), 0)
        tok_other = ByteTokenizer()
        tok_other.special_ids = {"eos": 1}
        tok_other.bos_id = 556
        svc2 = Service(SeqEngine(tok_other, []), tok_other, self._tpl())
        self.assertEqual(svc2._guard_bos_id(), 556)
        tok_default = ByteTokenizer()
        svc3 = Service(SeqEngine(tok_default, []), tok_default, self._tpl())
        self.assertIsNone(svc3._guard_bos_id())
        tok_qwen = ByteTokenizer()
        tok_qwen.special_ids = {"eos": 1, "pad": 2}
        svc4 = Service(SeqEngine(tok_qwen, []), tok_qwen, self._tpl())
        self.assertIsNone(svc4._guard_bos_id())

    def test_service_does_not_trip_on_token_zero_when_bos_undefined(self):
        tok = ByteTokenizer()
        tok.special_ids = {"eos": 1}
        eos = tok.encode("<|im_end|>", parse_special=True)[0]
        seq = [0] * 12 + [eos]
        eng = SeqEngine(tok, seq)
        svc = Service(eng, tok, self._tpl())
        events, done = [], None
        for kind, val in svc.run(tok.encode("go"), False, None, 200, {}, threading.Event()):
            if kind == "event":
                events.append(val)
            elif kind == "done":
                done = val
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertNotIn(BOS_LOOP_STOP_NOTE, content)
        self.assertEqual(content, "\x00" * 12)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["completion_tokens"], 13)

    def test_service_nonfinite_before_first_token_resets_held_bos(self):
        tok = DeepTok()

        class NonFiniteBosEngine:
            max_context = 4096

            def __init__(self):
                self.tok = tok
                self.last = None
                self.info = {}
                self.calls = 0

            def alive(self):
                return True

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.calls += 1
                if self.calls == 1:
                    for t in (0, 0, 0):
                        yield t
                    self.last = {"finish": "nonfinite", "prompt_tokens": len(ids), "generated": 3, "reused": 0}
                    raise EngineNonFinite("nonfinite")
                out = [0] * 5 + list(tok.encode("ok")) + [1]
                for t in out[:max_new]:
                    yield t
                self.last = {"finish": "stop", "prompt_tokens": len(ids), "generated": len(out), "reused": 0}

        eng = NonFiniteBosEngine()
        svc = Service(eng, tok, self._tpl())
        events, done = [], None
        for kind, val in svc.run(tok.encode("go"), False, None, 200, {}, threading.Event()):
            if kind == "event":
                events.append(val)
            elif kind == "done":
                done = val
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(eng.calls, 2)
        self.assertEqual(content, "\x00" * 5 + "ok")
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["completion_tokens"], 8)

    def test_service_nonfinite_mid_reply_drops_held_bos(self):
        tok = DeepTok()

        class MidNonFiniteBosEngine:
            max_context = 4096

            def __init__(self):
                self.tok = tok
                self.last = None
                self.info = {}
                self.calls = 0

            def alive(self):
                return True

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.calls += 1
                for t in list(tok.encode("hi")) + [0, 0, 0]:
                    yield t
                self.last = {"finish": "nonfinite", "prompt_tokens": len(ids), "generated": 5, "reused": 0}
                raise EngineNonFinite("nonfinite")

        eng = MidNonFiniteBosEngine()
        svc = Service(eng, tok, self._tpl())
        events, done = [], None
        for kind, val in svc.run(tok.encode("go"), False, None, 200, {}, threading.Event()):
            if kind == "event":
                events.append(val)
            elif kind == "done":
                done = val
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(eng.calls, 1)
        self.assertEqual(content, "hi")
        self.assertEqual(done["finish"], "length")
        self.assertEqual(done["completion_tokens"], 2)

    def test_service_bos_loop_does_not_trigger_reasoning_close_retry(self):
        tok = DeepTok()
        eng = SeqEngine(tok, [0] * 20)
        svc = Service(eng, tok, self._tpl())
        svc.reasoning_close_retry = True
        events, done = [], None
        for kind, val in svc.run(tok.encode("go"), True, None, 200, {}, threading.Event()):
            if kind == "event":
                events.append(val)
            elif kind == "done":
                done = val
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(content, BOS_LOOP_STOP_NOTE)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["completion_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
