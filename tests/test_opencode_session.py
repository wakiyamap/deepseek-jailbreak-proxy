#!/usr/bin/env python3
"""Tests for the OpenCode Go / Zen `x-opencode-session` header handling.

Run with: python3 -m unittest discover -s tests -v
No network access: urllib.request.urlopen is stubbed and the request
headers of every upstream call are captured.
"""
import copy
import json
import os
import sys
import unittest
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jbproxy  # noqa: E402


class _FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def headers(self):
        return {"Content-Type": "application/json"}

    def read(self):
        return json.dumps({
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0,
            "model": "test",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }).encode()


class OpenCodeSessionTest(unittest.TestCase):
    def setUp(self):
        self._cfg = copy.deepcopy(jbproxy.CFG)
        self.captured = []
        orig = urllib.request.urlopen

        def fake_urlopen(req, timeout=None):
            self.captured.append(dict(req.header_items()))
            return _FakeResponse()

        urllib.request.urlopen = fake_urlopen
        self.addCleanup(setattr, urllib.request, "urlopen", orig)
        self.addCleanup(self._restore)
        jbproxy.CFG["upstream"]["api_key"] = "test-key"
        jbproxy._set_client_session(None)

    def _restore(self):
        jbproxy.CFG.clear()
        jbproxy.CFG.update(self._cfg)
        jbproxy._set_client_session(None)

    def _call(self):
        return jbproxy._upstream_chat([{"role": "user", "content": "hi"}])

    def _session_of(self, headers):
        for k, v in headers.items():
            if k.lower() == "x-opencode-session":
                return v
        return None

    def _use_go(self):
        jbproxy.CFG["provider"] = "opencode-go"
        jbproxy.CFG["upstream"]["base_url"] = "https://opencode.ai/zen/go/v1"

    def test_go_upstream_gets_a_session_header(self):
        self._use_go()
        self._call()
        self.assertTrue(self._session_of(self.captured[-1]))

    def test_session_is_stable_across_calls(self):
        # main + retry + judge + backfill all go through _upstream_chat and
        # must share one value, or the conversation loses its backend pin.
        self._use_go()
        self._call()
        self._call()
        self.assertEqual(self._session_of(self.captured[0]),
                         self._session_of(self.captured[1]))

    def test_client_session_is_forwarded_verbatim(self):
        self._use_go()
        jbproxy._set_client_session("client-session-123")
        self._call()
        self.assertEqual(self._session_of(self.captured[-1]), "client-session-123")

    def test_non_opencode_upstream_gets_no_header(self):
        jbproxy.CFG["provider"] = "fireworks"
        jbproxy.CFG["upstream"]["base_url"] = "https://api.fireworks.ai/inference/v1"
        self._call()
        self.assertIsNone(self._session_of(self.captured[-1]))

    def test_explicit_header_in_config_wins(self):
        self._use_go()
        jbproxy.CFG["upstream"]["headers"] = {"x-opencode-session": "pinned"}
        jbproxy._set_client_session("client-session-123")
        self._call()
        self.assertEqual(self._session_of(self.captured[-1]), "pinned")

    def test_opencode_session_off_disables(self):
        self._use_go()
        jbproxy.CFG["upstream"]["opencode_session"] = False
        self._call()
        self.assertIsNone(self._session_of(self.captured[-1]))

    def test_user_agent_is_not_the_urllib_default(self):
        # Cloudflare-fronted upstreams (opencode.ai) reject Python-urllib
        # with 403 error code 1010, so every upstream call needs a UA.
        self._use_go()
        self._call()
        uas = [v for k, v in self.captured[-1].items() if k.lower() == "user-agent"]
        self.assertTrue(uas)
        self.assertNotIn("Python-urllib", uas[0])

    def test_opencode_session_can_be_forced_for_custom_host(self):
        jbproxy.CFG["provider"] = "generic"
        jbproxy.CFG["upstream"]["base_url"] = "http://127.0.0.1:9000/v1"
        jbproxy.CFG["upstream"]["opencode_session"] = True
        self._call()
        self.assertTrue(self._session_of(self.captured[-1]))


if __name__ == "__main__":
    unittest.main()
