"""Regression tests for sse_gateway.py: SSE normalizer and bind/auth policy."""

import http.client
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path


def _load_gateway():
    # Keep the import side-effect free: the module opens /dev/shm when HARP_CACHE
    # is enabled, which a unit test must not do. Restore the caller's environment.
    previous = os.environ.get("HARP_CACHE")
    os.environ["HARP_CACHE"] = "0"
    try:
        path = Path(__file__).resolve().parent / "sse_gateway.py"
        spec = importlib.util.spec_from_file_location("sse_gateway_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            os.environ.pop("HARP_CACHE", None)
        else:
            os.environ["HARP_CACHE"] = previous
    return module


gw = _load_gateway()

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"


def _event(type_, **payload):
    payload["type"] = type_
    return f"event: {type_}\ndata: {json.dumps(payload)}\n\n"


def _stream(parts):
    out = [
        _event(
            "message_start",
            message={
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "test",
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ),
        _event(
            "content_block_start",
            index=0,
            content_block={"type": "text", "text": ""},
        ),
    ]
    for part in parts:
        out.append(
            _event(
                "content_block_delta",
                index=0,
                delta={"type": "text_delta", "text": part},
            )
        )
    out.append(_event("content_block_stop", index=0))
    out.append(
        _event(
            "message_delta",
            delta={"stop_reason": "end_turn", "stop_sequence": None},
            usage={"output_tokens": 1},
        )
    )
    out.append(_event("message_stop"))
    return "".join(out)


def _events(rendered):
    events = []
    for block in rendered.split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def _assert_valid_sse_blocks(testcase, events):
    """Verify Anthropic SSE block lifecycle invariants and forbid empty text blocks."""
    blocks = []
    active = None
    expected_idx = 0
    for ev in events:
        etype = ev.get("type")
        if etype == "content_block_start":
            testcase.assertIsNone(active, f"nested content_block_start before stop: {events}")
            idx = ev["index"]
            testcase.assertEqual(idx, expected_idx, f"non-sequential block index in {events}")
            expected_idx += 1
            cb = ev["content_block"]
            active = {
                "index": idx,
                "type": cb["type"],
                "name": cb.get("name"),
                "text": "",
                "thinking": "",
                "partial_json": "",
                "deltas": 0,
            }
        elif etype == "content_block_delta":
            testcase.assertIsNotNone(active, f"delta without open block: {events}")
            testcase.assertEqual(ev["index"], active["index"], f"delta index mismatch: {events}")
            delta = ev["delta"]
            active["deltas"] += 1
            if delta.get("type") == "text_delta":
                active["text"] += delta.get("text", "")
            elif delta.get("type") == "thinking_delta":
                active["thinking"] += delta.get("thinking", "")
            elif delta.get("type") == "input_json_delta":
                active["partial_json"] += delta.get("partial_json", "")
        elif etype == "content_block_stop":
            testcase.assertIsNotNone(active, f"stop without open block: {events}")
            testcase.assertEqual(ev["index"], active["index"], f"stop index mismatch: {events}")
            if active["type"] == "text":
                testcase.assertGreater(active["deltas"], 0, f"empty text block emitted: {events}")
                testcase.assertTrue(active["text"], f"blank text block emitted: {events}")
            elif active["type"] == "tool_use":
                testcase.assertGreater(active["deltas"], 0, f"empty tool_use block emitted: {events}")
            blocks.append(active)
            active = None
    testcase.assertIsNone(active, f"unclosed content block at stream end: {events}")
    return blocks


class ToolCallStreamingTest(unittest.TestCase):
    def _run(self, parts):
        stream_filter = gw.ThinkBlockFilter(
            mode="med", schemas={"Bash": {"command": {"type": "string"}}}
        )
        rendered = stream_filter.feed(_stream(parts)) + stream_filter.flush()
        return _events(rendered)

    def _assert_single_bash_call(self, events):
        blocks = _assert_valid_sse_blocks(self, events)
        tool_blocks = [b for b in blocks if b["type"] == "tool_use"]
        self.assertEqual(len(tool_blocks), 1, events)
        self.assertEqual(tool_blocks[0]["name"], "Bash")
        self.assertEqual(json.loads(tool_blocks[0]["partial_json"]), {"command": "ls"})
        message_delta = next(e for e in events if e["type"] == "message_delta")
        self.assertEqual(message_delta["delta"]["stop_reason"], "tool_use")
        return blocks

    def test_tool_call_in_one_delta(self):
        text = (
            TOOL_OPEN
            + '{"name": "Bash", "arguments": {"command": "ls"}}'
            + TOOL_CLOSE
        )
        blocks = self._assert_single_bash_call(self._run([text]))
        self.assertEqual([(b["index"], b["type"]) for b in blocks], [(0, "tool_use")])

    def test_close_tag_split_across_deltas(self):
        text = (
            TOOL_OPEN
            + '{"name": "Bash", "arguments": {"command": "ls"}}'
            + TOOL_CLOSE
        )
        for split in range(1, len(text)):
            with self.subTest(split=split):
                blocks = self._assert_single_bash_call(self._run([text[:split], text[split:]]))
                self.assertEqual([(b["index"], b["type"]) for b in blocks], [(0, "tool_use")])

    def test_text_before_and_after_tool_call(self):
        text = (
            "Running it now.\n"
            + TOOL_OPEN
            + '{"name": "Bash", "arguments": {"command": "ls"}}'
            + TOOL_CLOSE
            + "\nDone."
        )
        for split in range(1, len(text)):
            with self.subTest(split=split):
                events = self._run([text[:split], text[split:]])
                self._assert_single_bash_call(events)
                visible = "".join(
                    e["delta"]["text"]
                    for e in events
                    if e["type"] == "content_block_delta"
                    and e.get("delta", {}).get("type") == "text_delta"
                )
                self.assertIn("Running it now.", visible)
                self.assertIn("Done.", visible)
                self.assertNotIn("<tool_call>", visible)
                self.assertNotIn("</tool_call>", visible)


class NativeBlockIndexTest(unittest.TestCase):
    """Native thinking-after-text streams must never reuse or orphan block indices."""

    def _native_stream(self):
        def cb_start(index, cb):
            return _event("content_block_start", index=index, content_block=cb)

        def cb_delta(index, delta):
            return _event("content_block_delta", index=index, delta=delta)

        return (
            _event(
                "message_start",
                message={
                    "id": "msg", "type": "message", "role": "assistant",
                    "content": [], "model": "test", "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )
            + cb_start(0, {"type": "text", "text": ""})
            + cb_delta(0, {"type": "text_delta", "text": "Here"})
            + _event("content_block_stop", index=0)
            + cb_start(1, {"type": "thinking", "thinking": ""})
            + cb_delta(1, {"type": "thinking_delta", "thinking": "double check"})
            + _event("content_block_stop", index=1)
            + cb_start(2, {"type": "text", "text": ""})
            + cb_delta(2, {"type": "text_delta", "text": "Final: 42."})
            + _event("content_block_stop", index=2)
            + _event(
                "message_delta",
                delta={"stop_reason": "end_turn", "stop_sequence": None},
                usage={"output_tokens": 3},
            )
            + _event("message_stop")
        )

    def test_native_thinking_after_text_uses_distinct_indices(self):
        stream = self._native_stream()
        for feed_size in (1, 2, 3, 5, 7, 11, 13, 4096):
            with self.subTest(feed=feed_size):
                stream_filter = gw.ThinkBlockFilter(mode="med", schemas={})
                rendered = ""
                for i in range(0, len(stream), feed_size):
                    rendered += stream_filter.feed(stream[i:i + feed_size])
                rendered += stream_filter.flush()
                events = _events(rendered)

                starts = [
                    (e["index"], e["content_block"]["type"])
                    for e in events
                    if e["type"] == "content_block_start"
                ]
                stops = [e["index"] for e in events if e["type"] == "content_block_stop"]
                deltas = [
                    (e["index"], e["delta"]["type"])
                    for e in events
                    if e["type"] == "content_block_delta"
                ]
                opened = [i for i, _ in starts]
                self.assertEqual(
                    len(opened), len(set(opened)),
                    f"duplicate block index in {starts}",
                )
                self.assertEqual(
                    sorted(opened), sorted(set(stops)),
                    "every opened block must be stopped exactly once",
                )
                self.assertTrue(
                    all(i in opened for i, _ in deltas),
                    f"delta on a block that never opened: {deltas}",
                )
                self.assertEqual(
                    [t for _, t in starts], ["text", "thinking", "text"]
                )

    def test_native_thinking_after_text_in_no_think_mode(self):
        """mode=no still emits the text block; its stop must be closed when thinking follows."""
        stream = self._native_stream()
        for feed_size in (1, 3, 7, 64, 4096):
            with self.subTest(feed=feed_size):
                stream_filter = gw.ThinkBlockFilter(mode="no", schemas={})
                rendered = ""
                for i in range(0, len(stream), feed_size):
                    rendered += stream_filter.feed(stream[i:i + feed_size])
                rendered += stream_filter.flush()
                events = _events(rendered)

                opened = [
                    e["index"] for e in events
                    if e["type"] == "content_block_start"
                ]
                stopped = [
                    e["index"] for e in events
                    if e["type"] == "content_block_stop"
                ]
                self.assertEqual(len(opened), len(set(opened)),
                                 f"duplicate block index in {opened}")
                self.assertEqual(sorted(opened), sorted(stopped),
                                 f"block lifecycle mismatch: {opened} vs {stopped}")
                # thinking content must be suppressed in mode=no
                self.assertFalse(any(
                    e.get("delta", {}).get("type") == "thinking_delta"
                    for e in events
                ))


class ValidateGatewayBindTest(unittest.TestCase):
    """Non-loopback binds (and wildcard CORS) must require an API key."""

    def test_loopback_hosts_need_no_key(self):
        for host in ("127.0.0.1", "127.0.0.2", "127.255.0.1", "::1", "[::1]",
                     "localhost", "LOCALHOST", "localhost.", " 127.0.0.1 "):
            with self.subTest(host=host):
                gw._validate_gateway_bind(host, "", "http://127.0.0.1:8787")

    def test_non_loopback_hosts_rejected_without_key(self):
        # "" would bind every interface; "127.1"/hostnames are not canonical
        # loopback, so they fail closed instead of being guessed at.
        # Uses RFC 5737 TEST-NET addresses (never RFC1918 private LAN IPs).
        for host in ("0.0.0.0", "::", "::0", "[::]", "0:0:0:0:0:0:0:0", "",
                     "   ", "192.0.2.10", "198.51.100.5", "203.0.113.10",
                     "8.8.8.8", "myhost", "example.local", "0", "127.1",
                     "[localhost]", "127.0.0.1%eth0"):
            with self.subTest(host=host):
                with self.assertRaises(ValueError):
                    gw._validate_gateway_bind(host, "")

    def test_non_loopback_allowed_with_key(self):
        for host in ("0.0.0.0", "::", "192.0.2.10", "myhost"):
            with self.subTest(host=host):
                gw._validate_gateway_bind(host, "secret")

    def test_whitespace_key_counts_as_no_key(self):
        with self.assertRaises(ValueError):
            gw._validate_gateway_bind("0.0.0.0", "   ")

    def test_wildcard_cors_requires_key_even_on_loopback(self):
        with self.assertRaises(ValueError):
            gw._validate_gateway_bind("127.0.0.1", "", "*")
        gw._validate_gateway_bind("127.0.0.1", "secret", "*")
        gw._validate_gateway_bind("0.0.0.0", "secret", "*")
        gw._validate_gateway_bind("127.0.0.1", "", "")


class GatewayAuthHttpTest(unittest.TestCase):
    """Real HTTP against GatewayHandler on an ephemeral loopback port.

    The configured GATEWAY_HOST/API key globals are patched per test; the
    socket itself always stays on 127.0.0.1. A POST with a bogus
    Content-Length returns 400 only after auth passes, so 400 vs 401
    distinguishes "authenticated" from "rejected" without an upstream.
    """

    def _serve(self, configured_host, api_key):
        saved = (gw.GATEWAY_HOST, gw.GATEWAY_API_KEY)
        gw.GATEWAY_HOST, gw.GATEWAY_API_KEY = configured_host, api_key
        server = ThreadingHTTPServer(("127.0.0.1", 0), gw.GatewayHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(),
                                 setattr(gw, "GATEWAY_HOST", saved[0]),
                                 setattr(gw, "GATEWAY_API_KEY", saved[1])))
        return server.server_address[1]

    def _post_status(self, port, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", "/v1/chat/completions",
                            skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", "127.0.0.1")
            conn.putheader("Content-Length", "bogus")
            for name, value in (headers or {}).items():
                conn.putheader(name, value)
            conn.endheaders()
            return conn.getresponse().status
        finally:
            conn.close()

    def test_loopback_without_key_still_open(self):
        port = self._serve("127.0.0.1", "")
        self.assertEqual(self._post_status(port), 400)

    def test_non_loopback_without_key_fails_closed(self):
        port = self._serve("0.0.0.0", "")
        self.assertEqual(self._post_status(port), 401)
        self.assertEqual(
            self._post_status(port, {"Authorization": "Bearer anything"}), 401)

    def test_non_loopback_with_key_requires_it(self):
        port = self._serve("0.0.0.0", "secret")
        self.assertEqual(self._post_status(port), 401)
        self.assertEqual(
            self._post_status(port, {"Authorization": "Bearer wrong"}), 401)
        self.assertEqual(
            self._post_status(port, {"Authorization": "Bearer secret"}), 400)
        self.assertEqual(
            self._post_status(port, {"x-api-key": "secret"}), 400)


class GatewayStartupTest(unittest.TestCase):
    """The real entry point must refuse unsafe configs before binding."""

    def _run_gateway(self, env_extra, args=("0",)):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("GATEWAY_")}
        env.update({"HARP_CACHE": "0"}, **env_extra)
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent
                                 / "sse_gateway.py"), *args],
            env=env, capture_output=True, text=True, timeout=15)

    def test_refuses_non_loopback_without_key(self):
        for env_extra in ({"GATEWAY_HOST": "0.0.0.0"},
                          {"GATEWAY_HOST": "192.0.2.10"},
                          {"GATEWAY_HOST": "0.0.0.0",
                           "GATEWAY_API_KEY": "   "},
                          {"GATEWAY_CORS_ORIGIN": "*"}):
            with self.subTest(env=env_extra):
                result = self._run_gateway(env_extra)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("Refusing to start", result.stderr)
                self.assertIn("GATEWAY_API_KEY", result.stderr)
                self.assertNotIn("Listening", result.stdout)

    def test_loopback_without_key_starts_and_serves(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("GATEWAY_")}
        env.update({"HARP_CACHE": "0", "GATEWAY_HOST": "127.0.0.1"})
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parent
                                 / "sse_gateway.py"), str(port)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            status = None
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", port,
                                                      timeout=2)
                    conn.request("GET", "/")  # local UI; /health proxies upstream
                    status = conn.getresponse().status
                    conn.close()
                    break
                except OSError:
                    time.sleep(0.1)
            self.assertEqual(status, 200)
        finally:
            proc.terminate()
            proc.wait(timeout=10)


class ShmSlot0AndWarmupSecurityTest(unittest.TestCase):
    """Fail-closed /dev/shm Slot-0 lstat checks and O_NOFOLLOW warmup payload capture."""

    def test_slot0_snapshot_validation_rejects_symlinks_fifos_and_permissive_modes(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "slot0_good.bin"
            good.write_bytes(b"ok")
            os.chmod(good, 0o600)
            self.assertTrue(gw._is_safe_slot0_snapshot(str(good)))

            perm = Path(td) / "slot0_perm.bin"
            perm.write_bytes(b"bad")
            os.chmod(perm, 0o644)
            if os.name != "nt":
                self.assertFalse(gw._is_safe_slot0_snapshot(str(perm)))

            link = Path(td) / "slot0_link.bin"
            os.symlink(good, link)
            self.assertFalse(gw._is_safe_slot0_snapshot(str(link)))

            dangling = Path(td) / "slot0_dangling.bin"
            os.symlink(Path(td) / "does_not_exist", dangling)
            self.assertFalse(gw._is_safe_slot0_snapshot(str(dangling)))

            if hasattr(os, "mkfifo"):
                fifo = Path(td) / "slot0_fifo.bin"
                os.mkfifo(fifo, 0o600)
                self.assertFalse(gw._is_safe_slot0_snapshot(str(fifo)))

            # Verify _ensure_slot0_restored never contacts upstream when pre-existing /dev/shm snap is unsafe
            snap_name = f"test_slot0_{os.getpid()}.bin"
            uid_snap = f"/dev/shm/test_slot0_{os.getpid()}_{gw._EUID}.bin"
            try:
                Path(uid_snap).unlink(missing_ok=True)
                os.symlink(good, uid_snap)
                with mock.patch.object(gw, "SLOT0_SNAPSHOT_NAME", snap_name), \
                     mock.patch.object(gw.urllib.request, "urlopen") as mock_open:
                    gw._ensure_slot0_restored("http://127.0.0.1:8789")
                    mock_open.assert_not_called()
            finally:
                try:
                    os.unlink(uid_snap)
                except OSError:
                    pass

    def test_warmup_payload_capture_enforces_nofollow_and_0600(self):
        import stat
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            victim = Path(td) / "victim.txt"
            victim.write_text("do-not-overwrite", encoding="utf-8")
            link = Path(td) / "warmup_link.json"
            os.symlink(victim, link)
            with self.assertRaises(OSError):
                gw._write_warmup_payload_secure(str(link), {"hello": "world"})
            self.assertEqual(victim.read_text(encoding="utf-8"), "do-not-overwrite")

            if hasattr(os, "mkfifo"):
                fifo = Path(td) / "warmup_fifo.json"
                os.mkfifo(fifo, 0o600)
                with self.assertRaises(OSError):
                    gw._write_warmup_payload_secure(str(fifo), {"hello": "world"})

            out = Path(td) / "nested" / "warmup.json"
            gw._write_warmup_payload_secure(str(out), {"model": "test", "ok": True})
            st = os.lstat(out)
            self.assertTrue(stat.S_ISREG(st.st_mode))
            if os.name != "nt":
                self.assertEqual(st.st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), {"model": "test", "ok": True})


class SplitTagNormalizationTest(unittest.TestCase):
    """Regression tests for synchopate/llama-modchip#86 (split opening/stray tags & empty text blocks)."""

    BASH_SCHEMA = {"Bash": {"command": {"type": "string"}}}
    BASH_TOOL_XML = TOOL_OPEN + '{"name": "Bash", "arguments": {"command": "ls"}}' + TOOL_CLOSE
    DSML_BASH_FULL = (
        gw.DSML_TOOL_OPEN
        + f'<{gw.DSML_MARKER}invoke name="Bash">'
        + f'<{gw.DSML_MARKER}parameter name="command" string="true">ls</{gw.DSML_MARKER}parameter>'
        + f'</{gw.DSML_MARKER}invoke>'
        + gw.DSML_TOOL_CLOSE_FULL
    )
    DSML_BASH_PLAIN = (
        gw.DSML_TOOL_OPEN
        + f'<{gw.DSML_MARKER}invoke name="Bash">'
        + f'<{gw.DSML_MARKER}parameter name="command" string="true">ls</parameter>'
        + "</invoke>"
        + gw.DSML_TOOL_CLOSE_PLAIN
    )

    def _run(self, parts, mode="no", schemas=None):
        stream_filter = gw.ThinkBlockFilter(mode=mode, schemas=schemas)
        rendered = stream_filter.feed(_stream(parts)) + stream_filter.flush()
        events = _events(rendered)
        blocks = _assert_valid_sse_blocks(self, events)
        return events, blocks

    def test_split_think_rescues_in_no_mode(self):
        payload = "<think>The answer is 42.</think>"
        cases = (
            [payload],
            list(payload),
            ["  <", "think>The answer is 42.</think>"],
            ["  ", "<", "th", "ink>The answer is 42.</think>"],
            *([payload[:i], payload[i:]] for i in range(1, len(payload))),
        )
        for parts in cases:
            with self.subTest(parts=parts if len(parts) <= 4 else f"len={len(parts)}"):
                events, blocks = self._run(parts, mode="no", schemas={})
                self.assertEqual([(b["index"], b["type"], b["text"]) for b in blocks], [(0, "text", "The answer is 42.")])
                md = next(e for e in events if e["type"] == "message_delta")
                self.assertEqual(md["delta"]["stop_reason"], "end_turn")

    def test_split_think_with_trailing_text_in_med_and_no_modes(self):
        payload = "<think>step one</think>Final answer."
        for mode in ("no", "med"):
            expected_types = ["text"] if mode == "no" else ["thinking", "text"]
            for parts in ([payload], list(payload), *([payload[:i], payload[i:]] for i in range(1, len(payload)))):
                with self.subTest(mode=mode, parts=parts if len(parts) <= 2 else "1-char"):
                    _, blocks = self._run(parts, mode=mode, schemas={})
                    self.assertEqual([b["type"] for b in blocks], expected_types)
                    self.assertEqual(blocks[-1]["text"], "Final answer.")
                    if mode == "med":
                        self.assertEqual(blocks[0]["thinking"], "step one")

    def test_split_stray_closing_tags_stripped_invariantly(self):
        for tag in ("</think>", "</tool_call>", gw.DSML_TOOL_CLOSE_FULL, gw.DSML_TOOL_CLOSE_PLAIN):
            payload = tag + "Hello"
            for schemas in (None, {}, self.BASH_SCHEMA):
                cases = (
                    [payload],
                    list(payload),
                    ["  " + tag[:2], tag[2:] + "Hello"],
                    *([payload[:i], payload[i:]] for i in range(1, len(tag) + 1)),
                )
                for parts in cases:
                    with self.subTest(tag=tag, schemas=schemas, parts=parts if len(parts) <= 2 else "1-char"):
                        _, blocks = self._run(parts, mode="no", schemas=schemas)
                        self.assertEqual([(b["index"], b["type"], b["text"]) for b in blocks], [(0, "text", "Hello")])

    def test_back_to_back_split_tags_and_leading_whitespace(self):
        parts = [
            "  \n</tool_",
            "call>  <th",
            "ink>plan</th",
            "ink>\n  <tool",
            '_call>{"name": "Bash", "arguments": {"command": "ls"}}</tool_call>',
        ]
        events, blocks = self._run(parts, mode="no", schemas=self.BASH_SCHEMA)
        self.assertEqual([(b["index"], b["type"], b["name"]) for b in blocks], [(0, "tool_use", "Bash")])
        self.assertEqual(json.loads(blocks[0]["partial_json"]), {"command": "ls"})
        md = next(e for e in events if e["type"] == "message_delta")
        self.assertEqual(md["delta"]["stop_reason"], "tool_use")

    def test_partial_tag_prefix_followed_by_non_tag_text_flushes_in_order(self):
        cases = (
            (["<th", "is is text"], "<this is text"),
            (["<", " 5"], "< 5"),
            (["  <", " 5"], "< 5"),
            (["</tool_call", "x"], "</tool_callx"),
            ([f"<{gw.DSML_MARKER}", "plain text"], f"<{gw.DSML_MARKER}plain text"),
            (list("<this is a longer response exceeding holdback."), "<this is a longer response exceeding holdback."),
        )
        for parts, expected in cases:
            with self.subTest(expected=expected):
                _, blocks = self._run(parts, mode="no", schemas=self.BASH_SCHEMA)
                self.assertEqual([(b["index"], b["type"], b["text"]) for b in blocks], [(0, "text", expected)])

    def test_eof_while_holding_partial_tag_prefix_flushes_as_text(self):
        for parts, expected in (
            (["<"], "<"),
            (["<th"], "<th"),
            (["</tool_"], "</tool_"),
            ([f"<{gw.DSML_MARKER}"], f"<{gw.DSML_MARKER}"),
            (["  <th"], "<th"),
            (["<", "t", "h"], "<th"),
        ):
            with self.subTest(parts=parts):
                _, blocks = self._run(parts, mode="no", schemas=self.BASH_SCHEMA)
                self.assertEqual([(b["index"], b["type"], b["text"]) for b in blocks], [(0, "text", expected)])

    def test_held_init_prefix_flushes_before_native_tool_or_thinking(self):
        def _build(next_type, next_block, next_delta):
            return (
                _event("message_start", message={"id": "msg", "type": "message", "role": "assistant", "content": [], "model": "test", "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})
                + _event("content_block_start", index=0, content_block={"type": "text", "text": ""})
                + _event("content_block_delta", index=0, delta={"type": "text_delta", "text": "<th"})
                + _event("content_block_stop", index=0)
                + _event("content_block_start", index=1, content_block=next_block)
                + _event("content_block_delta", index=1, delta=next_delta)
                + _event("content_block_stop", index=1)
                + _event("message_delta", delta={"stop_reason": "end_turn", "stop_sequence": None}, usage={"output_tokens": 2})
                + _event("message_stop")
            )

        stream_tool = _build(
            "tool_use",
            {"type": "tool_use", "id": "call_1", "name": "Bash", "input": {}},
            {"type": "input_json_delta", "partial_json": '{"command":"ls"}'},
        )
        f_tool = gw.ThinkBlockFilter(mode="med", schemas=self.BASH_SCHEMA)
        blocks_tool = _assert_valid_sse_blocks(self, _events(f_tool.feed(stream_tool) + f_tool.flush()))
        self.assertEqual([(b["index"], b["type"]) for b in blocks_tool], [(0, "text"), (1, "tool_use")])
        self.assertEqual(blocks_tool[0]["text"], "<th")

        stream_think = _build(
            "thinking",
            {"type": "thinking", "thinking": ""},
            {"type": "thinking_delta", "thinking": "hmm"},
        )
        f_think = gw.ThinkBlockFilter(mode="med", schemas={})
        blocks_think = _assert_valid_sse_blocks(self, _events(f_think.feed(stream_think) + f_think.flush()))
        self.assertEqual([(b["index"], b["type"]) for b in blocks_think], [(0, "text"), (1, "thinking")])
        self.assertEqual(blocks_think[0]["text"], "<th")

    def test_schemas_none_empty_and_allowlist_consistency(self):
        # schemas=None allows tools across INIT, THINKING, and TEXT (including split openers and preceded by text).
        for payload in (self.BASH_TOOL_XML, self.DSML_BASH_FULL, self.DSML_BASH_PLAIN):
            for parts in ([payload], [payload[:5], payload[5:]], list(payload)):
                with self.subTest(schemas="None", payload=payload[:16], parts=len(parts)):
                    events, blocks = self._run(parts, mode="no", schemas=None)
                    self.assertEqual([(b["index"], b["type"], b["name"]) for b in blocks], [(0, "tool_use", "Bash")])
                    self.assertEqual(json.loads(blocks[0]["partial_json"]), {"command": "ls"})
                    md = next(e for e in events if e["type"] == "message_delta")
                    self.assertEqual(md["delta"]["stop_reason"], "tool_use")

            # Preceded by prose -> enters TEXT state first; schemas=None must still detect tool calls there.
            prose_payload = "Running:\n" + payload
            for parts in ([prose_payload], list(prose_payload)):
                with self.subTest(schemas="None-text", payload=payload[:16], parts=len(parts)):
                    events, blocks = self._run(parts, mode="no", schemas=None)
                    self.assertEqual([(b["index"], b["type"]) for b in blocks], [(0, "text"), (1, "tool_use")])
                    self.assertEqual(blocks[0]["text"], "Running:\n")
                    self.assertEqual(blocks[1]["name"], "Bash")
                    md = next(e for e in events if e["type"] == "message_delta")
                    self.assertEqual(md["delta"]["stop_reason"], "tool_use")

        # schemas={} disables tool parsing everywhere and emits literal text without holding tool openers in INIT.
        for payload in (self.BASH_TOOL_XML, self.DSML_BASH_FULL):
            for parts in ([payload], [payload[:5], payload[5:]], list(payload)):
                with self.subTest(schemas="empty", payload=payload[:16], parts=len(parts)):
                    events, blocks = self._run(parts, mode="no", schemas={})
                    self.assertEqual([(b["index"], b["type"]) for b in blocks], [(0, "text")])
                    self.assertEqual(blocks[0]["text"], payload)
                    md = next(e for e in events if e["type"] == "message_delta")
                    self.assertEqual(md["delta"]["stop_reason"], "end_turn")

        # With tools disabled, "<tool" is not a prefix of any active INIT tag and transitions to TEXT immediately.
        f_disabled = gw.ThinkBlockFilter(mode="no", schemas={})
        f_disabled.feed(_event("content_block_delta", index=0, delta={"type": "text_delta", "text": "<tool"}))
        self.assertEqual(f_disabled.state, "TEXT")

    def test_normal_text_immediate_transition_and_first_chunk_emission(self):
        # Short non-'<' token leaves INIT immediately without waiting for tag holdback.
        f_short = gw.ThinkBlockFilter(mode="no", schemas=self.BASH_SCHEMA)
        f_short.feed(_event("content_block_delta", index=0, delta={"type": "text_delta", "text": "Hello"}))
        self.assertEqual(f_short.state, "TEXT")

        # Normal text longer than _TAG_HOLDBACK emits start + text_delta on the very first feed().
        first_chunk = "Hello world, this is immediate first-token text!"
        f_long = gw.ThinkBlockFilter(mode="no", schemas=self.BASH_SCHEMA)
        out = f_long.feed(_event("content_block_delta", index=0, delta={"type": "text_delta", "text": first_chunk}))
        evs = _events(out)
        self.assertEqual(evs[0]["type"], "content_block_start")
        self.assertEqual(evs[0]["content_block"]["type"], "text")
        self.assertEqual(evs[1]["type"], "content_block_delta")
        self.assertTrue(evs[1]["delta"]["text"].startswith("Hello world"))

        # Strict tag prefix stays held in INIT with zero emitted events until more bytes arrive.
        f_prefix = gw.ThinkBlockFilter(mode="no", schemas=self.BASH_SCHEMA)
        self.assertEqual(
            f_prefix.feed(_event("content_block_delta", index=0, delta={"type": "text_delta", "text": "<th"})),
            "",
        )
        self.assertEqual(f_prefix.state, "INIT")

    def test_inter_tool_commentary_emits_no_empty_text_block(self):
        call1 = TOOL_OPEN + '{"name": "Bash", "arguments": {"command": "ls"}}' + TOOL_CLOSE
        call2 = TOOL_OPEN + '{"name": "Bash", "arguments": {"command": "pwd"}}' + TOOL_CLOSE
        # Suppressed inter-tool commentary must never leave an empty text block behind.
        payload_long = call1 + "Now call tool:\n" + call2
        for parts in ([payload_long], [call1, "Now call tool:\n", call2]):
            with self.subTest(case="long", parts=len(parts)):
                events, blocks = self._run(parts, mode="no", schemas=self.BASH_SCHEMA)
                self.assertEqual([(b["index"], b["type"], b["name"]) for b in blocks], [
                    (0, "tool_use", "Bash"),
                    (1, "tool_use", "Bash"),
                ])
                self.assertEqual(
                    [json.loads(b["partial_json"]) for b in blocks],
                    [{"command": "ls"}, {"command": "pwd"}],
                )
                md = next(e for e in events if e["type"] == "message_delta")
                self.assertEqual(md["delta"]["stop_reason"], "tool_use")

        # Short commentary fitting within _TAG_HOLDBACK alongside "<tool_call" is suppressed even 1-char-at-a-time.
        payload_short = call1 + "call:\n" + call2
        for parts in ([payload_short], [call1, "call:\n", call2], list(payload_short)):
            with self.subTest(case="short", parts=len(parts)):
                events, blocks = self._run(parts, mode="no", schemas=self.BASH_SCHEMA)
                self.assertEqual([(b["index"], b["type"], b["name"]) for b in blocks], [
                    (0, "tool_use", "Bash"),
                    (1, "tool_use", "Bash"),
                ])

        # Even when 1-char streaming flushes the leading prefix of longer commentary before "<tool_call>",
        # every emitted block must remain non-empty and both tool calls must be parsed.
        events, blocks = self._run(list(payload_long), mode="no", schemas=self.BASH_SCHEMA)
        tool_blocks = [b for b in blocks if b["type"] == "tool_use"]
        self.assertEqual(
            [(b["name"], json.loads(b["partial_json"])) for b in tool_blocks],
            [("Bash", {"command": "ls"}), ("Bash", {"command": "pwd"})],
        )

    def test_one_char_fuzz_splits_across_all_tag_families(self):
        payloads = (
            "<think>check</think>" + self.BASH_TOOL_XML,
            "<think>check</think>" + self.DSML_BASH_FULL,
            "<think>check</think>" + self.DSML_BASH_PLAIN,
            "<think>check" + self.BASH_TOOL_XML,
            "Intro.\n<think>plan</think>" + self.DSML_BASH_FULL + "\nTail.",
        )
        for mode in ("no", "med"):
            for payload in payloads:
                with self.subTest(mode=mode, payload=payload[:28]):
                    _, single_blocks = self._run([payload], mode=mode, schemas=self.BASH_SCHEMA)
                    _, char_blocks = self._run(list(payload), mode=mode, schemas=self.BASH_SCHEMA)
                    norm = lambda bs: [(b["index"], b["type"], b["name"], b["text"], b["thinking"], b["partial_json"]) for b in bs]
                    self.assertEqual(norm(char_blocks), norm(single_blocks))


class GatewayStreamingHttpTest(unittest.TestCase):
    """End-to-end loopback HTTP POST /v1/messages streaming tests through GatewayHandler."""

    def _start_servers(self, upstream_parts_ref):
        class _MockUpstreamHandler(gw.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "mock-model"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for part_event in (
                    _event("message_start", message={"id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": "mock-model", "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}),
                    _event("content_block_start", index=0, content_block={"type": "text", "text": ""}),
                    *(
                        _event("content_block_delta", index=0, delta={"type": "text_delta", "text": p})
                        for p in upstream_parts_ref["parts"]
                    ),
                    _event("content_block_stop", index=0),
                    _event("message_delta", delta={"stop_reason": "end_turn", "stop_sequence": None}, usage={"output_tokens": 1}),
                    _event("message_stop"),
                ):
                    self.wfile.write(part_event.encode("utf-8"))
                    self.wfile.flush()

        upstream_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
        upstream_thread = threading.Thread(target=upstream_srv.serve_forever, daemon=True)
        upstream_thread.start()
        upstream_url = f"http://127.0.0.1:{upstream_srv.server_address[1]}"

        saved = (gw.UPSTREAM_BASE, gw.GATEWAY_HOST, gw.GATEWAY_API_KEY)
        gw.UPSTREAM_BASE = upstream_url
        gw.GATEWAY_HOST = "127.0.0.1"
        gw.GATEWAY_API_KEY = ""

        gw_srv = ThreadingHTTPServer(("127.0.0.1", 0), gw.GatewayHandler)
        gw_thread = threading.Thread(target=gw_srv.serve_forever, daemon=True)
        gw_thread.start()

        def _cleanup():
            gw_srv.shutdown()
            gw_srv.server_close()
            upstream_srv.shutdown()
            upstream_srv.server_close()
            gw.UPSTREAM_BASE, gw.GATEWAY_HOST, gw.GATEWAY_API_KEY = saved

        self.addCleanup(_cleanup)
        return gw_srv.server_address[1]

    def _post_stream(self, port, parts, upstream_parts_ref, *, tools=None, init_think="no"):
        upstream_parts_ref["parts"] = parts
        payload = {
            "model": "mock-model",
            "stream": True,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "hi"}],
        }
        if tools is not None:
            payload["tools"] = tools
        body = json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request(
                "POST",
                "/v1/messages",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Direct": "1",
                    "X-Session-ID": f"test-{init_think}-{time.monotonic_ns()}",
                    "X-Init-Think": init_think,
                },
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200, raw)
            events = _events(raw)
            blocks = _assert_valid_sse_blocks(self, events)
            return events, blocks
        finally:
            conn.close()

    def test_loopback_http_streaming_split_tags(self):
        upstream_parts_ref = {"parts": []}
        port = self._start_servers(upstream_parts_ref)
        bash_tools = [{
            "name": "Bash",
            "description": "Run command",
            "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}},
        }]

        # 1. Split <think> in default mode="no" rescues the answer instead of dropping it.
        events, blocks = self._post_stream(port, ["<", "think>The answer is 42.</think>"], upstream_parts_ref)
        self.assertEqual([(b["index"], b["type"], b["text"]) for b in blocks], [(0, "text", "The answer is 42.")])

        # 2. Split <tool_call> emits only tool_use at index 0 with no empty text block.
        tc_payload = TOOL_OPEN + '{"name": "Bash", "arguments": {"command": "ls"}}' + TOOL_CLOSE
        events, blocks = self._post_stream(port, [tc_payload[:5], tc_payload[5:]], upstream_parts_ref, tools=bash_tools)
        self.assertEqual([(b["index"], b["type"], b["name"]) for b in blocks], [(0, "tool_use", "Bash")])
        self.assertEqual(json.loads(blocks[0]["partial_json"]), {"command": "ls"})
        md = next(e for e in events if e["type"] == "message_delta")
        self.assertEqual(md["delta"]["stop_reason"], "tool_use")

        # 3. 1-char split DSML tool call emits only tool_use at index 0 with no empty text block.
        dsml_payload = SplitTagNormalizationTest.DSML_BASH_FULL
        events, blocks = self._post_stream(port, list(dsml_payload), upstream_parts_ref, tools=bash_tools)
        self.assertEqual([(b["index"], b["type"], b["name"]) for b in blocks], [(0, "tool_use", "Bash")])
        self.assertEqual(json.loads(blocks[0]["partial_json"]), {"command": "ls"})
        md = next(e for e in events if e["type"] == "message_delta")
        self.assertEqual(md["delta"]["stop_reason"], "tool_use")

        # 4. Split stray </tool_call> strips cleanly.
        _, blocks = self._post_stream(port, ["</", "tool_call>Hello"], upstream_parts_ref, tools=bash_tools)
        self.assertEqual([(b["index"], b["type"], b["text"]) for b in blocks], [(0, "text", "Hello")])

        # 5. Literal "<th" at EOF flushes cleanly as text.
        _, blocks = self._post_stream(port, ["<", "th"], upstream_parts_ref)
        self.assertEqual([(b["index"], b["type"], b["text"]) for b in blocks], [(0, "text", "<th")])

        # 6. Tool-less request (tools omitted -> schemas={}) refuses tool_call injection even when split.
        events, blocks = self._post_stream(port, [tc_payload[:5], tc_payload[5:]], upstream_parts_ref, tools=None)
        self.assertEqual([(b["index"], b["type"], b["text"]) for b in blocks], [(0, "text", tc_payload)])
        md = next(e for e in events if e["type"] == "message_delta")
        self.assertEqual(md["delta"]["stop_reason"], "end_turn")


if __name__ == "__main__":
    unittest.main()
