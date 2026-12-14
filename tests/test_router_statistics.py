import asyncio
import os
import tempfile
import unittest

import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from llm_proxy.route_manager import RouteManager
from llm_proxy.router import create_api_app, create_control_app
from llm_proxy.statistics import StatisticsStore
from llm_proxy.stt_protocol import decode_initial_prompt


class FakeAuth:
    def require_client(self, request):
        return "client-a"

    def require_control(self, request):
        return "web:admin"


class DenyControlAuth(FakeAuth):
    def require_control(self, request):
        raise web.HTTPUnauthorized(text='{"error":"login required"}', content_type="application/json")


class FakeSlotManager:
    def __init__(self):
        self._slots = {}

    def init_model(self, name, slots):
        self._slots[name] = {index: None for index in range(slots)}

    async def acquire(self, model, session, port):
        return None

    async def release(self, model, slot):
        return None


class TrackingSlotManager(FakeSlotManager):
    def __init__(self):
        super().__init__()
        self.finalized = []

    async def acquire(self, model, session, port):
        return 0

    async def finalize_request(self, model, port, slot, *, success):
        self.finalized.append((model, port, slot, success))


class FakeRuntimeManager:
    def __init__(self, ports=None):
        self.ports = ports or {}
        self.config = {}

    def available_models(self):
        return [name for name in self.ports if name == "model"]

    def is_running(self, name):
        return name in self.ports

    def on_demand(self, name):
        return False

    def get_port(self, name):
        return self.ports.get(name)

    def get_slots(self, name):
        return 1

    def runtimes_by_kind(self, kind):
        expected = {"stt": "stt-main", "tts": "tts-main"}.get(kind)
        return [expected] if expected in self.ports else []


class RouterStatisticsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = {
            "state_dir": self.tmp.name,
            "statistics": {"enabled": True, "include_host": False},
        }
        self.store = StatisticsStore(self.config)
        await self.store.start()
        self.clients = []

    async def asyncTearDown(self):
        for client in reversed(self.clients):
            await client.close()
        await self.store.stop()
        self.tmp.cleanup()

    async def start_app(self, app):
        client = TestClient(TestServer(app))
        await client.start_server()
        self.clients.append(client)
        return client

    async def backend(self, routes):
        app = web.Application()
        for method, path, handler in routes:
            app.router.add_route(method, path, handler)
        return await self.start_app(app)

    async def proxy(self, rm, routes=None, sm=None):
        app = create_api_app(
            rm,
            sm or FakeSlotManager(),
            FakeAuth(),
            route_manager=routes,
        )
        app["statistics"] = self.store
        app["config"] = self.config
        return await self.start_app(app)

    async def control(self, rm=None):
        app = create_control_app(rm or FakeRuntimeManager(), FakeSlotManager(), FakeAuth())
        app["statistics"] = self.store
        app["config"] = self.config
        return await self.start_app(app)

    async def test_local_chat_records_client_request_and_attempt(self):
        async def chat(request):
            payload = await request.json()
            return web.json_response({
                "model": payload["model"],
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            })

        backend = await self.backend([("POST", "/v1/chat/completions", chat)])
        proxy = await self.proxy(FakeRuntimeManager({"model": backend.server.port}))
        raw = b'{"model":"model","messages":[{"role":"user","content":"hello"}]}'

        response = await proxy.post(
            "/v1/chat/completions", data=raw, headers={"Content-Type": "application/json"}
        )
        self.assertEqual(response.status, 200)
        response_body = await response.read()
        await self.store.flush()

        request_row = self.store.fetch_requests()[0]
        attempt = self.store.fetch_attempts()[0]
        self.assertEqual(request_row["client"], "client-a")
        self.assertIsNone(request_row["host"])
        self.assertEqual(request_row["client_input_bytes"], len(raw))
        self.assertEqual(request_row["client_output_bytes"], len(response_body))
        self.assertEqual(request_row["attempt_count"], 1)
        self.assertEqual(request_row["total_tokens"], 3)
        self.assertEqual(request_row["usage_available"], 1)
        self.assertEqual(attempt["runtime"], "model")
        self.assertEqual(attempt["outcome"], "success")

    async def test_local_stream_preserves_backend_http_error(self):
        error = {"error": {"message": "images are not supported", "type": "invalid_request_error"}}
        async def chat(request):
            return web.json_response(error, status=400)
        backend = await self.backend([("POST", "/v1/chat/completions", chat)])
        slots = TrackingSlotManager()
        proxy = await self.proxy(FakeRuntimeManager({"model": backend.server.port}), sm=slots)
        response = await proxy.post("/v1/chat/completions", json={"model": "model", "stream": True})
        self.assertEqual(response.status, 400)
        self.assertEqual(response.content_type, "application/json")
        self.assertEqual(await response.json(), error)
        self.assertFalse(slots.finalized[-1][-1])
        await self.store.flush()
        self.assertEqual(self.store.fetch_requests()[0]["status"], 400)

    async def test_local_stream_timeout_before_headers_is_http_error(self):
        async def chat(request):
            await asyncio.sleep(.1)
            return web.json_response({})
        backend = await self.backend([("POST", "/v1/chat/completions", chat)])
        self.config["inference"] = {"request_timeout_seconds": .01}
        proxy = await self.proxy(FakeRuntimeManager({"model": backend.server.port}))
        response = await proxy.post("/v1/chat/completions", json={"model": "model", "stream": True})
        self.assertEqual(response.status, 502)
        self.assertEqual((await response.json())["error"]["code"], "upstream_timeout")

    async def test_streaming_chat_collects_fragmented_usage_and_ttft(self):
        async def chat(request):
            await request.json()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
            await response.write(b'data: {"choices":[],"usage":{"prompt_tokens":4,')
            await response.write(b'"completion_tokens":2,"total_tokens":6}}\n\ndata: [DONE]\n\n')
            await response.write_eof()
            return response

        backend = await self.backend([("POST", "/v1/chat/completions", chat)])
        proxy = await self.proxy(FakeRuntimeManager({"model": backend.server.port}))

        response = await proxy.post("/v1/chat/completions", json={"model": "model", "stream": True})
        streamed = await response.read()
        self.assertIn(b"[DONE]", streamed)
        await self.store.flush()

        row = self.store.fetch_requests()[0]
        self.assertEqual(row["total_tokens"], 6)
        self.assertEqual(row["usage_available"], 1)
        self.assertIsNotNone(row["ttft_ms"])
        self.assertEqual(row["client_output_bytes"], len(streamed))

    async def test_complete_local_stream_commits_slot(self):
        async def chat(request):
            await request.json()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
            await response.write(b"data: [DO")
            await response.write(b"NE]\n\n")
            await response.write_eof()
            return response

        backend = await self.backend([("POST", "/v1/chat/completions", chat)])
        sm = TrackingSlotManager()
        proxy = await self.proxy(FakeRuntimeManager({"model": backend.server.port}), sm=sm)

        response = await proxy.post(
            "/v1/chat/completions",
            json={"model": "model", "stream": True, "session_id": "session-a"},
        )
        await response.read()

        self.assertEqual(sm.finalized, [("model", backend.server.port, 0, True)])

    async def test_incomplete_local_stream_rolls_back_slot(self):
        async def chat(request):
            await request.json()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
            await response.write_eof()
            return response

        backend = await self.backend([("POST", "/v1/chat/completions", chat)])
        sm = TrackingSlotManager()
        proxy = await self.proxy(FakeRuntimeManager({"model": backend.server.port}), sm=sm)

        response = await proxy.post(
            "/v1/chat/completions",
            json={"model": "model", "stream": True, "session_id": "session-a"},
        )
        await response.read()

        self.assertEqual(sm.finalized, [("model", backend.server.port, 0, False)])

    async def test_active_stream_can_outlive_inference_inactivity_timeout(self):
        async def chat(request):
            await request.json()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await asyncio.sleep(0.08)
            for index in range(4):
                await response.write(
                    f'data: {{"choices":[{{"delta":{{"content":"{index}"}}}}]}}\n\n'.encode()
                )
                await asyncio.sleep(0.03)
            await response.write(b'data: {"choices":[{"finish_reason":"stop"}]}\n\n')
            await response.write(b"data: [DONE]\n\n")
            return response

        backend = await self.backend([("POST", "/v1/chat/completions", chat)])
        self.config["inference"] = {"request_timeout_seconds": 0.1}
        proxy = await self.proxy(FakeRuntimeManager({"model": backend.server.port}))

        response = await proxy.post(
            "/v1/chat/completions",
            json={"model": "model", "stream": True},
        )
        payload = await response.text()

        self.assertEqual(response.status, 200)
        self.assertIn("data: [DONE]", payload)
        self.assertNotIn("upstream_timeout", payload)

    async def test_stream_timeout_has_machine_readable_error(self):
        async def chat(request):
            await request.json()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await asyncio.sleep(0.08)
            return response

        backend = await self.backend([("POST", "/v1/chat/completions", chat)])
        self.config["inference"] = {"request_timeout_seconds": 0.03}
        proxy = await self.proxy(FakeRuntimeManager({"model": backend.server.port}))

        response = await proxy.post(
            "/v1/chat/completions",
            json={"model": "model", "stream": True},
        )
        payload = await response.text()

        self.assertEqual(response.status, 200)
        self.assertIn('"type": "upstream_timeout"', payload)
        self.assertIn('"code": "upstream_timeout"', payload)
        self.assertIn("0.03 seconds without data", payload)

    async def test_control_updates_inference_timeout_live_and_persists_it(self):
        config_path = os.path.join(self.tmp.name, "config.yaml")
        self.config["_config_path"] = config_path
        control = await self.control()

        initial = await control.get("/v1/control/inference")
        self.assertEqual((await initial.json())["request_timeout_seconds"], 300)

        updated = await control.post(
            "/v1/control/inference",
            json={"request_timeout_seconds": 900},
        )
        payload = await updated.json()

        self.assertEqual(updated.status, 200)
        self.assertFalse(payload["restart_needed"])
        self.assertEqual(self.config["inference"]["request_timeout_seconds"], 900)
        with open(config_path, "r", encoding="utf-8") as f:
            persisted = yaml.safe_load(f)
        self.assertEqual(persisted["inference"]["request_timeout_seconds"], 900)

        rejected = await control.post(
            "/v1/control/inference",
            json={"request_timeout_seconds": 0},
        )
        self.assertEqual(rejected.status, 400)

    async def test_routed_failover_is_one_request_with_two_attempts(self):
        async def fail(request):
            return web.json_response({"error": "unavailable"}, status=503)

        async def succeed(request):
            payload = await request.json()
            return web.json_response({"model": payload["model"], "choices": []})

        first = await self.backend([("POST", "/v1/chat/completions", fail)])
        second = await self.backend([("POST", "/v1/chat/completions", succeed)])
        route_config = {
            "routes": {
                "route-model": {
                    "kind": "llm",
                    "backends": [
                        {"url": str(first.make_url("/")).rstrip("/"), "model": "model-a"},
                        {"url": str(second.make_url("/")).rstrip("/"), "model": "model-b"},
                    ],
                }
            }
        }
        proxy = await self.proxy(FakeRuntimeManager(), RouteManager(route_config))

        response = await proxy.post("/v1/chat/completions", json={"model": "route-model"})
        self.assertEqual(response.status, 200)
        await response.read()
        await self.store.flush()

        request_row = self.store.fetch_requests()[0]
        attempts = self.store.fetch_attempts()
        self.assertEqual(request_row["attempt_count"], 2)
        self.assertEqual(request_row["route"], "route-model")
        self.assertEqual([row["status"] for row in attempts], [503, 200])
        self.assertEqual([row["route_reason"] for row in attempts], ["least-loaded-no-session", "failover"])
        self.assertEqual(request_row["upstream_input_bytes"], sum(row["input_bytes"] for row in attempts))

    async def test_all_routed_backends_failed_finishes_one_request(self):
        async def fail(request):
            return web.json_response({"error": "unavailable"}, status=503)

        first = await self.backend([("POST", "/v1/chat/completions", fail)])
        second = await self.backend([("POST", "/v1/chat/completions", fail)])
        route_config = {"routes": {"route-model": {"kind": "llm", "backends": [
            {"url": str(first.make_url("/")).rstrip("/"), "model": "model-a"},
            {"url": str(second.make_url("/")).rstrip("/"), "model": "model-b"},
        ]}}}
        proxy = await self.proxy(FakeRuntimeManager(), RouteManager(route_config))

        response = await proxy.post("/v1/chat/completions", json={"model": "route-model"})
        self.assertEqual(response.status, 503)
        await response.read()
        await self.store.flush()

        rows = self.store.fetch_requests()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["attempt_count"], 2)
        self.assertEqual(rows[0]["error"], "all-backends-failed")
        self.assertEqual([row["status"] for row in self.store.fetch_attempts()], [503, 503])

    async def test_routed_stream_failure_after_output_does_not_fail_over(self):
        release = asyncio.Event()
        second_calls = []

        async def broken(request):
            await request.read()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
            await release.wait()
            request.transport.close()
            return response

        async def second(request):
            second_calls.append(True)
            return web.json_response({})

        first = await self.backend([("POST", "/v1/chat/completions", broken)])
        fallback = await self.backend([("POST", "/v1/chat/completions", second)])
        config = {"routes": {"r": {"kind": "llm", "backends": [
            {"url": str(first.make_url("/")).rstrip("/"), "model": "a"},
            {"url": str(fallback.make_url("/")).rstrip("/"), "model": "b"},
        ]}}}
        proxy = await self.proxy(FakeRuntimeManager(), RouteManager(config))
        response = await proxy.post("/v1/chat/completions", json={"model": "r", "stream": True})
        self.assertIn(b"partial", await response.content.readuntil(b"\n\n"))
        release.set()
        self.assertIn(b"upstream_error", await response.read())
        self.assertEqual(second_calls, [])
        await self.store.flush()
        self.assertEqual(self.store.fetch_requests()[0]["status"], 502)
        self.assertEqual(self.store.fetch_requests()[0]["attempt_count"], 1)

    async def test_routed_client_disconnect_does_not_mark_backend_unhealthy(self):
        release = asyncio.Event()

        async def chat(request):
            await request.read()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n')
            await release.wait()
            await response.write(b'data: {"choices":[{"delta":{"content":"second"}}]}\n\n')
            return response

        backend = await self.backend([("POST", "/v1/chat/completions", chat)])
        url = str(backend.make_url("/")).rstrip("/")
        routes = RouteManager({"routes": {"r": {"kind": "llm", "backends": [
            {"url": url, "model": "a"},
        ]}}})
        proxy = await self.proxy(FakeRuntimeManager(), routes)
        response = await proxy.post("/v1/chat/completions", json={"model": "r", "stream": True})
        await response.content.readuntil(b"\n\n")
        response.close()
        # Let the server observe the FIN before it writes the next chunk.
        await asyncio.sleep(0.05)
        release.set()
        for _ in range(100):
            await self.store.flush()
            rows = self.store.fetch_requests()
            if rows:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(rows[0]["status"], 499)
        self.assertNotEqual(rows[0]["error"], "all-backends-failed")
        self.assertEqual(rows[0]["attempt_count"], 1)
        self.assertEqual(routes.get_route("r").failover_candidates()[0]["url"], url)
        self.assertIsNot(routes.get_route("r")._healthy[url], False)

    async def test_local_stt_counts_uploaded_and_returned_payload(self):
        async def stt(request):
            incoming = await request.read()
            self.assertEqual(incoming, b"audio-bytes")
            return web.json_response({"text": "hello"})

        backend = await self.backend([("POST", "/stt", stt)])
        proxy = await self.proxy(FakeRuntimeManager({"stt-main": backend.server.port}))

        response = await proxy.post("/stt", data=b"audio-bytes", headers={"Content-Type": "audio/wav"})
        response_body = await response.read()
        self.assertEqual(response.status, 200)
        await self.store.flush()

        row = self.store.fetch_requests()[0]
        self.assertEqual(row["kind"], "stt")
        self.assertEqual(row["client_input_bytes"], len(b"audio-bytes"))
        self.assertEqual(row["client_output_bytes"], len(response_body))

    async def test_local_stt_forwards_unicode_prompt_to_runtime(self):
        received_prompts = []

        async def stt(request):
            received_prompts.append(decode_initial_prompt(request.headers))
            return web.json_response({"text": "hello"})

        backend = await self.backend([("POST", "/stt", stt)])
        proxy = await self.proxy(FakeRuntimeManager({"stt-main": backend.server.port}))

        response = await proxy.post(
            "/stt",
            data=b"audio-bytes",
            headers={
                "Content-Type": "application/octet-stream",
                "X-Initial-Prompt-Encoded":
                    "v1:0JDQstCw0LvQvtC9IOKAlCDQs9C+0LvQvtGB0L7QstC+0Lkg0LDRgdGB0LjRgdGC0LXQvdGC",
            },
        )

        self.assertEqual(response.status, 200)
        self.assertEqual(received_prompts, ["Авалон — голосовой ассистент"])

    async def test_named_stt_route_is_selected_by_runtime_header(self):
        received = []

        async def stt(request):
            received.append(await request.read())
            return web.json_response({"text": "routed"})

        backend = await self.backend([("POST", "/stt", stt)])
        config = {"routes": {"stt-gigaam": {"kind": "stt", "backends": [
            {"url": str(backend.make_url("/")).rstrip("/")},
        ]}}}
        proxy = await self.proxy(FakeRuntimeManager(), RouteManager(config))

        response = await proxy.post(
            "/stt",
            data=b"float32-audio",
            headers={"X-STT-Runtime": "stt-gigaam"},
        )

        self.assertEqual(response.status, 200)
        self.assertEqual((await response.json())["text"], "routed")
        self.assertEqual(received, [b"float32-audio"])

    async def test_named_stt_route_health_is_forwarded(self):
        async def health(request):
            return web.json_response({"status": "ok", "worker": "remote"})

        backend = await self.backend([("GET", "/health", health)])
        config = {"routes": {"stt-gigaam": {"kind": "stt", "backends": [
            {"url": str(backend.make_url("/")).rstrip("/")},
        ]}}}
        proxy = await self.proxy(FakeRuntimeManager(), RouteManager(config))

        response = await proxy.get(
            "/stt/health",
            headers={"X-STT-Runtime": "stt-gigaam"},
        )
        body = await response.json()

        self.assertEqual(response.status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["worker"], "remote")
        self.assertEqual(body["runtime"], "stt-gigaam")
        self.assertEqual(body["route"], "stt-gigaam")
        self.assertTrue(body["loaded"])

    async def test_local_tts_counts_streamed_audio(self):
        async def tts(request):
            await request.json()
            response = web.StreamResponse(headers={"Content-Type": "audio/wav"})
            await response.prepare(request)
            await response.write(b"audio-")
            await response.write(b"result")
            await response.write_eof()
            return response

        backend = await self.backend([("POST", "/tts/generate", tts)])
        proxy = await self.proxy(FakeRuntimeManager({"tts-main": backend.server.port}))
        raw = b'{"voice":"tts-main","input":"hello"}'

        response = await proxy.post(
            "/v1/audio/speech", data=raw, headers={"Content-Type": "application/json"}
        )
        audio = await response.read()
        self.assertEqual(audio, b"audio-result")
        await self.store.flush()

        row = self.store.fetch_requests()[0]
        self.assertEqual(row["kind"], "tts")
        self.assertEqual(row["client_input_bytes"], len(raw))
        self.assertEqual(row["client_output_bytes"], len(audio))
        self.assertIsNotNone(row["ttft_ms"])

    async def test_control_statistics_aggregates_requests_and_attempts(self):
        now = __import__("time").time()
        request = {
            "request_id": "aggregate-1", "started_at": now - 10, "completed_at": now - 9,
            "duration_ms": 1000, "kind": "chat", "client": "client-a",
            "resolved_model": "model", "route": "route", "status": 200,
            "outcome": "success", "client_input_bytes": 10, "client_output_bytes": 20,
            "upstream_input_bytes": 11, "upstream_output_bytes": 21,
            "completion_tokens": 5, "total_tokens": 8, "usage_available": True,
            "ttft_ms": 500, "attempt_count": 2,
        }
        attempt_base = {
            "request_id": "aggregate-1", "started_at": now - 10, "completed_at": now - 9,
            "duration_ms": 500, "kind": "chat", "model": "model", "route": "route",
            "input_bytes": 11, "output_bytes": 10,
        }
        self.store.record_request(request)
        self.store.record_attempt(dict(attempt_base, attempt_no=1, backend="one", status=503,
                                       outcome="error", route_reason="least-loaded"))
        self.store.record_attempt(dict(attempt_base, attempt_no=2, backend="two", status=200,
                                       outcome="success", route_reason="failover"))
        control = await self.control()

        response = await control.get("/v1/control/statistics?period=1h")
        payload = await response.json()

        self.assertEqual(response.status, 200)
        self.assertEqual(len(payload["series"]), 12)
        self.assertEqual(payload["series"][-1]["requests"], 1)
        self.assertEqual(payload["summary"]["requests"], 1)
        self.assertEqual(payload["summary"]["attempts"], 2)
        self.assertEqual(payload["summary"]["failovers"], 1)
        self.assertEqual(payload["summary"]["total_tokens"], 8)
        self.assertEqual(payload["summary"]["tokens_per_second"], 10.0)
        self.assertEqual(len(payload["breakdown"]["backend"]), 2)

        history = await (await control.get("/v1/control/statistics/requests?result=success")).json()
        self.assertEqual(history["total"], 1)
        self.assertEqual(history["error_groups"], [])
        row = history["requests"][0]
        self.assertEqual([a["status"] for a in row["attempts"]], [503, 200])
        self.assertNotIn("host", row)

    async def test_journal_groups_legacy_and_new_unknown_models(self):
        proxy = await self.proxy(FakeRuntimeManager())
        response = await proxy.post("/v1/chat/completions", json={
            "model": "missing", "messages": [{"role": "user", "content": "private text"}],
        })
        self.assertEqual(response.status, 404)
        await self.store.flush()
        rejected = self.store.fetch_requests()[0]
        self.assertEqual(rejected["error"], "unknown-model")
        self.store.record_request(dict(rejected, request_id="legacy", error="rejected",
                                       started_at=rejected["started_at"] - 1, duration_ms=9000))
        self.store.record_request(dict(rejected, request_id="other", client="other", status=503,
                                       error="runtime-not-loaded"))
        self.store.record_request(dict(rejected, request_id="old",
                                       started_at=rejected["started_at"] - 7200))
        control = await self.control()
        overview = await (await control.get("/v1/control/statistics?period=1h")).json()
        self.assertEqual(overview["breakdown"]["model"][0]["name"], "missing")
        self.store.record_request(dict(rejected, request_id="late"))
        params = dict(period="1h", snapshot=overview["snapshot"], until=overview["range"]["to"],
                      result="errors", client="client-a", kind="chat", model="missing", limit=1)
        path = "/v1/control/statistics/requests"
        data = await (await control.get(path, params=params)).json()
        self.assertEqual(data["total"], 2)
        self.assertEqual(len(data["requests"]), 1)
        self.assertEqual(data["requests"][0]["request_id"], rejected["request_id"])
        self.assertEqual(data["requests"][0]["attempts"], [])
        self.assertNotIn("private text", str(data))
        self.assertEqual(len(data["error_groups"]), 1)
        group = data["error_groups"][0]
        self.assertEqual((group["status"], group["reason"], group["count"]), (404, "unknown-model", 2))
        for page in ({"offset": 1}, {"order": "slow"}):
            filtered = dict(params, status=404, reason="unknown-model", **page)
            data = await (await control.get(path, params=filtered)).json()
            self.assertEqual(data["requests"][0]["request_id"], "legacy")
            self.assertEqual(data["requests"][0]["reason"], "unknown-model")

    async def test_journal_validates_parameters(self):
        control = await self.control()
        for query in ("limit=101", "limit=0", "offset=-1", "until=nan", "snapshot=-1",
                      "status=bad", "order=bad", "result=bad", "period=year"):
            response = await control.get("/v1/control/statistics/requests?" + query)
            self.assertEqual(response.status, 400, query)

    async def test_control_statistics_validates_period_and_can_clear(self):
        control = await self.control()

        invalid = await control.get("/v1/control/statistics?period=year")
        self.assertEqual(invalid.status, 400)
        cleared = await control.delete("/v1/control/statistics")
        self.assertEqual(cleared.status, 200)
        self.assertEqual((await cleared.json())["deleted"], {"requests": 0, "attempts": 0})

    async def test_control_statistics_requires_control_auth(self):
        app = create_control_app(FakeRuntimeManager(), FakeSlotManager(), DenyControlAuth())
        app["statistics"] = self.store
        app["config"] = self.config
        control = await self.start_app(app)

        response = await control.get("/v1/control/statistics")

        self.assertEqual(response.status, 401)
        response = await control.get("/v1/control/statistics/requests")
        self.assertEqual(response.status, 401)


if __name__ == "__main__":
    unittest.main()
