from __future__ import annotations

from dataclasses import replace
from copy import deepcopy
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from leanstral_harness.live import MAX_TOOL_ROUNDS, run_live, run_lean_code
from leanstral_harness.compiler import CompilationResult
from leanstral_harness.diagnostics import Diagnostic, classify_diagnostic
from leanstral_harness.extraction import extract_response
from leanstral_harness.router import route_candidate
from leanstral_harness.structural import StructuralResult, check_structure
from leanstral_harness.tasks import Task
from leanstral_harness.transport import (
    ChatResult,
    EndpointConfig,
    HttpTransport,
    TransportError,
    USER_AGENT,
    load_endpoint_config,
    wait_for_models,
)


REPO = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).with_name("fixtures") / "application_type_mismatch.txt"
THEOREM = "theorem smoke (n : Nat) : n + 0 = n := by omega"


def make_tool_call(call_id="call_1", code="example : True := by trivial"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "lean_run_code", "arguments": json.dumps({"code": code})},
    }


class FakeResponse:
    def __init__(self, body: dict):
        self.body = json.dumps(body).encode()
        self.status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


class FakeTransport:
    def __init__(self, responses=(), models=()):
        self.responses = list(responses)
        self.models_results = list(models) or [{"data": [{"id": "leanstral"}]}]
        self.models_calls = 0
        self.chat_calls = []

    def models(self):
        self.models_calls += 1
        value = self.models_results.pop(0) if self.models_results else {"data": []}
        if isinstance(value, Exception):
            raise value
        return value

    def chat(
        self, messages: list[dict[str, Any]], *, model: str, max_tokens: int,
        temperature: float = 1.0, reasoning_effort: str = "high",
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatResult:
        self.chat_calls.append({
            "messages": deepcopy(messages), "model": model, "max_tokens": max_tokens,
            "temperature": temperature, "reasoning_effort": reasoning_effort,
            "tools": deepcopy(tools),
        })
        value = self.responses.pop(0) if self.responses else TransportError("no fake response available")
        if isinstance(value, Exception):
            raise value
        if isinstance(value, dict):
            return ChatResult(
                messages=deepcopy(messages), content=value.get("content", ""), model=model,
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                finish_reason="tool_calls" if value.get("tool_calls") else "stop",
                latency_seconds=0.125,
                tool_calls=deepcopy(value.get("tool_calls", [])),
            )
        return ChatResult(
            messages=deepcopy(messages), content=value, model=model,
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            finish_reason="stop", latency_seconds=0.125,
        )


class LiveTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = REPO / ".tmp"
        scratch.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="leanstral-live-test-", dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "attempts"
        self.task = Task(
            task_id="smoke", intended_theorem=THEOREM, initial_prompt="Prove the smoke theorem.",
            retry_budget=2, response_budget=3, project_root=self.root,
        )

    def lean(self, source: str) -> str:
        return f"```lean\n{source}\n```"

    def records(self):
        return [json.loads(path.read_text()) for path in sorted(self.output.glob("*.json")) if path.name != "run.json"]

    def compiler_success(self, command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "", "")

    def test_readiness_is_model_based_not_running_pod_state(self) -> None:
        state = self.root / "state"
        state.mkdir()
        (state / "leanstral-pod-state.json").write_text(json.dumps({"desiredStatus": "RUNNING", "proxyUrl": "https://unit.invalid"}))
        (state / "leanstral-vllm-key").write_text("not-used")
        transport = FakeTransport(models=[{"data": []}, TransportError("not ready"), {"data": [{"id": "ready"}]}])
        sleeps = []
        ticks = iter((0.0, 1.0, 2.0, 3.0))
        result = wait_for_models(transport, max_probes=3, interval=7, sleep=sleeps.append, clock=lambda: next(ticks))
        self.assertTrue(result.ready)
        self.assertEqual((result.probes, result.waits), (3, 2))
        self.assertEqual(sleeps, [7, 7])

    def test_not_ready_stops_without_chat_or_lifecycle_calls(self) -> None:
        transport = FakeTransport(models=[{"data": []}])
        with patch("subprocess.run", side_effect=AssertionError("lifecycle/subprocess call")) as run:
            result = run_live(self.task, transport, self.output, readiness_max_probes=2, sleep=lambda _: None)
        self.assertEqual(result.state, "waiting")
        self.assertEqual(result.readiness["probes"], 2)
        self.assertEqual(transport.chat_calls, [])
        self.assertEqual(result.attempts, [])
        run.assert_not_called()
        self.assertIn("waiting", (self.output / "run.json").read_text())

    def test_success_requires_semantic_review_and_reuses_endpoint_configuration(self) -> None:
        transport = FakeTransport([self.lean(THEOREM)])
        result = run_live(self.task, transport, self.output, compiler_runner=self.compiler_success)
        self.assertEqual(result.state, "semantic_review_pending")
        self.assertEqual(len(transport.chat_calls), 1)
        self.assertEqual(transport.models_calls, 1)
        record = self.records()[0]
        self.assertEqual(record["router"]["action"], "accept_semantic_review_pending")
        self.assertEqual(record["semantic_review"]["status"], "required")
        self.assertNotEqual(record["final_disposition"], "proved")
        self.assertEqual(record["model_latency_seconds"], 0.125)
        self.assertEqual(record["finish_reason"], "stop")
        self.assertEqual(record["prompt_messages"], transport.chat_calls[0]["messages"])

    def test_multiline_application_mismatch_is_verbatim_in_targeted_retry(self) -> None:
        diagnostic = FIXTURE.read_text()
        transport = FakeTransport([self.lean(THEOREM), self.lean(THEOREM)])

        calls = 0

        def compiler(command, **kwargs):
            nonlocal calls
            calls += 1
            if calls > 1:
                return self.compiler_success(command, **kwargs)
            text = diagnostic
            return subprocess.CompletedProcess(command, 1, stdout=text, stderr="")

        result = run_live(self.task, transport, self.output, compiler_runner=compiler)
        self.assertEqual(result.state, "semantic_review_pending")
        retry = transport.chat_calls[1]["messages"][0]["content"]
        self.assertIn(THEOREM, retry)
        self.assertIn(THEOREM, retry)
        self.assertIn(diagnostic, retry)
        self.assertIn("has type\n  Nat\nbut is expected to have type\n  List Nat", retry)
        self.assertIn("Instruction:", retry)
        records = self.records()
        self.assertEqual(records[0]["parent_id"], None)
        self.assertEqual(records[1]["parent_id"], records[0]["attempt_id"])
        self.assertEqual(records[1]["retry_number"], 1)
        self.assertTrue(records[0]["router"]["diagnostic_sent_in_later_request"])
        self.assertEqual(records[0]["router"]["sent_in_attempt_id"], records[1]["attempt_id"])
        self.assertNotIn("diagnostic_sent_in_later_request", records[1]["router"])

    def test_repeated_fingerprint_keeps_cycling_until_budget(self) -> None:
        transport = FakeTransport([self.lean(THEOREM), self.lean(THEOREM), self.lean(THEOREM)])

        calls = 0

        def compiler(command, **kwargs):
            nonlocal calls
            calls += 1
            path = Path(command[-1])
            line = 3 if calls == 1 else 9
            text = f"{path}:{line}:2: error: unknown identifier 'Missing.name'\n"
            return subprocess.CompletedProcess(command, 1, stdout=text, stderr="")

        result = run_live(self.task, transport, self.output, compiler_runner=compiler)
        self.assertEqual(result.state, "proof_design_review_required")
        self.assertEqual(len(transport.chat_calls), 3, json.dumps(self.records()))
        records = self.records()
        self.assertEqual(records[1]["router"]["classification"], "repeated_diagnostic")
        self.assertEqual(records[1]["router"]["action"], "targeted_leanstral_retry")
        self.assertEqual(records[1]["repeated_diagnostic_count"], 2)
        self.assertEqual(records[2]["router"]["action"], "stop")
        self.assertIn("retry budget exhausted", records[2]["router"]["reason"])
        self.assertEqual(records[0]["router"]["diagnostic_fingerprints"], records[1]["router"]["diagnostic_fingerprints"])

    def test_compiling_sorry_is_structurally_rejected_without_compilation(self) -> None:
        transport = FakeTransport([self.lean("theorem smoke : True := by sorry")])

        def must_not_compile(command, **kwargs):
            raise AssertionError("forbidden candidate reached compiler")

        result = run_live(self.task, transport, self.output, compiler_runner=must_not_compile)
        record = self.records()[0]
        self.assertEqual(record["router"]["classification"], "forbidden_construct")
        self.assertFalse(record["structural_checks"]["accepted"])
        self.assertIsNone(record["compiler"])
        self.assertNotEqual(result.state, "semantic_review_pending")

    def test_added_premise_is_semantically_rejected_despite_compilation(self) -> None:
        changed = "theorem smoke (n : Nat) (extra : True) : n + 0 = n := by omega"
        transport = FakeTransport([self.lean(changed)])
        result = run_live(self.task, transport, self.output, compiler_runner=self.compiler_success)
        record = self.records()[0]
        self.assertEqual(record["router"]["classification"], "semantic_drift")
        self.assertTrue(record["statement_fidelity"]["added_premises"])
        self.assertEqual(result.state, "semantic_drift_rejected")

    def test_unknown_fidelity_is_not_proved(self) -> None:
        transport = FakeTransport([self.lean("example : True := by trivial")])
        result = run_live(self.task, transport, self.output, compiler_runner=self.compiler_success)
        record = self.records()[0]
        self.assertEqual(record["statement_fidelity"]["status"], "unknown")
        self.assertEqual(record["semantic_review"]["status"], "required")
        self.assertEqual(result.state, "semantic_review_pending")
        self.assertNotIn("proved", record["final_disposition"])

    def test_secrets_never_appear_in_records_markdown_or_errors(self) -> None:
        proxy = "https://secret-proxy.example.invalid"
        key = "sk-secret-unit-key"
        config = EndpointConfig(proxy, key)
        self.assertNotIn(proxy, repr(config))
        self.assertNotIn(key, repr(config))
        def opener(request, timeout):
            if request.full_url.endswith("/v1/models"):
                return FakeResponse({"data": [{"id": "leanstral"}]})
            return FakeResponse({
                "model": "leanstral",
                "choices": [{"message": {"content": self.lean(THEOREM)}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 15},
            })

        transport = HttpTransport(config, opener=opener)
        run_live(self.task, transport, self.output, compiler_runner=self.compiler_success)
        persisted = "\n".join(path.read_text() for path in self.output.iterdir() if path.is_file())
        self.assertNotIn(proxy, persisted)
        self.assertNotIn(key, persisted)
        with self.assertRaises(TransportError) as caught:
            HttpTransport(config, opener=lambda *args, **kwargs: (_ for _ in ()).throw(URLError(f"{proxy} {key}"))).models()
        self.assertNotIn(proxy, str(caught.exception))
        self.assertNotIn(key, str(caught.exception))

    def test_endpoint_unavailable_is_explicit_stop(self) -> None:
        transport = FakeTransport([TransportError("secret failure")])
        result = run_live(self.task, transport, self.output)
        self.assertEqual(result.state, "endpoint_unavailable")
        record = self.records()[0]
        self.assertEqual(record["raw_response"], "")
        self.assertEqual(record["router"]["classification"], "endpoint_unavailable")
        self.assertNotIn("secret failure", json.dumps(record))

    def test_retry_and_response_budgets_are_enforced(self) -> None:
        transport = FakeTransport([self.lean("sorry")] * 3)
        result = run_live(replace(self.task, retry_budget=0), transport, self.output, compiler_runner=self.compiler_success)
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(result.attempts[0].router["action"], "stop")
        self.assertIn("retry budget exhausted", result.attempts[0].router["reason"])
        def compiler_failure(command, **kwargs):
            return subprocess.CompletedProcess(command, 1, stdout=FIXTURE.read_text(), stderr="")

        transport = FakeTransport([self.lean(THEOREM)] * 2)
        result = run_live(replace(self.task, response_budget=1), transport, self.root / "response-budget", compiler_runner=compiler_failure)
        self.assertEqual(len(result.attempts), 1)
        self.assertIn("response budget exhausted", result.attempts[0].router["reason"])

    def test_multiple_blocks_are_not_concatenated(self) -> None:
        transport = FakeTransport([self.lean(THEOREM) + "\n" + self.lean(THEOREM)])
        result = run_live(self.task, transport, self.output, compiler_runner=self.compiler_success)
        record = self.records()[0]
        self.assertEqual(len(record["extracted_lean_blocks"]), 2)
        self.assertEqual(record["router"]["classification"], "malformed_extraction")
        self.assertIsNone(record["compiler"])
        self.assertNotEqual(result.state, "semantic_review_pending")

    def test_explicit_candidate_index_selects_one_block(self) -> None:
        response = self.lean("bad") + "\n" + self.lean(THEOREM)
        transport = FakeTransport([response])
        result = run_live(self.task, transport, self.output, compiler_runner=self.compiler_success, candidate_index=1)
        record = self.records()[0]
        self.assertEqual(record["candidate_index"], 1)
        self.assertEqual(result.state, "semantic_review_pending", json.dumps(self.records()))

    def test_transport_posts_exact_messages_and_records_usage(self) -> None:
        requests = []

        def opener(request, timeout):
            requests.append((request, timeout))
            return FakeResponse({
                "model": "leanstral-test",
                "choices": [{"message": {"content": "exact response"}, "finish_reason": "length"}],
                "usage": {"total_tokens": 9},
            })

        ticks = iter((1.0, 1.5))
        transport = HttpTransport(EndpointConfig("https://unit.invalid", "key"), opener=opener, clock=lambda: next(ticks))
        messages = [{"role": "user", "content": "fixed"}]
        result = transport.chat(messages, model="model", max_tokens=123)
        payload = json.loads(requests[0][0].data)
        self.assertEqual(requests[0][0].get_header("User-agent"), USER_AGENT)
        self.assertEqual(payload["messages"], messages)
        self.assertEqual(payload["model"], "model")
        self.assertEqual(payload["max_tokens"], 123)
        self.assertEqual(result.messages, messages)
        self.assertEqual(result.content, "exact response")
        self.assertEqual(result.usage, {"total_tokens": 9})
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.latency_seconds, 0.5)

    def test_http_opener_uses_urllib_timeout_keyword(self) -> None:
        observed = {}

        def opener(request, data=None, timeout=None):
            observed.update(data=data, timeout=timeout, user_agent=request.get_header("User-agent"))
            return FakeResponse({"data": [{"id": "leanstral"}]})

        transport = HttpTransport(EndpointConfig("https://unit.invalid", "key"), opener=opener, timeout=17)
        transport.models()
        self.assertIsNone(observed["data"])
        self.assertEqual(observed["timeout"], 17)
        self.assertEqual(observed["user_agent"], USER_AGENT)


class RoutingTests(unittest.TestCase):
    def decision(self, message=None, *, response=None, finish_reason="stop"):
        extraction = extract_response(response if response is not None else f"```lean\n{THEOREM}\n```")
        compilation = None
        if message is not None:
            compilation = CompilationResult(
                "Candidate.lean", ["lake", "env", "lean", "Candidate.lean"], 1,
                f"Candidate.lean:1:1: error: {message}\n", "", 0.1,
                [Diagnostic("error", "Candidate.lean", 1, 1, message, "", classify_diagnostic(message))],
            )
        structural = check_structure(extraction.blocks[0].text) if extraction.blocks else StructuralResult(True)
        return route_candidate(
            extraction=extraction, structural=structural,
            compilation=compilation, fidelity=None, finish_reason=finish_reason,
            repeated_counts={}, retries_remaining=2, responses_remaining=2,
        )

    def test_compiler_categories(self) -> None:
        cases = {
            "unknown identifier 'Foo'": "unknown_identifier",
            "object file '/project/Mathlib.olean' of module Mathlib does not exist": "unknown_identifier",
            "application type mismatch": "application_type_mismatch",
            "parse error: unexpected token": "syntax_error",
            "unsolved goals; try omega": "unsolved_arithmetic",
            "tactic made no progress": "tactic_no_progress",
            "elaboration failed": "other",
        }
        for message, expected in cases.items():
            with self.subTest(message=message):
                decision = self.decision(message)
                self.assertEqual(decision.classification, expected)
                self.assertEqual(decision.action, "targeted_leanstral_retry")

    def test_truncated_and_filtered_responses_retry(self) -> None:
        self.assertEqual(self.decision(finish_reason="length").classification, "response_truncated")
        self.assertEqual(self.decision(finish_reason="content_filter").classification, "malformed_extraction")
        truncated = self.decision(response="```lean\ntheorem incomplete")
        self.assertEqual(truncated.classification, "response_truncated")


class ToolLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = REPO / ".tmp"
        scratch.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="leanstral-tool-test-", dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "attempts"
        self.task = Task(
            task_id="smoke", intended_theorem=THEOREM, initial_prompt="Prove the smoke theorem.",
            retry_budget=2, response_budget=3, project_root=self.root,
        )

    def records(self):
        return [json.loads(path.read_text()) for path in sorted(self.output.glob("*.json")) if path.name != "run.json"]

    def lean(self, source: str) -> str:
        return f"```lean\n{source}\n```"

    @staticmethod
    def tool_call(call_id="call_1", code="example : True := by trivial"):
        return make_tool_call(call_id, code)

    def test_tools_attached_and_tool_results_round_trip(self) -> None:
        transport = FakeTransport([
            {"content": "", "tool_calls": [self.tool_call()]},
            self.lean(THEOREM),
        ])
        result = run_live(self.task, transport, self.output, compiler_runner=lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""))
        self.assertEqual(len(transport.chat_calls), 2)
        first, second = transport.chat_calls
        self.assertEqual(len(first["tools"]), 1)
        self.assertEqual(first["tools"][0]["function"]["name"], "lean_run_code")
        assistant = [m for m in second["messages"] if m.get("role") == "assistant"]
        tool = [m for m in second["messages"] if m.get("role") == "tool"]
        self.assertEqual(len(assistant), 1)
        self.assertEqual(assistant[0]["tool_calls"], [self.tool_call()])
        self.assertEqual(len(tool), 1)
        self.assertEqual(tool[0]["tool_call_id"], "call_1")
        self.assertIn("exit status: 0", tool[0]["content"])
        self.assertEqual(len(result.attempts), 1)
        record = self.records()[0]
        self.assertEqual(record["tool_rounds"], 1)
        self.assertEqual(record["tool_calls"][0]["tool_call"], self.tool_call())
        self.assertEqual(record["tool_calls"][0]["result"], tool[0]["content"])

    def test_tool_rounds_do_not_consume_response_budget(self) -> None:
        responses = [{"content": "", "tool_calls": [self.tool_call(str(i))]} for i in range(3)]
        transport = FakeTransport(responses + [self.lean(THEOREM)])
        result = run_live(
            self.task, transport, self.output, compiler_runner=lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""),
        )
        self.assertEqual(len(transport.chat_calls), 4)
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(len(result.decisions), 1)

    def test_tool_round_cap_is_enforced(self) -> None:
        responses = [{"content": "", "tool_calls": [self.tool_call(str(i))]} for i in range(10)]
        transport = FakeTransport(responses)
        result = run_live(
            replace(self.task, response_budget=1), transport, self.output, max_tool_rounds=2,
            compiler_runner=lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""),
        )
        self.assertEqual(len(transport.chat_calls), 4)
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(result.attempts[0].tool_rounds, 2)

    def test_lean_run_code_writes_snippet_and_uses_lake(self) -> None:
        calls = []

        def runner(command, **kwargs):
            calls.append((command, kwargs))
            return subprocess.CompletedProcess(command, 1, "", "some error\n")

        result = run_lean_code({"code": "example : 1 + 1 = 2 := by omega"}, self.root, "abc-1", runner=runner)
        self.assertEqual(len(calls), 1)
        command, kwargs = calls[0]
        self.assertEqual(command[:3], ["lake", "env", "lean"])
        self.assertEqual(kwargs["cwd"], str(self.root))
        snippet = self.root / ".tmp" / "leanstral-tool" / "abc-1.lean"
        self.assertEqual(snippet.read_text(), "example : 1 + 1 = 2 := by omega")
        self.assertEqual(command[3], str(snippet))
        self.assertIn("[exit status: 1]", result)
        self.assertIn("some error", result)

    def test_lean_run_code_file_path_and_errors(self) -> None:
        existing = self.root / "Existing.lean"
        existing.write_text("example : True := by trivial\n")
        calls = []

        def runner(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, "ok\n", "")

        result = run_lean_code({"file_path": str(existing)}, self.root, "abc-2", runner=runner)
        self.assertEqual(calls, [["lake", "env", "lean", str(existing)]])
        self.assertIn("[exit status: 0]", result)
        missing = run_lean_code({"file_path": str(self.root / "Missing.lean")}, self.root, "abc-3", runner=runner)
        self.assertIn("file_path does not exist", missing)
        bad = run_lean_code({}, self.root, "abc-4", runner=runner)
        self.assertIn("provide either 'code' or 'file_path'", bad)
        self.assertEqual(calls.__len__(), 1)

    def test_lean_run_code_truncates_long_results(self) -> None:
        runner = lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "x" * 20000, "")
        result = run_lean_code({"code": "example : True := by trivial"}, self.root, "abc-5", runner=runner)
        self.assertLess(len(result), 9000)
        self.assertIn("truncated", result)


class ProxyTimeoutTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = REPO / ".tmp"
        scratch.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="leanstral-retry-test-", dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "attempts"
        self.task = Task(
            task_id="smoke", intended_theorem=THEOREM, initial_prompt="Prove the smoke theorem.",
            retry_budget=2, response_budget=2, project_root=self.root, max_tokens=24576,
        )

    def records(self):
        return [json.loads(path.read_text()) for path in sorted(self.output.glob("*.json")) if path.name != "run.json"]

    def lean(self, source: str) -> str:
        return f"```lean\n{source}\n```"

    def test_52x_status_is_flagged_retryable(self) -> None:
        self.assertTrue(TransportError("proxy timeout", status=524).retryable)
        self.assertTrue(TransportError("proxy timeout", status=522).retryable)
        self.assertTrue(TransportError("proxy timeout", status=528).retryable)
        self.assertFalse(TransportError("bad request", status=500).retryable)
        self.assertFalse(TransportError("bad request", status=400).retryable)

    def test_http_transport_marks_524_retryable(self) -> None:
        def opener(request, timeout):
            raise HTTPError(request.full_url, 524, "origin timeout", {}, io.BytesIO(b""))

        transport = HttpTransport(EndpointConfig("https://unit.invalid", "k"), opener=opener)
        with self.assertRaises(TransportError) as caught:
            transport.models()
        self.assertEqual(caught.exception.status, 524)
        self.assertTrue(caught.exception.retryable)

    def test_proxy_timeout_is_retried_same_messages(self) -> None:
        class FlakyTransport:
            def __init__(self):
                self.chat_calls = []
                self.models_calls = 0

            def models(self):
                self.models_calls += 1
                return {"data": [{"id": "leanstral"}]}

            def chat(self, messages, **kwargs):
                self.chat_calls.append(deepcopy(messages))
                if len(self.chat_calls) <= 2:
                    raise TransportError("model endpoint returned HTTP 524", status=524)
                return ChatResult(
                    messages=deepcopy(messages), content=f"```lean\n{THEOREM}\n```", model="leanstral",
                    usage={"prompt_tokens": 10}, finish_reason="stop", latency_seconds=0.1,
                )

        transport = FlakyTransport()
        sleeps = []
        result = run_live(self.task, transport, self.output, compiler_runner=lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""), sleep=sleeps.append)
        self.assertEqual(len(transport.chat_calls), 3)
        self.assertEqual(sleeps, [5.0, 10.0])
        self.assertEqual(transport.chat_calls[1], transport.chat_calls[0])
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(result.state, "semantic_review_pending")

    def test_proxy_timeout_exhaustion_is_endpoint_unavailable(self) -> None:
        class Always524:
            def __init__(self):
                self.chat_calls = 0
                self.models_calls = 0

            def models(self):
                self.models_calls += 1
                return {"data": [{"id": "leanstral"}]}

            def chat(self, messages, **kwargs):
                self.chat_calls += 1
                raise TransportError("model endpoint returned HTTP 524", status=524)

        transport = Always524()
        result = run_live(self.task, transport, self.output, sleep=lambda _s: None)
        self.assertEqual(transport.chat_calls, 4)
        self.assertEqual(result.state, "endpoint_unavailable")

    def tool_call(self, call_id="call_1", code="example : True := by trivial"):
        return make_tool_call(call_id, code)

    def test_non_retryable_error_is_not_retried(self) -> None:
        class Always500:
            def __init__(self):
                self.chat_calls = 0
                self.models_calls = 0

            def models(self):
                self.models_calls += 1
                return {"data": [{"id": "leanstral"}]}

            def chat(self, messages, **kwargs):
                self.chat_calls += 1
                raise TransportError("model endpoint returned HTTP 500", status=500)

        transport = Always500()
        result = run_live(self.task, transport, self.output, sleep=lambda _s: None)
        self.assertEqual(transport.chat_calls, 1)
        self.assertEqual(result.state, "endpoint_unavailable")

    def test_tool_round_chats_use_short_round_settings(self) -> None:
        transport = FakeTransport([self.lean(THEOREM)])
        run_live(
            self.task, transport, self.output,
            compiler_runner=lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""),
        )
        self.assertEqual(transport.chat_calls[0]["max_tokens"], 8192)
        self.assertEqual(transport.chat_calls[0]["reasoning_effort"], "none")
        self.assertEqual(len(transport.chat_calls[0]["tools"]), 1)


    def test_malformed_tool_call_is_sanitized_in_history_but_logged_raw(self) -> None:
        malformed = {
            "id": "9nE3x3zAe",
            "type": "function",
            "function": {
                "name": "import Mathlib; #check R} <| tool_call_end | tool_call_id=\"lean_run_code\"",
                "arguments": "{\"code\": \"import Mathlib\\n#check R\"}\"} <| tool_calls_section_end",
            },
        }
        transport = FakeTransport([
            {"content": "", "tool_calls": [malformed]},
            self.lean(THEOREM),
        ])
        result = run_live(self.task, transport, self.output, compiler_runner=lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""))
        second = transport.chat_calls[1]
        assistant = [m for m in second["messages"] if m.get("role") == "assistant"][0]
        sent_call = assistant["tool_calls"][0]
        self.assertEqual(sent_call["function"]["name"], "lean_run_code")
        json.loads(sent_call["function"]["arguments"])
        record = self.records()[0]
        self.assertEqual(record["tool_calls"][0]["tool_call"], malformed)
        self.assertIn("arguments must be a JSON object", record["tool_calls"][0]["result"])
        self.assertEqual(result.attempts[0].tool_rounds, 1)

    def test_tool_round_cap_triggers_final_no_tool_completion(self) -> None:
        responses = [{"content": "", "tool_calls": [self.tool_call(str(i))]} for i in range(5)]
        transport = FakeTransport(responses + [self.lean(THEOREM)])
        result = run_live(
            replace(self.task, response_budget=1, max_tokens=24576), transport, self.output,
            max_tool_rounds=2,
            compiler_runner=lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""),
        )
        self.assertEqual(len(transport.chat_calls), 4)
        final = transport.chat_calls[-1]
        self.assertIsNone(final["tools"])
        self.assertEqual(final["max_tokens"], 24576)
        self.assertEqual(final["reasoning_effort"], "high")
        self.assertEqual(final["messages"][-1]["role"], "user")
        self.assertIn("Tool round limit reached", final["messages"][-1]["content"])
        self.assertEqual(len(result.attempts), 1)


if __name__ == "__main__":
    unittest.main()
