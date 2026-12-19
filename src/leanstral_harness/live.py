"""Bounded live proof loop with deterministic routing and no pod mutations."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import math
import subprocess
import sys
from pathlib import Path
import time
from typing import Any, Callable
from uuid import uuid4

from .compiler import CompilationResult, Runner, compile_candidate
from .diagnostics import fingerprint_diagnostic
from .extraction import extract_response
from .persistence import Attempt, save_attempt
from .router import Decision, Fidelity, assess_fidelity, infrastructure_decision, retry_instruction, route_candidate
from .structural import StructuralResult, check_structure
from .tasks import Task
from .transport import DEFAULT_MODEL, LEAN_RUN_CODE_TOOL, ChatResult, Transport, TransportError, wait_for_models

# Model-card recipe: the tool loop is bounded independently of the attempt
# budgets; tool rounds execute Lean, they are not model responses.
MAX_TOOL_ROUNDS = 16
TOOL_TIMEOUT_SECONDS = 300.0
TOOL_RESULT_CHAR_LIMIT = 8000
# Proxy-safe tool-round generation: short rounds (card smoke-test style) so a
# single generation cannot outlast the RunPod proxy origin timeout (HTTP 524).
# The server only accepts reasoning_effort none|high for Mistral models, so
# tool rounds run at "none" rather than the intended "medium".
TOOL_ROUND_MAX_TOKENS = 8192
TOOL_ROUND_REASONING_EFFORT = "none"
# RunPod proxy 52x failures are retryable: same messages, short backoff.
CHAT_RETRIES = 3
CHAT_RETRY_BACKOFF_SECONDS = 5.0


@dataclass(frozen=True)
class LiveResult:
    run_id: str
    state: str
    readiness: dict[str, Any]
    attempts: list[Attempt]
    decisions: list[dict[str, Any]]
    output_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "state": self.state,
            "readiness": self.readiness,
            "attempt_ids": [attempt.attempt_id for attempt in self.attempts],
            "decisions": self.decisions,
            "output_dir": self.output_dir,
        }


def diagnostic_text(attempt: Attempt) -> str:
    """Preserve complete compiler streams verbatim for targeted retries."""
    if attempt.compiler is None:
        return ""
    stdout = attempt.compiler.stdout
    stderr = attempt.compiler.stderr
    if stdout and stderr:
        return stdout + ("\n" if not stdout.endswith("\n") else "") + stderr
    return stdout or stderr


def _failing_candidate(parent: Attempt) -> str:
    blocks = parent.extracted_lean_blocks
    if parent.candidate_index is not None and 0 <= parent.candidate_index < len(blocks):
        return blocks[parent.candidate_index]["text"]
    if len(blocks) == 1:
        return blocks[0]["text"]
    return "\n\n".join(f"Unselected block {block['index']}:\n{block['text']}" for block in blocks)


def _fixed_source_section(task: Task) -> str:
    if task.fixed_source is None:
        return ""
    return f"\nFixed Lean source and context:\n```lean\n{task.fixed_source}\n```\n"


def _console_block(compilation: CompilationResult) -> str:
    command = list(compilation.command)
    if compilation.candidate_path in command:
        command[command.index(compilation.candidate_path)] = Path(compilation.candidate_path).name
    lines = ["```console", "$ " + " ".join(command)]
    output = compilation.stdout or compilation.stderr
    if compilation.stdout and compilation.stderr:
        output = compilation.stdout + ("\n" if not compilation.stdout.endswith("\n") else "") + compilation.stderr
    if output.strip():
        lines.append(output.rstrip("\n"))
    lines.append(f"[exit status: {compilation.exit_code}]")
    lines.append("```")
    return "\n".join(lines) + "\n"


def console_session(parent: Attempt) -> str:
    """The compile step as a shell session: the command, its raw output, its status."""
    if parent.compiler is None:
        return ""
    return _console_block(parent.compiler)


def build_retry_messages(task: Task, parent: Attempt, instruction: str) -> list[dict[str, Any]]:
    session = console_session(parent)
    candidate = _failing_candidate(parent)
    return [{
        "role": "user",
        "content": (
            "The intended proposition and all premises are fixed. Do not add axioms, "
            "premises, placeholders, or change the theorem statement.\n\n"
            f"Intended theorem:\n{task.intended_theorem}\n"
            f"{_fixed_source_section(task)}\n"
            + (f"Candidate.lean:\n```lean\n{candidate}\n```\n\n" if candidate.strip() else "")
            + session
            + (
                f"Instruction: Make the command above exit with status 0. {instruction}\n"
                if session else f"Instruction: {instruction}\n"
            )
        ),
    }]


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _truncate_tool_text(text: str, limit: int = TOOL_RESULT_CHAR_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[lean_run_code result truncated, {len(text) - limit} characters dropped]"


def _tool_arguments(call: dict[str, Any]) -> Any:
    function = call.get("function")
    raw = function.get("arguments") if isinstance(function, dict) else None
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def _sanitize_tool_call(call: Any, tool_names: list[str]) -> tuple[dict[str, Any] | None, bool]:
    """Return a protocol-valid tool call for the message history, plus whether
    the original was malformed.

    The model occasionally emits tool calls with raw parser tokens leaked into
    the name/arguments fields; replaying those verbatim makes the server's
    tool-call parser reject the whole follow-up request with HTTP 400.  The
    sanitized form keeps the conversation valid; the raw call is still recorded
    in the attempt trace.
    """
    if not isinstance(call, dict):
        return {
            "id": f"call_{uuid4().hex[:8]}",
            "type": "function",
            "function": {"name": tool_names[0] if tool_names else "lean_run_code", "arguments": "{}"},
        }, True
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = function.get("name")
    raw_arguments = function.get("arguments")
    malformed = False
    if name not in tool_names:
        name = tool_names[0] if tool_names else name
        malformed = True
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
            if not isinstance(parsed, dict):
                malformed = True
                parsed = None
        except json.JSONDecodeError:
            malformed = True
            parsed = None
    else:
        parsed = raw_arguments if isinstance(raw_arguments, dict) else None
        if parsed is None:
            malformed = True
    arguments = raw_arguments if not malformed and isinstance(raw_arguments, str) else json.dumps(parsed or {})
    call_id = call.get("id")
    if isinstance(call_id, str):
        call_id = "".join(ch for ch in call_id if ch.isalnum() or ch in "-_")[:64]
    if not call_id:
        call_id = f"call_{uuid4().hex[:8]}"
        malformed = True
    sanitized = {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
    return sanitized, malformed


def run_lean_code(
    arguments: Any,
    project_root: str | Path,
    file_stem: str,
    *,
    runner: Runner | None = None,
    timeout: float = TOOL_TIMEOUT_SECONDS,
) -> str:
    """Execute ``lean_run_code`` locally: compile a snippet or an existing file.

    The snippet is written to ``<project_root>/.tmp/leanstral-tool/<file_stem>.lean``
    and compiled with ``lake env lean <file>`` from the project root, so the
    model sees the same compiler the harness uses.  The result text is capped;
    failures are returned to the model as text, never raised.
    """
    if isinstance(arguments, str):
        return "lean_run_code error: arguments must be a JSON object with 'code' or 'file_path'"
    if not isinstance(arguments, dict):
        return "lean_run_code error: missing arguments"
    code = arguments.get("code")
    file_path = arguments.get("file_path")
    root = Path(project_root).resolve()
    invoke = runner or (lambda command, **kwargs: subprocess.run(command, **kwargs))
    command: list[str]
    if isinstance(code, str) and code.strip():
        tool_dir = root / ".tmp" / "leanstral-tool"
        tool_dir.mkdir(parents=True, exist_ok=True)
        target = tool_dir / f"{file_stem}.lean"
        target.write_text(code, encoding="utf-8")
        command = ["lake", "env", "lean", str(target)]
    elif isinstance(file_path, str) and file_path.strip():
        target = Path(file_path).expanduser()
        if not target.is_absolute():
            target = root / target
        target = target.resolve()
        if not target.is_file():
            return f"lean_run_code error: file_path does not exist: {file_path}"
        command = ["lake", "env", "lean", str(target)]
    else:
        return "lean_run_code error: provide either 'code' or 'file_path'"
    try:
        completed = invoke(
            command, cwd=str(root), capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return _truncate_tool_text(
            f"command: {' '.join(command)}\nlean_run_code error: timed out after {int(timeout)} seconds\n"
        )
    except OSError as exc:
        return _truncate_tool_text(f"command: {' '.join(command)}\nlean_run_code error: {exc}\n")
    stdout = completed.stdout if isinstance(completed.stdout, str) else ""
    stderr = completed.stderr if isinstance(completed.stderr, str) else ""
    body = ""
    if stdout.strip():
        body += stdout
    if stderr.strip():
        body += ("" if not body or body.endswith("\n") else "\n") + stderr
    return _truncate_tool_text(f"command: {' '.join(command)}\n[exit status: {completed.returncode}]\n{body}")


def _chat_with_retry(
    transport: Transport,
    messages: list[dict[str, Any]], *,
    model: str, max_tokens: int, temperature: float, reasoning_effort: str,
    tools: list[dict[str, Any]] | None,
    sleep: Callable[[float], None],
    retries: int = CHAT_RETRIES,
    backoff: float = CHAT_RETRY_BACKOFF_SECONDS,
) -> ChatResult:
    """Send one chat request, retrying proxy-timeout statuses with backoff.

    Retryable transport errors (RunPod proxy 522/524/528) are retried on the
    same messages up to ``retries`` times; anything else, or exhaustion of the
    retries, propagates to the caller's endpoint_unavailable handling.
    """
    for attempt in range(retries + 1):
        try:
            return transport.chat(
                messages, model=model, max_tokens=max_tokens,
                temperature=temperature, reasoning_effort=reasoning_effort, tools=tools,
            )
        except TransportError as exc:
            if not getattr(exc, "retryable", False) or attempt == retries:
                raise
            delay = backoff * (attempt + 1)
            _log(f"RETRYABLE TRANSPORT ERROR (HTTP {exc.status}); retry {attempt + 1}/{retries} in {delay:.0f}s")
            sleep(delay)
    raise AssertionError("unreachable")


def _message_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(str(message.get("content", ""))) for message in messages)


def estimate_prompt_tokens(
    messages: list[dict[str, Any]], observed: tuple[int, int] | None = None,
) -> int:
    """Conservative prompt size: 2.5 characters per token, tightened by the server's
    own count for an earlier prompt in the same run when that was denser."""
    chars = _message_chars(messages)
    ratio = 2.5
    if observed is not None:
        observed_chars, observed_tokens = observed
        if observed_chars > 0 and observed_tokens > 0:
            ratio = min(ratio, observed_chars / observed_tokens)
    return max(1, math.ceil(chars / ratio))


def completion_cap(
    task: Task, messages: list[dict[str, Any]], *,
    max_tokens: int | None = None, observed: tuple[int, int] | None = None,
) -> int:
    """Largest completion allowance keeping prompt plus completion inside the budget."""
    budget = math.floor(task.context_window * task.context_budget)
    return min(max_tokens or task.max_tokens, budget - estimate_prompt_tokens(messages, observed))


def _initial_messages(task: Task) -> list[dict[str, Any]]:
    return [{
        "role": "user",
        "content": (
            f"{task.initial_prompt}\n\nThe intended theorem is fixed:\n{task.intended_theorem}\n"
            f"{_fixed_source_section(task)}\n"
            "Do not add axioms, premises, or placeholders. Return exactly one complete Lean fenced block."
        ),
    }]


def _save_run(result: LiveResult, output_dir: Path) -> None:
    (output_dir / "run.json").write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _stop_state(classification: str) -> str:
    return {
        "retry_budget_exhausted": "retry_budget_exhausted",
        "response_budget_exhausted": "response_budget_exhausted",
        "repeated_diagnostic": "proof_design_review_required",
        "semantic_drift": "semantic_drift_rejected",
        "endpoint_unavailable": "endpoint_unavailable",
        "context_budget_exhausted": "context_budget_exhausted",
    }.get(classification, "stopped")


def run_live(
    task: Task,
    transport: Transport,
    output_dir: str | Path,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    candidate_index: int | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    compiler_runner: Runner | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_runner: Runner | None = None,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    tool_round_max_tokens: int = TOOL_ROUND_MAX_TOKENS,
    tool_round_reasoning_effort: str = TOOL_ROUND_REASONING_EFFORT,
    readiness_max_probes: int = 30,
    readiness_interval: float = 5,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> LiveResult:
    """Run repeated attempts against one endpoint configuration.

    The router decision is persisted with its attempt before a retry or stop is
    executed.  Success only reaches ``semantic_review_pending``; this function
    never declares a theorem proved.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex[:12]
    selected_model = model or task.model or DEFAULT_MODEL
    selected_temperature = temperature if temperature is not None else task.temperature
    selected_effort = reasoning_effort or task.reasoning_effort
    readiness = wait_for_models(
        transport,
        max_probes=readiness_max_probes,
        interval=readiness_interval,
        sleep=sleep,
        clock=clock,
    )
    readiness_record = {
        "ready": readiness.ready,
        "probes": readiness.probes,
        "waits": readiness.waits,
        "elapsed_seconds": readiness.elapsed_seconds,
        "state": readiness.state,
    }
    decisions: list[dict[str, Any]] = []
    if not readiness.ready:
        decision = infrastructure_decision(False, retries_remaining=task.retry_budget)
        decisions.append(decision.to_dict())
        result = LiveResult(run_id, "waiting", readiness_record, [], decisions, str(output))
        _save_run(result, output)
        return result
    if task.response_budget == 0:
        decisions.append({
            "classification": "response_budget_exhausted",
            "action": "stop",
            "reason": "response budget is zero",
            "retry_budget_remaining": task.retry_budget,
            "evidence": ["task_budget"],
        })
        result = LiveResult(run_id, "response_budget_exhausted", readiness_record, [], decisions, str(output))
        _save_run(result, output)
        return result

    attempts: list[Attempt] = []
    repeated_counts: Counter[str] = Counter()
    selected_tools = [deepcopy(item) for item in tools] if tools is not None else [deepcopy(LEAN_RUN_CODE_TOOL)]
    messages = _initial_messages(task)
    state = "response_budget_exhausted"
    observed: tuple[int, int] | None = None
    for retry_number in range(task.response_budget):
        attempt_id = f"{run_id}-{retry_number:03d}"
        parent_id = attempts[-1].attempt_id if attempts else None
        prompt_chars = _message_chars(messages)
        token_limit = completion_cap(task, messages, max_tokens=max_tokens, observed=observed)
        if token_limit < 1:
            decisions.append({
                "classification": "context_budget_exhausted",
                "action": "stop",
                "confidence": 1.0,
                "reason": "estimated prompt tokens leave no completion room inside the context budget",
                "retry_budget_remaining": max(0, task.retry_budget - retry_number),
                "evidence": ["task_budget"],
                "context_window": task.context_window,
                "context_budget": task.context_budget,
                "estimated_prompt_tokens": estimate_prompt_tokens(messages, observed),
            })
            state = "context_budget_exhausted"
            break
        attempt_tool_calls: list[dict[str, Any]] = []
        tool_round = 0
        # Every chat here carries the tools (any response may open a tool
        # round), so every chat uses the short proxy-safe round settings; a
        # final no-tool completion at the task's full settings is available by
        # passing tools=[] explicitly.
        round_max_tokens = min(token_limit, tool_round_max_tokens)
        round_effort = tool_round_reasoning_effort
        try:
            _log(
                f"[{attempt_id}] REQUEST SENT to {selected_model}: {prompt_chars} chars, "
                f"max_tokens {round_max_tokens}, temperature {selected_temperature}, reasoning_effort {round_effort}"
            )
            response = _chat_with_retry(
                transport, messages, model=selected_model, max_tokens=round_max_tokens,
                temperature=selected_temperature, reasoning_effort=round_effort,
                tools=selected_tools, sleep=sleep,
            )
            # Tool round-trip loop: executes lean_run_code and feeds results back
            # until the model answers without tool calls.  Bounded by
            # max_tool_rounds, never by task.response_budget.
            tool_names = [item.get("function", {}).get("name", "") for item in selected_tools if isinstance(item, dict)]
            while response.tool_calls and tool_round < max_tool_rounds:
                tool_round += 1
                sanitized_calls = []
                for call in response.tool_calls:
                    sanitized, _malformed = _sanitize_tool_call(call, tool_names)
                    sanitized_calls.append(sanitized)
                messages.append({
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": sanitized_calls,
                })
                for call_index, (call, sanitized) in enumerate(zip(response.tool_calls, sanitized_calls), start=1):
                    result_text = run_lean_code(
                        _tool_arguments(call), task.project_root,
                        f"{attempt_id}-{tool_round}-{call_index}",
                        runner=tool_runner,
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": sanitized["id"],
                        "content": result_text,
                    })
                    attempt_tool_calls.append({
                        "round": tool_round,
                        "tool_call": deepcopy(call),
                        "result": result_text,
                    })
                    _log(f"[{attempt_id}] TOOL ROUND {tool_round}: lean_run_code executed, result {len(result_text)} chars")
                response = _chat_with_retry(
                    transport, messages, model=selected_model, max_tokens=round_max_tokens,
                    temperature=selected_temperature, reasoning_effort=round_effort,
                    tools=selected_tools, sleep=sleep,
                )
            if response.tool_calls:
                # Round cap reached while the model still wanted tools: give it
                # one final no-tool completion at the task's full settings so a
                # long final answer is not squeezed into a short tool round.
                _log(f"[{attempt_id}] TOOL ROUND CAP {max_tool_rounds} reached; requesting final no-tool completion")
                messages.append({
                    "role": "user",
                    "content": (
                        "Tool round limit reached. Stop calling lean_run_code and reply now with "
                        "your final answer: the complete Lean fenced block and a short summary. "
                        "State clearly if the proof did not compile."
                    ),
                })
                response = _chat_with_retry(
                    transport, messages, model=selected_model, max_tokens=token_limit,
                    temperature=selected_temperature, reasoning_effort=selected_effort,
                    tools=None, sleep=sleep,
                )
        except TransportError as exc:
            _log(f"[{attempt_id}] TRANSPORT ERROR: {exc}" + (f" (HTTP {exc.status})" if exc.status else ""))
            decision = Decision(
                "endpoint_unavailable", "stop", 1.0,
                "model endpoint request failed; no pod lifecycle action is permitted",
                max(0, task.retry_budget - retry_number), ["models_endpoint", "transport_error"], [],
            )
            attempt = Attempt(
                attempt_id=attempt_id, parent_id=parent_id, task_id=task.task_id,
                intended_theorem=task.intended_theorem, prompt_messages=deepcopy(messages),
                raw_response="", extracted_lean_blocks=[],
                extraction_issues=[{"kind": "transport_error", "message": "no model response received", "offset": 0}],
                model=selected_model, usage={}, candidate_file_path=None, compiler=None,
                router=decision.to_dict(), retry_number=retry_number, repeated_diagnostic_count=0,
                semantic_review={"status": "not_performed"}, final_disposition="endpoint_unavailable",
                finish_reason=None, model_latency_seconds=None, statement_fidelity={"status": "unknown", "reason": "no candidate"},
                tool_calls=deepcopy(attempt_tool_calls), tool_rounds=tool_round,
            )
            save_attempt(attempt, output)
            attempts.append(attempt)
            decisions.append(decision.to_dict())
            state = "endpoint_unavailable"
            break

        reported = response.usage.get("prompt_tokens") if isinstance(response.usage, dict) else None
        if isinstance(reported, int) and not isinstance(reported, bool) and reported > 0:
            observed = (prompt_chars, reported)
        extraction = extract_response(response.content)
        selected = None
        selected_position = None
        selection_valid = len(extraction.blocks) == 1
        if len(extraction.blocks) == 1:
            selected_position = candidate_index if candidate_index is not None else 0
            if selected_position == 0:
                selected = extraction.blocks[0]
            else:
                selection_valid = False
        elif candidate_index is not None and 0 <= candidate_index < len(extraction.blocks):
            selected_position = candidate_index
            selected = extraction.blocks[candidate_index]
            selection_valid = True
        elif candidate_index is not None:
            selection_valid = False

        structural = check_structure(selected.text) if selected else StructuralResult(True)
        fidelity = assess_fidelity(task.intended_theorem, selected.text, fixed_source=task.fixed_source) if selected else Fidelity("unknown", "no candidate selected")
        compilation = None
        _log(
            f"[{attempt_id}] RESPONSE RECEIVED: finish={response.finish_reason}, "
            f"prompt_tokens={response.usage.get('prompt_tokens')}, "
            f"completion_tokens={response.usage.get('completion_tokens')}, "
            f"latency={response.latency_seconds:.1f}s, lean_blocks={len(extraction.blocks)}"
        )
        if selected is not None and structural.accepted:
            compilation = compile_candidate(
                selected.text, task.project_root, filename="Candidate.lean",
                runner=compiler_runner,
            )
            _log(f"[{attempt_id}] COMPILE exit status {compilation.exit_code}")
            for line in _console_block(compilation).splitlines():
                _log("    " + line)
        retries_remaining = max(0, task.retry_budget - retry_number)
        responses_remaining = task.response_budget - retry_number
        decision = route_candidate(
            extraction=extraction, structural=structural, compilation=compilation,
            fidelity=fidelity, finish_reason=response.finish_reason,
            repeated_counts=repeated_counts, retries_remaining=retries_remaining,
            responses_remaining=responses_remaining, candidate_selected=selection_valid,
        )
        if compilation:
            for item in compilation.diagnostics:
                if item.severity == "error":
                    repeated_counts[fingerprint_diagnostic(item)] += 1
        semantic_review = {
            "status": "not_performed",
            "statement_fidelity": fidelity.to_dict(),
        }
        disposition = "retry_requested"
        if decision.action == "accept_semantic_review_pending":
            disposition = "semantic_review_pending"
            semantic_review = {
                "status": "required",
                "statement_fidelity": fidelity.to_dict(),
                "reason": "local compilation does not establish mathematical correctness",
            }
        elif decision.action not in {"targeted_leanstral_retry"}:
            disposition = decision.classification
        attempt = Attempt(
            attempt_id=attempt_id, parent_id=parent_id, task_id=task.task_id,
            intended_theorem=task.intended_theorem, prompt_messages=deepcopy(response.messages),
            raw_response=response.content,
            extracted_lean_blocks=[block.to_dict() for block in extraction.blocks],
            extraction_issues=[issue.to_dict() for issue in extraction.issues],
            model=response.model, usage=deepcopy(response.usage),
            candidate_file_path=compilation.candidate_path if compilation else None,
            compiler=compilation, router=decision.to_dict(), retry_number=retry_number,
            repeated_diagnostic_count=max(
                (repeated_counts[key] for key in decision.diagnostic_fingerprints), default=0
            ),
            semantic_review=semantic_review, final_disposition=disposition,
            structural_checks=structural, finish_reason=response.finish_reason,
            model_latency_seconds=response.latency_seconds,
            candidate_index=selected_position if selected else None,
            statement_fidelity=fidelity.to_dict(),
            request_max_tokens=token_limit,
            tool_calls=deepcopy(attempt_tool_calls), tool_rounds=tool_round,
        )
        save_attempt(attempt, output)
        attempts.append(attempt)
        decisions.append(decision.to_dict())
        _log(f"[{attempt_id}] ROUTER: {decision.classification} -> {decision.action}")
        if parent_id is not None and diagnostic_text(attempts[-2]):
            sent_in = attempt_id if any(
                diagnostic_text(attempts[-2]) in str(message.get("content", ""))
                for message in attempt.prompt_messages
            ) else None
            if sent_in:
                router = dict(attempts[-2].router)
                router["diagnostic_sent_in_later_request"] = True
                router["sent_in_attempt_id"] = sent_in
                attempts[-2] = replace(attempts[-2], router=router)
                save_attempt(attempts[-2], output)

        if decision.action == "accept_semantic_review_pending":
            state = "semantic_review_pending"
            break
        if decision.action != "targeted_leanstral_retry":
            state = _stop_state(decision.classification)
            break
        messages = build_retry_messages(task, attempt, retry_instruction(decision.classification))
        if decision.classification in {"response_truncated", "malformed_extraction"}:
            token_limit = max(256, token_limit // 2)

    result = LiveResult(run_id, state, readiness_record, attempts, decisions, str(output))
    _save_run(result, output)
    return result
