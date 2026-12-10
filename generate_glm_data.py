#!/usr/bin/env python3
"""Generate text from GLM models for a list of prompts and save it as CSV.

The output is a long-form table with one row per (prompt, model):

    prompt_id,model,response
    1,glm-5.3,"..."
    1,glm-5.3-flash,"..."
    2,glm-5.3,"..."

`prompt_id` is the 1-based position of the prompt in the input file. The
script is resumable: rerunning it skips (prompt_id, model) pairs that are
already present in the output CSV. Failed requests are recorded in a separate
`<output>.errors.csv` file and are retried on the next run.

Only the Python standard library is required. The API is expected to be
OpenAI-compatible (Zhipu BigModel by default); pass --base-url for another
endpoint.

Examples:
    # Key from GLM_API_KEY; prompts one per line; writes data_sources/glm_generations.csv
    export GLM_API_KEY=...
    python3 generate_glm_data.py --prompts prompts.txt

    # Ask for the key interactively, use 8 concurrent requests
    python3 generate_glm_data.py --prompts prompts.txt --workers 8

    # Only the first 5 prompts, both models, to check the setup
    python3 generate_glm_data.py --prompts prompts.txt --limit 5
"""

from __future__ import annotations

import argparse
import csv
import getpass
import io
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from urllib import error, request

DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
DEFAULT_MODELS = ("glm-5.3", "glm-5.3-flash")
DEFAULT_OUT = os.path.join("data_sources", "glm_generations.csv")
CSV_FIELDS = ("prompt_id", "model", "response")
ERROR_FIELDS = ("prompt_id", "model", "attempts", "http_status", "error")
KEY_ENV_VARS = ("GLM_API_KEY", "ZHIPUAI_API_KEY", "BIGMODEL_API_KEY")


class ApiError(Exception):
    """A failed request. `fatal` marks errors that will affect every call."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        fatal: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.fatal = fatal
        self.retry_after = retry_after
        self.attempts = 0


class Aborted(Exception):
    """Raised inside a worker when another request asked us to stop."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sidecar_path(path: str, suffix: str) -> str:
    if path.lower().endswith(".csv"):
        return path[:-4] + suffix
    return path + suffix


PROMPT_KEYS = ("prompt", "text", "instruction", "content")
PROMPT_ID_KEYS = ("prompt_id", "id", "promptid")


def load_prompts(path: str) -> list[tuple[str, str]]:
    """Load (prompt_id, prompt) pairs from .txt, .csv, .json, .jsonl, or stdin."""
    if path == "-":
        prompts = _prompts_from_text(sys.stdin.read(), "stdin")
    else:
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as fh:
                text = fh.read()
        except OSError as exc:
            raise SystemExit(f"Cannot read prompts file {path!r}: {exc}") from exc

        lower = path.lower()
        if lower.endswith(".jsonl"):
            prompts = _prompts_from_jsonl(text, path)
        elif lower.endswith(".json"):
            prompts = _prompts_from_json(text, path)
        elif lower.endswith(".csv"):
            prompts = _prompts_from_csv(text, path)
        else:
            prompts = _prompts_from_text(text, path)

    seen: set[str] = set()
    for prompt_id, _ in prompts:
        if prompt_id in seen:
            raise SystemExit(f"Duplicate prompt_id {prompt_id!r} in {path}")
        seen.add(prompt_id)
    return prompts


def _clean_prompt(value: str, where: str) -> str:
    prompt = value.strip()
    if not prompt:
        raise SystemExit(f"Empty prompt at {where}")
    return prompt


def _prompt_from_item(item: object, where: str, default_id: str) -> tuple[str, str]:
    if isinstance(item, str):
        return default_id, _clean_prompt(item, where)
    if isinstance(item, dict):
        prompt = None
        for key in PROMPT_KEYS:
            value = item.get(key)
            if isinstance(value, str):
                prompt = _clean_prompt(value, where)
                break
        if prompt is None:
            raise SystemExit(f"Object at {where} has no 'prompt'/'text'/'instruction' field")

        raw_id = ""
        for key in PROMPT_ID_KEYS:
            value = item.get(key)
            if isinstance(value, (str, int)) and str(value).strip():
                raw_id = str(value).strip()
                break
        return raw_id or default_id, prompt
    raise SystemExit(f"Expected a string or object at {where}, got {type(item).__name__}")


def _prompts_from_text(text: str, source: str) -> list[tuple[str, str]]:
    prompts: list[tuple[str, str]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        prompt_id = str(len(prompts) + 1)
        prompts.append((prompt_id, _clean_prompt(line, f"{source}:{line_no}")))
    if not prompts:
        raise SystemExit(f"No prompts found in {source}")
    return prompts


def _prompts_from_json(text: str, source: str) -> list[tuple[str, str]]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {source}: {exc}") from exc

    if isinstance(data, dict):
        data = data.get("prompts")
        if data is None:
            raise SystemExit(f"JSON object in {source} has no 'prompts' array")
    if not isinstance(data, list) or not data:
        raise SystemExit(f"Expected a non-empty JSON array of prompts in {source}")
    return [
        _prompt_from_item(item, f"{source}[{index}]", str(index + 1))
        for index, item in enumerate(data)
    ]


def _prompts_from_jsonl(text: str, source: str) -> list[tuple[str, str]]:
    prompts: list[tuple[str, str]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON on {source}:{line_no}: {exc}") from exc
        prompts.append(
            _prompt_from_item(item, f"{source}:{line_no}", str(len(prompts) + 1))
        )
    if not prompts:
        raise SystemExit(f"No prompts found in {source}")
    return prompts


def _prompts_from_csv(text: str, source: str) -> list[tuple[str, str]]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise SystemExit(f"{source} has no header row")

    fields: dict[str, str] = {}
    for name in reader.fieldnames:
        if name is not None:
            fields[name.strip().lower()] = name

    prompt_field = next((fields[key] for key in PROMPT_KEYS if key in fields), None)
    if prompt_field is None:
        raise SystemExit(
            f"{source} has no prompt column; expected one of {PROMPT_KEYS}, "
            f"got {reader.fieldnames}"
        )
    id_field = next((fields[key] for key in PROMPT_ID_KEYS if key in fields), None)

    prompts: list[tuple[str, str]] = []
    for row_no, row in enumerate(reader, 2):
        if not row or all(not (value or "").strip() for value in row.values()):
            continue
        raw_prompt = row.get(prompt_field) or ""
        if not raw_prompt.strip():
            continue
        raw_id = (row.get(id_field) or "").strip() if id_field else ""
        prompt_id = raw_id or str(len(prompts) + 1)
        prompts.append(
            (prompt_id, _clean_prompt(raw_prompt, f"{source}:{row_no}"))
        )
    if not prompts:
        raise SystemExit(f"No prompts found in {source}")
    return prompts


def parse_models(value: str) -> list[str]:
    models: list[str] = []
    for chunk in value.split(","):
        model = chunk.strip()
        if model and model not in models:
            models.append(model)
    if not models:
        raise SystemExit("--models must contain at least one model id")
    return models


def load_env_file(path: str) -> None:
    """Load GLM settings from a simple KEY=VALUE file such as .env.

    Only GLM_API_KEY, ZHIPUAI_API_KEY, BIGMODEL_API_KEY and GLM_BASE_URL are
    applied, and existing environment variables take precedence.
    """
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            lines = fh.readlines()
    except OSError as exc:
        raise SystemExit(f"Cannot read env file {path!r}: {exc}") from exc

    allowed = set(KEY_ENV_VARS) | {"GLM_BASE_URL"}
    for line_no, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            raise SystemExit(
                f"Bad line {line_no} in {path!r}: expected KEY=VALUE, got {raw.strip()!r}"
            )
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if name in allowed and value and name not in os.environ:
            os.environ[name] = value


def resolve_api_key(explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    for name in KEY_ENV_VARS:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    if sys.stdin.isatty():
        key = getpass.getpass("GLM API key (input hidden): ").strip()
        if key:
            return key
    env_names = ", ".join(KEY_ENV_VARS)
    raise SystemExit(
        f"No API key. Pass --api-key or set one of: {env_names}."
    )


def build_endpoint(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if not base:
        raise SystemExit("--base-url must not be empty")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return max(0.0, min(seconds, 300.0))


def _api_error_message(body: str) -> tuple[str, str | None]:
    """Return (human message, provider code) from an error response body."""
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return body.strip()[:500] or "empty error response", None

    if not isinstance(data, dict):
        return str(data)[:500], None

    error_obj = data.get("error")
    if isinstance(error_obj, dict):
        message = error_obj.get("message") or error_obj.get("msg")
        code = error_obj.get("code") or error_obj.get("type")
        if message:
            return str(message)[:500], str(code) if code is not None else None

    message = data.get("msg") or data.get("message")
    code = data.get("code")
    if message:
        return str(message)[:500], str(code) if code is not None else None
    return json.dumps(data, ensure_ascii=False)[:500], None


def _extract_content(data: object) -> str:
    if not isinstance(data, dict):
        raise ApiError("response is not a JSON object", retryable=True)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ApiError("response has no 'choices'", retryable=False)
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise ApiError("response choice has no 'message'", retryable=False)

    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts).strip()
    return ""


def request_completion(
    endpoint: str,
    api_key: str,
    model: str,
    prompt: str,
    system: str | None,
    reasoning_effort: str | None,
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    timeout: float,
) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if reasoning_effort:
        # GLM-5.3 always thinks; reasoning_effort picks the depth.
        payload["thinking"] = {"type": "enabled"}
        payload["reasoning_effort"] = reasoning_effort

    body = json.dumps(payload).encode("utf-8")
    http_request = request.Request(
        endpoint,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "name-that-llm-glm-generator/1.0",
        },
        method="POST",
    )

    try:
        with request.urlopen(http_request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        message, code = _api_error_message(raw)
        detail = f"HTTP {exc.code}: {message}"
        if code:
            detail += f" (code {code})"
        status = exc.code
        raise ApiError(
            detail,
            status=status,
            retryable=status == 429 or 500 <= status < 600,
            fatal=status in (401, 403, 404),
            retry_after=_parse_retry_after(exc.headers.get("Retry-After")),
        ) from exc
    except error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, TimeoutError):
            raise ApiError(f"request timed out after {timeout:g}s", retryable=True) from exc
        raise ApiError(f"network error: {reason}", retryable=True) from exc
    except TimeoutError as exc:
        raise ApiError(f"request timed out after {timeout:g}s", retryable=True) from exc
    except OSError as exc:
        raise ApiError(f"network error: {exc}", retryable=True) from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ApiError(f"invalid JSON response: {raw[:300]!r}", retryable=True) from exc

    content = _extract_content(data)
    if not content:
        raise ApiError("model returned an empty response", retryable=True)
    return content


def call_model(
    endpoint: str,
    api_key: str,
    model: str,
    prompt: str,
    args: argparse.Namespace,
    stop: threading.Event,
) -> tuple[str, int]:
    """Call one model, retrying transient failures. Returns (text, attempts)."""
    last_error: ApiError | None = None
    for attempt in range(1, args.retries + 2):
        if stop.is_set():
            raise Aborted
        try:
            content = request_completion(
                endpoint=endpoint,
                api_key=api_key,
                model=model,
                prompt=prompt,
                system=args.system,
                reasoning_effort=(
                    None if args.reasoning_effort == "none" else args.reasoning_effort
                ),
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            return content, attempt
        except ApiError as exc:
            last_error = exc
            exc.attempts = attempt
            if exc.fatal:
                raise
            if not exc.retryable or attempt > args.retries:
                raise
            if exc.retry_after is not None:
                delay = exc.retry_after
            else:
                delay = min(args.backoff_cap, args.backoff_base * 2 ** (attempt - 1))
                delay *= 0.5 + random.random()
            if stop.wait(delay):
                raise Aborted
    if last_error:
        last_error.attempts = args.retries + 1
        raise last_error
    raise ApiError("request failed")


def read_done_pairs(path: str) -> set[tuple[str, str]]:
    """Read completed (prompt_id, model) pairs from an existing output CSV."""
    done: set[tuple[str, str]] = set()
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            return done
        if tuple(header) != CSV_FIELDS:
            raise SystemExit(
                f"Existing output {path!r} has header {header!r}, expected {list(CSV_FIELDS)!r}. "
                "Use --force to overwrite it or --out to write elsewhere."
            )
        for row_no, row in enumerate(reader, 2):
            if not row or not any(cell.strip() for cell in row):
                continue
            if len(row) != len(CSV_FIELDS):
                continue
            prompt_id = row[0].strip()
            if not prompt_id:
                raise SystemExit(f"Bad prompt_id in {path!r} line {row_no}: empty")
            model = row[1]
            if row[2]:
                done.add((prompt_id, model))
    return done


def load_manifest(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read manifest {path!r}: {exc}") from exc
    return data if isinstance(data, dict) else None


def write_manifest(path: str, manifest: dict) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(temp_path, path)


def _manifest_prompt_pairs(manifest: dict) -> list[tuple[str, str]] | None:
    """Normalize the manifest's prompt list; older manifests stored plain strings."""
    raw = manifest.get("prompts")
    if not isinstance(raw, list):
        return None
    pairs: list[tuple[str, str]] = []
    for index, item in enumerate(raw, 1):
        if isinstance(item, str):
            pairs.append((str(index), item))
        elif isinstance(item, dict) and isinstance(item.get("prompt"), str):
            pairs.append((str(item.get("prompt_id", index)), item["prompt"]))
        else:
            return None
    return pairs


def check_manifest(
    manifest: dict | None, prompts: list[tuple[str, str]], path: str
) -> None:
    """Fail if the prompt file no longer matches the one this output was built from."""
    if not manifest:
        return
    old_prompts = _manifest_prompt_pairs(manifest)
    if old_prompts is None:
        return
    shared = min(len(old_prompts), len(prompts))
    for index in range(shared):
        if old_prompts[index] != prompts[index]:
            raise SystemExit(
                f"Prompt {index + 1} differs from the prompt list recorded in {path!r}. "
                "Existing rows would be misaligned. Use --force to regenerate, or "
                "--out to write to a new file."
            )
    if len(prompts) < len(old_prompts):
        raise SystemExit(
            f"Prompt list has {len(prompts)} prompts but {path!r} records {len(old_prompts)}. "
            "Use --force to regenerate, or --out to write to a new file."
        )


def format_duration(seconds: float) -> str:
    if seconds < 10:
        return f"{seconds:.1f}s"
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m"


def run(args: argparse.Namespace) -> int:
    all_prompts = load_prompts(args.prompts)
    prompts = all_prompts[: args.limit] if args.limit else all_prompts
    models = parse_models(args.models)
    endpoint = build_endpoint(args.base_url)
    out_path = os.path.abspath(args.out)
    errors_path = sidecar_path(out_path, ".errors.csv")
    manifest_path = sidecar_path(out_path, ".manifest.json")

    if args.dry_run:
        print(f"Prompts:  {len(prompts)} of {len(all_prompts)} (from {args.prompts})")
        print(f"Models:   {', '.join(models)}")
        print(f"Requests: {len(prompts) * len(models)}")
        print(f"Endpoint: {endpoint}")
        print(f"Thinking: {args.reasoning_effort}")
        print(f"Output:   {out_path}")
        return 0

    api_key = resolve_api_key(args.api_key)

    manifest = None if args.force else load_manifest(manifest_path)
    check_manifest(manifest, prompts, manifest_path)

    done: set[tuple[int, str]] = set()
    if os.path.exists(out_path) and not args.force:
        done = read_done_pairs(out_path)
    elif args.force and os.path.exists(out_path):
        # Truncate explicitly so --force is not silently ignored.
        with open(out_path, "w", encoding="utf-8", newline=""):
            pass
    if args.force and os.path.exists(errors_path):
        with open(errors_path, "w", encoding="utf-8", newline=""):
            pass

    created_at = (manifest or {}).get("created_at") or utc_now()
    manifest_models = list(models)
    old_models = (manifest or {}).get("models")
    if isinstance(old_models, list):
        for model in old_models:
            if isinstance(model, str) and model and model not in manifest_models:
                manifest_models.append(model)
    write_manifest(
        manifest_path,
        {
            "version": 1,
            "prompts_file": os.path.abspath(args.prompts) if args.prompts != "-" else "-",
            "prompt_count": len(prompts),
            "source_prompt_count": len(all_prompts),
            "models": manifest_models,
            "created_at": created_at,
            "updated_at": utc_now(),
            "prompts": [
                {"prompt_id": prompt_id, "prompt": prompt}
                for prompt_id, prompt in prompts
            ],
        },
    )

    directory = os.path.dirname(out_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    out_is_new = not os.path.exists(out_path) or os.path.getsize(out_path) == 0
    out_fh = open(out_path, "a", encoding="utf-8", newline="")
    err_is_new = not os.path.exists(errors_path) or os.path.getsize(errors_path) == 0
    err_fh = open(errors_path, "a", encoding="utf-8", newline="")
    out_writer = csv.writer(out_fh)
    err_writer = csv.writer(err_fh)
    if out_is_new:
        out_writer.writerow(CSV_FIELDS)
        out_fh.flush()
    if err_is_new:
        err_writer.writerow(ERROR_FIELDS)
        err_fh.flush()

    lock = threading.Lock()
    stop = threading.Event()
    state = {
        "processed": 0,
        "written": 0,
        "failed": 0,
        "skipped": 0,
        "successes": 0,
        "consecutive_failures": 0,
        "abort_reason": None,
    }

    tasks = [
        (prompt_id, prompt, model)
        for prompt_id, prompt in prompts
        for model in models
        if (prompt_id, model) not in done
    ]
    total_tasks = len(tasks)
    state["skipped"] = len(prompts) * len(models) - total_tasks

    print(
        f"Prompts {len(prompts)} | models {len(models)} | requests {total_tasks} "
        f"| skipped {state['skipped']} already done"
    )
    print(f"Output: {out_path}")
    print(f"Endpoint: {endpoint}")
    print(f"Reasoning effort: {args.reasoning_effort}")
    if total_tasks == 0:
        print("Nothing to do; all requested rows already exist.")
        out_fh.close()
        err_fh.close()
        return 0

    failure_abort_threshold = min(5, total_tasks)
    started = time.monotonic()

    def record_failure(prompt_id: int, model: str, error: ApiError, attempts: int) -> None:
        with lock:
            err_writer.writerow([prompt_id, model, attempts, error.status or "", str(error)])
            err_fh.flush()
            state["failed"] += 1
            state["processed"] += 1
            state["consecutive_failures"] += 1
            consecutive = state["consecutive_failures"]
            successes = state["successes"]
            processed = state["processed"]
        print(
            f"[{processed:>5}/{total_tasks}] #{prompt_id} {model} FAILED "
            f"after {attempts} attempt(s): {error}",
            file=sys.stderr,
        )
        if error.fatal and not stop.is_set():
            state["abort_reason"] = f"fatal API error: {error}"
            stop.set()
        elif successes == 0 and consecutive >= failure_abort_threshold and not stop.is_set():
            reason = (
                f"{consecutive} requests failed before any succeeded; check the API key, "
                f"model ids and endpoint. Last error: {error}"
            )
            state["abort_reason"] = reason
            stop.set()

    executor = ThreadPoolExecutor(max_workers=args.workers)
    futures = {
        executor.submit(call_model, endpoint, api_key, model, prompt, args, stop): (prompt_id, model)
        for prompt_id, prompt, model in tasks
    }

    aborted = False
    try:
        for future in as_completed(futures):
            prompt_id, model = futures[future]
            if future.cancelled():
                continue
            try:
                content, _attempts = future.result()
            except Aborted:
                continue
            except ApiError as exc:
                record_failure(prompt_id, model, exc, attempts=exc.attempts or 1)
            except Exception as exc:  # Unexpected worker failure; keep going.
                record_failure(prompt_id, model, ApiError(f"{type(exc).__name__}: {exc}"), 1)
            else:
                with lock:
                    out_writer.writerow([prompt_id, model, content])
                    out_fh.flush()
                    state["written"] += 1
                    state["processed"] += 1
                    state["successes"] += 1
                    state["consecutive_failures"] = 0
                    processed = state["processed"]
                if not args.quiet:
                    print(
                        f"[{processed:>5}/{total_tasks}] #{prompt_id} {model} ok "
                        f"({len(content)} chars)"
                    )

            if stop.is_set():
                aborted = True
                for pending in futures:
                    pending.cancel()
                break
    except KeyboardInterrupt:
        stop.set()
        for pending in futures:
            pending.cancel()
        raise
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        out_fh.close()
        err_fh.close()

    elapsed = time.monotonic() - started
    print()
    print(f"Wrote {state['written']} row(s) to {out_path}")
    if state["skipped"]:
        print(f"Skipped {state['skipped']} row(s) already present")
    if state["failed"]:
        print(f"Failed {state['failed']} request(s); see {errors_path}")
    print(f"Elapsed {format_duration(elapsed)}")
    if aborted or state["abort_reason"]:
        print(f"Aborted: {state['abort_reason'] or 'fatal API error'}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate one response per prompt per GLM model and append "
            "prompt_id,model,response rows to a CSV file."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--prompts",
        required=True,
        help="Prompt file (.txt, .csv, .json, .jsonl) or '-' for stdin",
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output CSV path")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated model ids to request",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=f"API key; defaults to ${KEY_ENV_VARS[0]} or an interactive prompt",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("GLM_BASE_URL") or DEFAULT_BASE_URL,
        help="OpenAI-compatible base URL, or a full /chat/completions URL (env: GLM_BASE_URL)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Concurrent requests")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout (seconds)")
    parser.add_argument("--retries", type=int, default=5, help="Retries for transient failures")
    parser.add_argument("--backoff-base", type=float, default=2.0, help="Initial retry delay (seconds)")
    parser.add_argument("--backoff-cap", type=float, default=60.0, help="Maximum retry delay (seconds)")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Maximum generated tokens")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling probability")
    parser.add_argument(
        "--system",
        default=None,
        help="Optional system prompt",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "high", "max", "none"),
        default="none",
        help="GLM thinking depth; 'none' omits the parameter and uses the provider default",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N prompts")
    parser.add_argument("--force", action="store_true", help="Overwrite the output instead of resuming")
    parser.add_argument("--dry-run", action="store_true", help="Show counts and exit without calling the API")
    parser.add_argument("--quiet", action="store_true", help="Do not print one line per successful request")
    return parser


def main(argv: list[str] | None = None) -> int:
    env_candidates = [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
    ]
    for env_path in env_candidates:
        if os.path.exists(env_path):
            load_env_file(env_path)
            break
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.retries < 0:
        parser.error("--retries must be non-negative")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.temperature < 0:
        parser.error("--temperature must be non-negative")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nInterrupted; completed rows are kept and will be skipped on rerun.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
