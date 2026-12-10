#!/usr/bin/env python3
"""Generate text from Gemini Flash models via Google AI Studio Batch API.

This script mirrors `generate_glm_data.py` in output schema and resumability,
using Google AI Studio's asynchronous Batch API (`:batchGenerateContent`) with
JSONL file uploads so large prompt sets are processed reliably at 50% batch cost.

Output CSV format (one row per prompt and model):

    prompt_id,model,response
    1,gemini-3.6-flash,"..."
    1,gemini-3.7-flash,"..."
    1,gemini-3.8-flash,"..."

Sidecar files next to `--out`:
- `<out>.manifest.json`: prompt list checksum/alignment guard across reruns.
- `<out>.jobs.json`: submitted Gemini Batch jobs so runs are resumable across
  restarts, `--submit-only`, `--status`, `--collect-only`, and `--cancel`.
- `<out>.errors.csv`: per-request errors (retried automatically on rerun).

Only the Python standard library is required.

Examples:
    # Preview counts and planned batch chunks without calling the API
    python3 generate_gemini_batch.py --prompts prompts.txt --dry-run

    # Submit batches for gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash
    # and wait until all jobs finish and responses are written to CSV
    export GEMINI_API_KEY=...
    python3 generate_gemini_batch.py --prompts prompts.txt

    # Submit now and exit without waiting; collect later
    python3 generate_gemini_batch.py --prompts prompts.jsonl --submit-only
    python3 generate_gemini_batch.py --status
    python3 generate_gemini_batch.py --collect-only

    # Map CSV model label to a different API model id (e.g., preview suffix)
    python3 generate_gemini_batch.py --prompts prompts.txt \
        --models gemini-3.6-flash=gemini-3.6-flash-preview,gemini-3.7-flash,gemini-3.8-flash
"""

from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib import error, parse, request

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_MODELS = ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")
DEFAULT_OUT = os.path.join("data_sources", "gemini_flash_generations.csv")
CSV_FIELDS = ("prompt_id", "model", "response")
ERROR_FIELDS = ("prompt_id", "model", "batch_name", "status_code", "error")
KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

DEFAULT_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB
DEFAULT_MAX_REQUESTS_PER_BATCH = 50_000
DEFAULT_MAX_BATCH_MB = 100.0
THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")

SUCCEEDED_STATES = {
    "BATCH_STATE_SUCCEEDED",
    "JOB_STATE_SUCCEEDED",
}
PARTIAL_STATES = {
    "BATCH_STATE_PARTIALLY_SUCCEEDED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
}
FAILED_STATES = {
    "BATCH_STATE_FAILED",
    "JOB_STATE_FAILED",
    "BATCH_STATE_CANCELLED",
    "JOB_STATE_CANCELLED",
    "BATCH_STATE_EXPIRED",
    "JOB_STATE_EXPIRED",
}
ACTIVE_STATES = {
    "BATCH_STATE_UNSPECIFIED",
    "BATCH_STATE_PENDING",
    "BATCH_STATE_RUNNING",
    "JOB_STATE_UNSPECIFIED",
    "JOB_STATE_QUEUED",
    "JOB_STATE_PENDING",
    "JOB_STATE_RUNNING",
    "JOB_STATE_CANCELLING",
    "JOB_STATE_PAUSED",
    "JOB_STATE_UPDATING",
    "SUBMITTED",
}


@dataclass(frozen=True)
class PromptEntry:
    prompt_id: int
    text: str
    system: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    label: str
    api_model: str


class ApiError(Exception):
    """A failed API call."""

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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sidecar_path(path: str, suffix: str) -> str:
    if path.lower().endswith(".csv"):
        return path[:-4] + suffix
    return path + suffix


def _bump_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def format_duration(seconds: float) -> str:
    if seconds < 10:
        return f"{seconds:.1f}s"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    minutes, rem = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m {rem}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m"


def format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def _clean_prompt(value: str, where: str) -> str:
    prompt = value.strip()
    if not prompt:
        raise SystemExit(f"Empty prompt at {where}")
    return prompt


def _entry_from_item(item: object, prompt_id: int, where: str) -> PromptEntry:
    if isinstance(item, str):
        return PromptEntry(prompt_id=prompt_id, text=_clean_prompt(item, where))
    if isinstance(item, dict):
        text: str | None = None
        for key in ("prompt", "text", "instruction", "content", "input", "question"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                text = value.strip()
                break
        if text is None:
            raise SystemExit(
                f"Object at {where} has no non-empty 'prompt'/'text'/'instruction'/'content' field"
            )
        system = item.get("system") or item.get("system_prompt") or item.get("systemInstruction")
        if system is not None and not isinstance(system, str):
            raise SystemExit(f"Field 'system' at {where} must be a string")
        system_clean = system.strip() if isinstance(system, str) and system.strip() else None
        return PromptEntry(prompt_id=prompt_id, text=text, system=system_clean)
    raise SystemExit(f"Expected a string or object at {where}, got {type(item).__name__}")


def _prompts_from_text(text: str, source: str) -> list[PromptEntry]:
    entries: list[PromptEntry] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        entries.append(
            PromptEntry(
                prompt_id=len(entries) + 1,
                text=_clean_prompt(line, f"{source}:{line_no}"),
            )
        )
    if not entries:
        raise SystemExit(f"No prompts found in {source}")
    return entries


def _prompts_from_json(text: str, source: str) -> list[PromptEntry]:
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
        _entry_from_item(item, index + 1, f"{source}[{index}]")
        for index, item in enumerate(data)
    ]


def _prompts_from_jsonl(text: str, source: str) -> list[PromptEntry]:
    entries: list[PromptEntry] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON on {source}:{line_no}: {exc}") from exc
        entries.append(_entry_from_item(item, len(entries) + 1, f"{source}:{line_no}"))
    if not entries:
        raise SystemExit(f"No prompts found in {source}")
    return entries


def _prompts_from_csv(path: str, prompt_column: str | None) -> list[PromptEntry]:
    _bump_csv_field_limit()
    entries: list[PromptEntry] = []
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            if not fieldnames:
                raise SystemExit(f"CSV file {path!r} has no header row")
            col = prompt_column
            if col is None:
                for candidate in ("prompt", "text", "instruction", "content", "input", "question"):
                    if candidate in fieldnames:
                        col = candidate
                        break
                if col is None and len(fieldnames) == 1:
                    col = fieldnames[0]
            if col is None or col not in fieldnames:
                raise SystemExit(
                    f"Cannot find prompt column in {path!r} (columns: {fieldnames}). "
                    "Pass --prompt-column to specify it."
                )
            sys_col = None
            for candidate in ("system", "system_prompt", "system_instruction"):
                if candidate in fieldnames:
                    sys_col = candidate
                    break
            for row_no, row in enumerate(reader, 2):
                raw = (row.get(col) or "").strip()
                if not raw:
                    continue
                sys_val = (row.get(sys_col) or "").strip() if sys_col else ""
                entries.append(
                    PromptEntry(
                        prompt_id=len(entries) + 1,
                        text=raw,
                        system=sys_val or None,
                    )
                )
    except OSError as exc:
        raise SystemExit(f"Cannot read prompts CSV {path!r}: {exc}") from exc

    if not entries:
        raise SystemExit(f"No prompts found in {path!r}")
    return entries


def load_prompts(path: str, prompt_column: str | None = None) -> list[PromptEntry]:
    """Load prompts from .txt, .json, .jsonl, .csv, or stdin ('-')."""
    if path == "-":
        text = sys.stdin.read()
        return _prompts_from_text(text, "stdin")

    lower = path.lower()
    if lower.endswith(".csv"):
        return _prompts_from_csv(path, prompt_column)

    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            text = fh.read()
    except OSError as exc:
        raise SystemExit(f"Cannot read prompts file {path!r}: {exc}") from exc

    if lower.endswith(".jsonl"):
        return _prompts_from_jsonl(text, path)
    if lower.endswith(".json"):
        return _prompts_from_json(text, path)
    return _prompts_from_text(text, path)


def normalize_api_model(name: str) -> str:
    clean = name.strip()
    if clean.startswith("models/"):
        clean = clean[len("models/") :]
    if not clean:
        raise SystemExit("Model name must not be empty")
    return clean


def parse_models(value: str) -> list[ModelSpec]:
    """Parse comma-separated models; supports `label=api_model` aliases."""
    specs: list[ModelSpec] = []
    seen_labels: set[str] = set()
    for raw_chunk in value.split(","):
        chunk = raw_chunk.strip()
        if not chunk:
            continue
        if "=" in chunk:
            label_raw, api_raw = chunk.split("=", 1)
            label = normalize_api_model(label_raw)
            api_model = normalize_api_model(api_raw)
        else:
            label = normalize_api_model(chunk)
            api_model = label
        if label not in seen_labels:
            seen_labels.add(label)
            specs.append(ModelSpec(label=label, api_model=api_model))
    if not specs:
        raise SystemExit("--models must contain at least one model id")
    return specs


def load_env_file(path: str) -> None:
    """Load Gemini settings from a .env file without overriding os.environ."""
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            lines = fh.readlines()
    except OSError as exc:
        raise SystemExit(f"Cannot read env file {path!r}: {exc}") from exc

    allowed = set(KEY_ENV_VARS) | {"GEMINI_BASE_URL"}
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
        key = getpass.getpass("Google AI Studio API key (input hidden): ").strip()
        if key:
            return key
    env_names = ", ".join(KEY_ENV_VARS)
    raise SystemExit(f"No API key. Pass --api-key or set one of: {env_names}.")


def normalize_base_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if not base:
        raise SystemExit("--base-url must not be empty")
    for suffix in ("/v1beta", "/v1"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return base


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return max(0.0, min(seconds, 300.0))


def _api_error_message(body: str) -> tuple[str, str | None]:
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return body.strip()[:500] or "empty error response", None

    if not isinstance(data, dict):
        return str(data)[:500], None

    err = data.get("error")
    if isinstance(err, dict):
        message = err.get("message") or err.get("status")
        code = err.get("status") or err.get("code")
        if message:
            return str(message)[:500], str(code) if code is not None else None
    message = data.get("message")
    if message:
        return str(message)[:500], str(data.get("code")) if data.get("code") is not None else None
    return json.dumps(data, ensure_ascii=False)[:500], None


def _http_call(
    *,
    method: str,
    url: str,
    api_key: str,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = 120.0,
    retries: int = 5,
    backoff_base: float = 2.0,
    backoff_cap: float = 60.0,
) -> tuple[int, dict[str, str], bytes]:
    """Perform an HTTP request with retry/backoff for transient errors."""
    req_headers = {
        "x-goog-api-key": api_key,
        "User-Agent": "name-that-llm-gemini-batch/1.0",
    }
    if headers:
        req_headers.update(headers)

    last_error: ApiError | None = None
    for attempt in range(1, retries + 2):
        http_req = request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with request.urlopen(http_req, timeout=timeout) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, resp_headers, resp.read()
        except error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            message, code = _api_error_message(raw)
            detail = f"HTTP {exc.code}: {message}"
            if code and code not in detail:
                detail += f" ({code})"
            api_err = ApiError(
                detail,
                status=exc.code,
                retryable=exc.code in (408, 429) or 500 <= exc.code < 600,
                fatal=exc.code in (400, 401, 403, 404),
                retry_after=_parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None),
            )
            last_error = api_err
        except error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, TimeoutError):
                last_error = ApiError(f"request timed out after {timeout:g}s", retryable=True)
            else:
                last_error = ApiError(f"network error: {reason}", retryable=True)
        except TimeoutError:
            last_error = ApiError(f"request timed out after {timeout:g}s", retryable=True)
        except OSError as exc:
            last_error = ApiError(f"network error: {exc}", retryable=True)

        if last_error.fatal or not last_error.retryable or attempt > retries:
            raise last_error
        if last_error.retry_after is not None:
            delay = last_error.retry_after
        else:
            delay = min(backoff_cap, backoff_base * 2 ** (attempt - 1))
            delay *= 0.5 + random.random()
        time.sleep(delay)

    raise last_error or ApiError("HTTP request failed")


def _http_json(
    *,
    method: str,
    url: str,
    api_key: str,
    payload: dict | None = None,
    timeout: float = 120.0,
    retries: int = 5,
    backoff_base: float = 2.0,
    backoff_cap: float = 60.0,
) -> dict:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _, _, raw = _http_call(
        method=method,
        url=url,
        api_key=api_key,
        headers=headers,
        data=data,
        timeout=timeout,
        retries=retries,
        backoff_base=backoff_base,
        backoff_cap=backoff_cap,
    )
    text = raw.decode("utf-8", "replace").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ApiError(f"invalid JSON response: {text[:300]!r}", retryable=True) from exc
    if not isinstance(parsed, dict):
        raise ApiError(f"expected JSON object response, got {type(parsed).__name__}")
    return parsed


def upload_jsonl_file(
    *,
    base_url: str,
    api_key: str,
    file_path: str,
    display_name: str,
    timeout: float,
    retries: int,
) -> str:
    """Upload a JSONL file using Google Files API resumable upload protocol."""
    num_bytes = os.path.getsize(file_path)
    start_url = f"{base_url}/upload/v1beta/files"
    meta_body = json.dumps({"file": {"display_name": display_name}}, ensure_ascii=False).encode("utf-8")

    _, start_headers, _ = _http_call(
        method="POST",
        url=start_url,
        api_key=api_key,
        headers={
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(num_bytes),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
            "Content-Type": "application/json",
        },
        data=meta_body,
        timeout=timeout,
        retries=retries,
    )

    upload_url = start_headers.get("x-goog-upload-url")
    if not upload_url:
        raise ApiError("Files API upload start response missing X-Goog-Upload-URL header")
    upload_url = parse.urljoin(base_url + "/", upload_url.strip())

    granularity = DEFAULT_UPLOAD_CHUNK_BYTES
    raw_gran = start_headers.get("x-goog-upload-chunk-granularity")
    if raw_gran:
        try:
            parsed_gran = int(raw_gran)
            if parsed_gran > 0:
                granularity = parsed_gran
        except ValueError:
            pass
    chunk_size = max(granularity, (DEFAULT_UPLOAD_CHUNK_BYTES // granularity) * granularity)
    if chunk_size <= 0:
        chunk_size = DEFAULT_UPLOAD_CHUNK_BYTES

    final_raw = b""
    with open(file_path, "rb") as fh:
        offset = 0
        while True:
            chunk = fh.read(chunk_size)
            is_last = (offset + len(chunk)) >= num_bytes
            command = "upload, finalize" if is_last else "upload"
            _, _, resp_bytes = _http_call(
                method="POST",
                url=upload_url,
                api_key=api_key,
                headers={
                    "Content-Length": str(len(chunk)),
                    "X-Goog-Upload-Offset": str(offset),
                    "X-Goog-Upload-Command": command,
                },
                data=chunk,
                timeout=max(timeout, 300.0),
                retries=retries,
            )
            offset += len(chunk)
            if is_last:
                final_raw = resp_bytes
                break

    try:
        info = json.loads(final_raw.decode("utf-8", "replace"))
    except json.JSONDecodeError as exc:
        raise ApiError(f"invalid JSON from file upload finalize: {final_raw[:300]!r}") from exc

    file_obj = info.get("file") if isinstance(info.get("file"), dict) else info
    file_name = file_obj.get("name") if isinstance(file_obj, dict) else None
    if not isinstance(file_name, str) or not file_name:
        raise ApiError(f"File upload response missing file name: {info!r}")
    return file_name


def create_batch_job(
    *,
    base_url: str,
    api_key: str,
    api_model: str,
    input_file_name: str,
    display_name: str,
    timeout: float,
    retries: int,
) -> dict:
    url = f"{base_url}/v1beta/models/{parse.quote(api_model, safe='')}:batchGenerateContent"
    payload = {
        "batch": {
            "display_name": display_name,
            "input_config": {
                "file_name": input_file_name,
            },
        }
    }
    return _http_json(
        method="POST",
        url=url,
        api_key=api_key,
        payload=payload,
        timeout=timeout,
        retries=retries,
    )


def normalize_resource_name(name: str, prefix: str) -> str:
    clean = name.strip().lstrip("/")
    if not clean.startswith(prefix):
        clean = prefix + clean
    return clean


def get_batch_job(
    *,
    base_url: str,
    api_key: str,
    batch_name: str,
    timeout: float,
    retries: int,
) -> dict:
    resource = normalize_resource_name(batch_name, "batches/")
    url = f"{base_url}/v1beta/{resource}"
    return _http_json(
        method="GET",
        url=url,
        api_key=api_key,
        timeout=timeout,
        retries=retries,
    )


def cancel_batch_job(
    *,
    base_url: str,
    api_key: str,
    batch_name: str,
    timeout: float,
    retries: int,
) -> dict:
    resource = normalize_resource_name(batch_name, "batches/")
    url = f"{base_url}/v1beta/{resource}:cancel"
    return _http_json(
        method="POST",
        url=url,
        api_key=api_key,
        payload={},
        timeout=timeout,
        retries=retries,
    )


def delete_remote_file(
    *,
    base_url: str,
    api_key: str,
    file_name: str,
    timeout: float,
    retries: int,
) -> None:
    resource = normalize_resource_name(file_name, "files/")
    url = f"{base_url}/v1beta/{resource}"
    _http_call(
        method="DELETE",
        url=url,
        api_key=api_key,
        timeout=timeout,
        retries=retries,
    )


def list_available_models(
    *,
    base_url: str,
    api_key: str,
    timeout: float,
    retries: int,
) -> list[dict]:
    models: list[dict] = []
    page_token: str | None = None
    while True:
        query = {"pageSize": "100"}
        if page_token:
            query["pageToken"] = page_token
        url = f"{base_url}/v1beta/models?{parse.urlencode(query)}"
        data = _http_json(
            method="GET",
            url=url,
            api_key=api_key,
            timeout=timeout,
            retries=retries,
        )
        batch = data.get("models")
        if isinstance(batch, list):
            models.extend(m for m in batch if isinstance(m, dict))
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return models


def download_file_to_path(
    *,
    base_url: str,
    api_key: str,
    file_name: str,
    dest_path: str,
    timeout: float,
    retries: int,
) -> None:
    """Stream-download a remote Files API object to dest_path atomically."""
    resource = normalize_resource_name(file_name, "files/")
    url = f"{base_url}/download/v1beta/{resource}:download?alt=media"
    directory = os.path.dirname(dest_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    part_path = dest_path + ".part"

    last_error: ApiError | None = None
    for attempt in range(1, retries + 2):
        http_req = request.Request(
            url,
            headers={
                "x-goog-api-key": api_key,
                "User-Agent": "name-that-llm-gemini-batch/1.0",
            },
            method="GET",
        )
        try:
            with request.urlopen(http_req, timeout=max(timeout, 300.0)) as resp:
                with open(part_path, "wb") as out_fh:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        out_fh.write(buf)
            os.replace(part_path, dest_path)
            return
        except error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            message, code = _api_error_message(raw)
            detail = f"HTTP {exc.code}: {message}"
            if code and code not in detail:
                detail += f" ({code})"
            last_error = ApiError(
                detail,
                status=exc.code,
                retryable=exc.code in (408, 429) or 500 <= exc.code < 600,
                fatal=exc.code in (400, 401, 403, 404),
                retry_after=_parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None),
            )
        except (error.URLError, TimeoutError, OSError) as exc:
            last_error = ApiError(f"download error: {exc}", retryable=True)
        finally:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass

        if last_error.fatal or not last_error.retryable or attempt > retries:
            raise last_error
        delay = last_error.retry_after if last_error.retry_after is not None else min(60.0, 2.0 * 2 ** (attempt - 1))
        time.sleep(delay)

    raise last_error or ApiError("download failed")


def extract_batch_info(data: dict) -> dict:
    """Normalize batch job state, stats, responses_file, inline responses, and error."""
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    response = data.get("response") if isinstance(data.get("response"), dict) else {}
    dest = data.get("dest") if isinstance(data.get("dest"), dict) else {}
    meta_output = metadata.get("output") if isinstance(metadata.get("output"), dict) else {}
    top_output = data.get("output") if isinstance(data.get("output"), dict) else {}

    state = (
        metadata.get("state")
        or data.get("state")
        or (data.get("batch", {}).get("state") if isinstance(data.get("batch"), dict) else None)
    )
    done = bool(data.get("done"))

    err = data.get("error") or metadata.get("error")
    err_msg: str | None = None
    if isinstance(err, dict):
        code = err.get("code")
        msg = err.get("message") or err.get("status") or json.dumps(err, ensure_ascii=False)
        err_msg = f"[{code}] {msg}" if code is not None else str(msg)
    elif isinstance(err, str) and err.strip():
        err_msg = err.strip()

    responses_file = (
        response.get("responsesFile")
        or response.get("responses_file")
        or dest.get("responsesFile")
        or dest.get("responses_file")
        or dest.get("fileName")
        or dest.get("file_name")
        or meta_output.get("responsesFile")
        or meta_output.get("responses_file")
        or top_output.get("responsesFile")
        or top_output.get("responses_file")
    )

    inlined = (
        response.get("inlinedResponses")
        or response.get("inlined_responses")
        or dest.get("inlinedResponses")
        or dest.get("inlined_responses")
        or meta_output.get("inlinedResponses")
        or meta_output.get("inlined_responses")
    )
    if isinstance(inlined, dict):
        inlined = inlined.get("inlinedResponses") or inlined.get("inlined_responses")
    if not isinstance(inlined, list):
        inlined = None

    if not state:
        if done and err_msg:
            state = "BATCH_STATE_FAILED"
        elif done and (responses_file or inlined is not None):
            state = "BATCH_STATE_SUCCEEDED"
        elif done:
            state = "BATCH_STATE_SUCCEEDED"
        else:
            state = "BATCH_STATE_PENDING"

    stats = metadata.get("batchStats") or metadata.get("batch_stats") or data.get("batchStats") or {}
    if not isinstance(stats, dict):
        stats = {}

    return {
        "name": data.get("name"),
        "state": str(state),
        "done": done,
        "responses_file": responses_file if isinstance(responses_file, str) and responses_file else None,
        "inlined_responses": inlined,
        "stats": stats,
        "error": err_msg,
    }


def is_terminal_state(state: str, done: bool = False) -> bool:
    return state in SUCCEEDED_STATES or state in PARTIAL_STATES or state in FAILED_STATES or done


def is_collectible_state(state: str, responses_file: str | None, inlined: list | None) -> bool:
    if state in SUCCEEDED_STATES or state in PARTIAL_STATES:
        return True
    return bool(responses_file or inlined is not None)


def build_generation_config(args: argparse.Namespace) -> dict:
    cfg: dict = {}
    if args.temperature is not None:
        cfg["temperature"] = args.temperature
    if args.top_p is not None:
        cfg["topP"] = args.top_p
    if args.top_k is not None:
        cfg["topK"] = args.top_k
    if args.max_output_tokens is not None:
        cfg["maxOutputTokens"] = args.max_output_tokens
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.thinking_level is not None:
        cfg["thinkingConfig"] = {"thinkingLevel": args.thinking_level.upper()}
    elif args.thinking_budget is not None:
        cfg["thinkingConfig"] = {"thinkingBudget": args.thinking_budget}
    return cfg


def build_jsonl_line(
    entry: PromptEntry,
    default_system: str | None,
    generation_config: dict,
) -> bytes:
    req: dict = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": entry.text}],
            }
        ]
    }
    sys_text = entry.system if entry.system is not None else default_system
    if sys_text:
        req["systemInstruction"] = {"parts": [{"text": sys_text}]}
    if generation_config:
        req["generationConfig"] = generation_config
    line = json.dumps({"key": str(entry.prompt_id), "request": req}, ensure_ascii=False)
    return (line + "\n").encode("utf-8")


def chunk_entries(
    entries: list[PromptEntry],
    *,
    default_system: str | None,
    generation_config: dict,
    max_requests: int,
    max_bytes: int,
) -> list[tuple[list[PromptEntry], int]]:
    """Split prompt entries into chunks respecting request count and byte limits."""
    chunks: list[tuple[list[PromptEntry], int]] = []
    cur_entries: list[PromptEntry] = []
    cur_bytes = 0

    for entry in entries:
        line_len = len(build_jsonl_line(entry, default_system, generation_config))
        if cur_entries and (len(cur_entries) >= max_requests or cur_bytes + line_len > max_bytes):
            chunks.append((cur_entries, cur_bytes))
            cur_entries = []
            cur_bytes = 0
        cur_entries.append(entry)
        cur_bytes += line_len

    if cur_entries:
        chunks.append((cur_entries, cur_bytes))
    return chunks


def extract_response_text(response_obj: object) -> tuple[str | None, str | None]:
    """Return (text, error_message) from a GenerateContentResponse dict.

    Skips Gemini thinking parts (`part.get("thought") is True`).
    """
    if not isinstance(response_obj, dict):
        return None, "response is not a JSON object"

    candidates = response_obj.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = response_obj.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            return None, f"blocked by promptFeedback: {feedback.get('blockReason')}"
        return None, "response has no candidates"

    first = candidates[0] if isinstance(candidates[0], dict) else {}
    finish_reason = first.get("finishReason")
    content = first.get("content")
    if not isinstance(content, dict):
        return None, f"candidate has no content (finishReason={finish_reason})"

    parts = content.get("parts")
    if not isinstance(parts, list):
        return None, f"candidate content has no parts (finishReason={finish_reason})"

    text_chunks: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            continue
        text = part.get("text")
        if isinstance(text, str):
            text_chunks.append(text)

    combined = "".join(text_chunks).strip()
    if not combined:
        return None, f"empty text response (finishReason={finish_reason})"
    return combined, None


def extract_row_error(row: dict) -> tuple[str, str] | None:
    """Return (status_code, message) if a batch result line represents an error."""
    err = row.get("error")
    if isinstance(err, dict) and err:
        code = err.get("code")
        msg = err.get("message") or err.get("status") or json.dumps(err, ensure_ascii=False)
        return (str(code) if code is not None else ""), str(msg)[:500]
    if isinstance(err, str) and err.strip():
        return "", err.strip()[:500]

    status = row.get("status")
    if isinstance(status, dict) and status:
        code = status.get("code")
        # gRPC status code 0 means OK.
        if code not in (None, 0, "0", "OK"):
            msg = status.get("message") or json.dumps(status, ensure_ascii=False)
            return str(code), str(msg)[:500]
    return None


def parse_prompt_id_key(raw_key: object) -> int | None:
    if isinstance(raw_key, int):
        return raw_key
    if isinstance(raw_key, str):
        clean = raw_key.strip()
        if clean.isdigit():
            return int(clean)
        m = re.fullmatch(r"p(\d+)", clean)
        if m:
            return int(m.group(1))
    return None


def read_done_pairs(path: str) -> set[tuple[int, str]]:
    _bump_csv_field_limit()
    done: set[tuple[int, str]] = set()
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
            try:
                prompt_id = int(row[0])
            except ValueError as exc:
                raise SystemExit(f"Bad prompt_id in {path!r} line {row_no}: {row[0]!r}") from exc
            model = row[1]
            if row[2]:
                done.add((prompt_id, model))
    return done


def load_json_file(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read {path!r}: {exc}") from exc
    return data if isinstance(data, dict) else None


def write_json_atomic(path: str, payload: dict) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(temp_path, path)


def check_manifest(manifest: dict | None, entries: list[PromptEntry], path: str) -> None:
    if not manifest:
        return
    old_prompts = manifest.get("prompts")
    if not isinstance(old_prompts, list):
        return
    prompts = [e.text for e in entries]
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


def load_jobs_state(path: str) -> dict:
    data = load_json_file(path)
    if not data or not isinstance(data.get("jobs"), list):
        return {"version": 1, "created_at": utc_now(), "updated_at": utc_now(), "jobs": []}
    return data


def save_jobs_state(path: str, jobs_state: dict) -> None:
    jobs_state["updated_at"] = utc_now()
    write_json_atomic(path, jobs_state)


def format_stats(stats: dict) -> str:
    if not stats:
        return ""
    total = stats.get("requestCount") or stats.get("request_count")
    ok = stats.get("successfulRequestCount") or stats.get("successful_request_count")
    fail = stats.get("failedRequestCount") or stats.get("failed_request_count")
    pending = stats.get("pendingRequestCount") or stats.get("pending_request_count")
    parts = []
    if total is not None:
        parts.append(f"total={total}")
    if ok is not None:
        parts.append(f"ok={ok}")
    if fail is not None:
        parts.append(f"fail={fail}")
    if pending is not None:
        parts.append(f"pending={pending}")
    return " (" + ", ".join(parts) + ")" if parts else ""


def ingest_result_items(
    *,
    items: list[dict],
    job: dict,
    done: set[tuple[int, str]],
    out_writer: csv.writer,
    out_fh,
    err_writer: csv.writer,
    err_fh,
) -> tuple[int, int, int]:
    """Ingest parsed batch result dicts into output CSV and errors CSV.

    Returns (written, skipped_already_done, failed).
    """
    model = job["model"]
    batch_name = job["batch_name"]
    expected_ids = [int(pid) for pid in job.get("prompt_ids", [])]
    seen_ids: set[int] = set()

    written = 0
    skipped = 0
    failed = 0

    for idx, row in enumerate(items):
        if not isinstance(row, dict):
            continue
        prompt_id = parse_prompt_id_key(row.get("key"))
        if prompt_id is None and idx < len(expected_ids):
            prompt_id = expected_ids[idx]
        if prompt_id is None:
            err_writer.writerow(["", model, batch_name, "", f"missing/unparseable key in result #{idx + 1}"])
            failed += 1
            continue

        seen_ids.add(prompt_id)
        if (prompt_id, model) in done:
            skipped += 1
            continue

        row_err = extract_row_error(row)
        if row_err is not None:
            status_code, message = row_err
            err_writer.writerow([prompt_id, model, batch_name, status_code, message])
            failed += 1
            continue

        text, text_err = extract_response_text(row.get("response"))
        if text_err is not None or text is None:
            err_writer.writerow([prompt_id, model, batch_name, "", text_err or "empty response"])
            failed += 1
            continue

        out_writer.writerow([prompt_id, model, text])
        done.add((prompt_id, model))
        written += 1

    # Record any expected prompts that never appeared in the output file.
    for prompt_id in expected_ids:
        if prompt_id not in seen_ids and (prompt_id, model) not in done:
            err_writer.writerow([prompt_id, model, batch_name, "", "missing from batch output"])
            failed += 1

    out_fh.flush()
    err_fh.flush()
    return written, skipped, failed


def ingest_job(
    *,
    job: dict,
    info: dict,
    base_url: str,
    api_key: str,
    done: set[tuple[int, str]],
    out_writer: csv.writer,
    out_fh,
    err_writer: csv.writer,
    err_fh,
    keep_jsonl_dir: str | None,
    cleanup_remote_files: bool,
    timeout: float,
    retries: int,
) -> tuple[int, int, int]:
    """Download (if file-based) and ingest a completed batch job."""
    responses_file = info.get("responses_file") or job.get("responses_file")
    inlined = info.get("inlined_responses")

    items: list[dict] = []
    if responses_file:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{job['model']}_{job['batch_name']}")
        if keep_jsonl_dir:
            os.makedirs(keep_jsonl_dir, exist_ok=True)
            local_path = os.path.join(keep_jsonl_dir, f"{safe_name}.responses.jsonl")
            remove_after = False
        else:
            fd, local_path = tempfile.mkstemp(prefix="gemini_batch_resp_", suffix=".jsonl")
            os.close(fd)
            remove_after = True

        try:
            download_file_to_path(
                base_url=base_url,
                api_key=api_key,
                file_name=responses_file,
                dest_path=local_path,
                timeout=timeout,
                retries=retries,
            )
            with open(local_path, "r", encoding="utf-8", errors="replace") as fh:
                for line_no, raw in enumerate(fh, 1):
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        err_writer.writerow(
                            ["", job["model"], job["batch_name"], "", f"bad JSON on output line {line_no}: {exc}"]
                        )
                        continue
                    if isinstance(obj, dict):
                        items.append(obj)
        finally:
            if remove_after and os.path.exists(local_path):
                try:
                    os.remove(local_path)
                except OSError:
                    pass
    elif inlined is not None:
        items = [x for x in inlined if isinstance(x, dict)]
    else:
        raise ApiError(f"Batch {job['batch_name']} completed without responsesFile or inlinedResponses")

    written, skipped, failed = ingest_result_items(
        items=items,
        job=job,
        done=done,
        out_writer=out_writer,
        out_fh=out_fh,
        err_writer=err_writer,
        err_fh=err_fh,
    )

    if cleanup_remote_files:
        for remote_name in (responses_file,):
            if remote_name:
                try:
                    delete_remote_file(
                        base_url=base_url,
                        api_key=api_key,
                        file_name=remote_name,
                        timeout=timeout,
                        retries=2,
                    )
                except ApiError as exc:
                    print(f"Warning: could not delete remote file {remote_name}: {exc}", file=sys.stderr)

    return written, skipped, failed


def refresh_and_collect_jobs(
    *,
    jobs_state: dict,
    jobs_path: str,
    base_url: str,
    api_key: str,
    done: set[tuple[int, str]],
    out_writer: csv.writer,
    out_fh,
    err_writer: csv.writer,
    err_fh,
    keep_jsonl_dir: str | None,
    cleanup_remote_files: bool,
    timeout: float,
    retries: int,
    quiet: bool,
) -> tuple[int, int, int, int]:
    """Poll all un-ingested jobs once and ingest any that have succeeded.

    Returns (pending_count, total_written, total_failed_items, failed_jobs).
    """
    pending_count = 0
    total_written = 0
    total_failed_items = 0
    failed_jobs = 0

    for job in jobs_state["jobs"]:
        if job.get("ingested"):
            continue
        state = str(job.get("state") or "")
        if state in FAILED_STATES and not job.get("responses_file"):
            continue

        batch_name = job["batch_name"]
        try:
            raw = get_batch_job(
                base_url=base_url,
                api_key=api_key,
                batch_name=batch_name,
                timeout=timeout,
                retries=retries,
            )
        except ApiError as exc:
            print(f"Warning: failed to poll {batch_name} ({job['model']}): {exc}", file=sys.stderr)
            pending_count += 1
            continue

        info = extract_batch_info(raw)
        job["state"] = info["state"]
        job["done"] = info["done"]
        job["stats"] = info["stats"]
        job["updated_at"] = utc_now()
        if info["responses_file"]:
            job["responses_file"] = info["responses_file"]
        if info["error"]:
            job["error"] = info["error"]

        state = info["state"]
        if is_terminal_state(state, info["done"]):
            if is_collectible_state(state, info["responses_file"], info["inlined_responses"]):
                written, skipped, failed = ingest_job(
                    job=job,
                    info=info,
                    base_url=base_url,
                    api_key=api_key,
                    done=done,
                    out_writer=out_writer,
                    out_fh=out_fh,
                    err_writer=err_writer,
                    err_fh=err_fh,
                    keep_jsonl_dir=keep_jsonl_dir,
                    cleanup_remote_files=cleanup_remote_files,
                    timeout=timeout,
                    retries=retries,
                )
                job["ingested"] = True
                job["ingested_at"] = utc_now()
                job["ingested_counts"] = {
                    "written": written,
                    "skipped": skipped,
                    "failed": failed,
                }
                total_written += written
                total_failed_items += failed
                print(
                    f"[COLLECTED] {job['model']} | {batch_name} | state={state} "
                    f"| wrote={written}, skipped={skipped}, failed={failed}"
                )
            else:
                failed_jobs += 1
                err_detail = info["error"] or f"batch ended with state {state}"
                print(
                    f"[FAILED]    {job['model']} | {batch_name} | state={state} | {err_detail}",
                    file=sys.stderr,
                )
            save_jobs_state(jobs_path, jobs_state)
        else:
            pending_count += 1
            if not quiet:
                print(f"[POLL]      {job['model']} | {batch_name} | state={state}{format_stats(info['stats'])}")

    save_jobs_state(jobs_path, jobs_state)
    return pending_count, total_written, total_failed_items, failed_jobs


def run_list_models(args: argparse.Namespace) -> int:
    api_key = resolve_api_key(args.api_key)
    base_url = normalize_base_url(args.base_url)
    models = list_available_models(
        base_url=base_url,
        api_key=api_key,
        timeout=args.timeout,
        retries=args.retries,
    )
    matched = []
    for m in models:
        name = str(m.get("name") or "")
        methods = m.get("supportedGenerationMethods") or []
        if "gemini" in name.lower():
            matched.append((name, methods))
    if not matched:
        print("No Gemini models returned by /v1beta/models.")
        return 0
    print(f"Found {len(matched)} Gemini model(s) on {base_url}:")
    for name, methods in sorted(matched):
        clean = name[len("models/") :] if name.startswith("models/") else name
        batch_flag = "batchGenerateContent" in methods or "generateContent" in methods
        marker = "*" if "flash" in clean.lower() else " "
        methods_str = ", ".join(str(x) for x in methods) if isinstance(methods, list) else ""
        print(f"  {marker} {clean:36s}  methods=[{methods_str}]" + ("" if batch_flag else " (no generateContent)"))
    return 0


def run_status(args: argparse.Namespace) -> int:
    out_path = os.path.abspath(args.out)
    jobs_path = sidecar_path(out_path, ".jobs.json")
    if not os.path.exists(jobs_path):
        print(f"No jobs file found at {jobs_path}")
        return 0
    jobs_state = load_jobs_state(jobs_path)
    jobs = jobs_state.get("jobs", [])
    if not jobs:
        print(f"No jobs recorded in {jobs_path}")
        return 0

    api_key = resolve_api_key(args.api_key)
    base_url = normalize_base_url(args.base_url)

    print(f"Jobs file: {jobs_path} ({len(jobs)} job(s))")
    for job in jobs:
        batch_name = job["batch_name"]
        state = str(job.get("state") or "")
        stats = job.get("stats") or {}
        if not job.get("ingested") and state not in FAILED_STATES:
            try:
                raw = get_batch_job(
                    base_url=base_url,
                    api_key=api_key,
                    batch_name=batch_name,
                    timeout=args.timeout,
                    retries=args.retries,
                )
                info = extract_batch_info(raw)
                job["state"] = info["state"]
                job["done"] = info["done"]
                job["stats"] = info["stats"]
                job["updated_at"] = utc_now()
                if info["responses_file"]:
                    job["responses_file"] = info["responses_file"]
                if info["error"]:
                    job["error"] = info["error"]
                state = info["state"]
                stats = info["stats"]
            except ApiError as exc:
                print(f"  {job['model']:20s} | {batch_name} | poll error: {exc}", file=sys.stderr)
                continue
        ingested_tag = "ingested" if job.get("ingested") else "pending-ingest"
        print(
            f"  {job['model']:20s} | {batch_name:28s} | {state:24s} | "
            f"prompts={len(job.get('prompt_ids', [])):<6d} | {ingested_tag}{format_stats(stats)}"
        )
    save_jobs_state(jobs_path, jobs_state)
    return 0


def run_cancel(args: argparse.Namespace) -> int:
    out_path = os.path.abspath(args.out)
    jobs_path = sidecar_path(out_path, ".jobs.json")
    if not os.path.exists(jobs_path):
        print(f"No jobs file found at {jobs_path}")
        return 0
    jobs_state = load_jobs_state(jobs_path)
    api_key = resolve_api_key(args.api_key)
    base_url = normalize_base_url(args.base_url)

    cancelled = 0
    for job in jobs_state.get("jobs", []):
        if job.get("ingested") or job.get("state") in FAILED_STATES or job.get("state") in SUCCEEDED_STATES:
            continue
        batch_name = job["batch_name"]
        try:
            cancel_batch_job(
                base_url=base_url,
                api_key=api_key,
                batch_name=batch_name,
                timeout=args.timeout,
                retries=args.retries,
            )
            job["state"] = "BATCH_STATE_CANCELLED"
            job["updated_at"] = utc_now()
            cancelled += 1
            print(f"Cancelled {job['model']} | {batch_name}")
        except ApiError as exc:
            print(f"Failed to cancel {batch_name}: {exc}", file=sys.stderr)
    save_jobs_state(jobs_path, jobs_state)
    print(f"Cancelled {cancelled} active job(s).")
    return 0


def _active_covered_pairs(jobs_state: dict) -> set[tuple[int, str]]:
    """Pairs covered by an un-ingested, non-failed batch job."""
    covered: set[tuple[int, str]] = set()
    for job in jobs_state.get("jobs", []):
        if job.get("ingested"):
            continue
        state = str(job.get("state") or "")
        if state in FAILED_STATES:
            continue
        model = str(job.get("model") or "")
        for pid in job.get("prompt_ids", []):
            covered.add((int(pid), model))
    return covered


def run(args: argparse.Namespace) -> int:
    if args.list_models:
        return run_list_models(args)
    if args.status:
        return run_status(args)
    if args.cancel:
        return run_cancel(args)

    out_path = os.path.abspath(args.out)
    errors_path = sidecar_path(out_path, ".errors.csv")
    manifest_path = sidecar_path(out_path, ".manifest.json")
    jobs_path = sidecar_path(out_path, ".jobs.json")
    base_url = normalize_base_url(args.base_url)
    model_specs = parse_models(args.models)
    generation_config = build_generation_config(args)
    max_batch_bytes = int(args.max_batch_mb * 1024 * 1024)

    entries: list[PromptEntry] = []
    all_count = 0
    if not args.collect_only:
        if not args.prompts:
            raise SystemExit("--prompts is required unless --collect-only, --status, --cancel, or --list-models is set")
        all_entries = load_prompts(args.prompts, prompt_column=args.prompt_column)
        all_count = len(all_entries)
        entries = all_entries[: args.limit] if args.limit else all_entries
    elif args.prompts:
        all_entries = load_prompts(args.prompts, prompt_column=args.prompt_column)
        all_count = len(all_entries)
        entries = all_entries[: args.limit] if args.limit else all_entries

    if args.dry_run:
        done = set() if args.force or not os.path.exists(out_path) else read_done_pairs(out_path)
        jobs_state = {"jobs": []} if args.force else load_jobs_state(jobs_path)
        covered = _active_covered_pairs(jobs_state)
        print(f"Prompts:  {len(entries)} of {all_count} (from {args.prompts})")
        models_str = ", ".join(
            f"{m.label} (api: {m.api_model})" if m.label != m.api_model else m.label
            for m in model_specs
        )
        print(f"Models:   {models_str}")
        print(f"Base URL: {base_url}")
        print(f"Output:   {out_path}")
        if generation_config:
            print(f"GenCfg:   {json.dumps(generation_config, ensure_ascii=False)}")
        total_missing = 0
        total_chunks = 0
        unique_uploads: dict[str, int] = {}
        for spec in model_specs:
            missing = [
                e for e in entries if (e.prompt_id, spec.label) not in done and (e.prompt_id, spec.label) not in covered
            ]
            chunks = chunk_entries(
                missing,
                default_system=args.system,
                generation_config=generation_config,
                max_requests=args.max_requests_per_batch,
                max_bytes=max_batch_bytes,
            )
            total_missing += len(missing)
            total_chunks += len(chunks)
            for chunk_list, byte_size in chunks:
                sig = hashlib.sha256(",".join(str(e.prompt_id) for e in chunk_list).encode("ascii")).hexdigest()[:16]
                unique_uploads[sig] = byte_size
            print(
                f"  - {spec.label}: pending={len(missing)}, already_done="
                f"{sum(1 for e in entries if (e.prompt_id, spec.label) in done)}, "
                f"in_flight={sum(1 for e in entries if (e.prompt_id, spec.label) in covered)}, "
                f"new_batches={len(chunks)}"
            )
        print(
            f"Planned:  {total_missing} request(s) across {total_chunks} batch job(s), "
            f"{len(unique_uploads)} unique JSONL upload(s) ({format_bytes(sum(unique_uploads.values()))})"
        )
        return 0

    api_key = resolve_api_key(args.api_key)

    manifest = None if args.force else load_json_file(manifest_path)
    if entries:
        check_manifest(manifest, entries, manifest_path)

    done: set[tuple[int, str]] = set()
    if os.path.exists(out_path) and not args.force:
        done = read_done_pairs(out_path)
    elif args.force:
        if os.path.exists(out_path):
            with open(out_path, "w", encoding="utf-8", newline=""):
                pass
        if os.path.exists(errors_path):
            with open(errors_path, "w", encoding="utf-8", newline=""):
                pass
        if os.path.exists(jobs_path):
            os.remove(jobs_path)

    jobs_state = {"version": 1, "created_at": utc_now(), "updated_at": utc_now(), "jobs": []} if args.force else load_jobs_state(jobs_path)

    if entries:
        created_at = (manifest or {}).get("created_at") or utc_now()
        manifest_models = [m.label for m in model_specs]
        old_models = (manifest or {}).get("models")
        if isinstance(old_models, list):
            for model_name in old_models:
                if isinstance(model_name, str) and model_name and model_name not in manifest_models:
                    manifest_models.append(model_name)
        write_json_atomic(
            manifest_path,
            {
                "version": 1,
                "prompts_file": os.path.abspath(args.prompts) if args.prompts != "-" else "-",
                "prompt_count": len(entries),
                "source_prompt_count": all_count,
                "models": manifest_models,
                "created_at": created_at,
                "updated_at": utc_now(),
                "prompts": [e.text for e in entries],
            },
        )

    directory = os.path.dirname(out_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    out_is_new = not os.path.exists(out_path) or os.path.getsize(out_path) == 0
    err_is_new = not os.path.exists(errors_path) or os.path.getsize(errors_path) == 0
    out_fh = open(out_path, "a", encoding="utf-8", newline="")
    err_fh = open(errors_path, "a", encoding="utf-8", newline="")
    out_writer = csv.writer(out_fh)
    err_writer = csv.writer(err_fh)
    if out_is_new:
        out_writer.writerow(CSV_FIELDS)
        out_fh.flush()
    if err_is_new:
        err_writer.writerow(ERROR_FIELDS)
        err_fh.flush()

    started = time.monotonic()
    total_written = 0
    total_failed_items = 0
    total_failed_jobs = 0
    submitted_jobs = 0
    uploaded_files_for_cleanup: list[str] = []

    try:
        # Step 1: First refresh any previously submitted un-ingested jobs.
        if any(not j.get("ingested") and j.get("state") not in FAILED_STATES for j in jobs_state["jobs"]):
            print("Checking previously submitted batch jobs...")
            _, wrote, fail_items, fail_jobs = refresh_and_collect_jobs(
                jobs_state=jobs_state,
                jobs_path=jobs_path,
                base_url=base_url,
                api_key=api_key,
                done=done,
                out_writer=out_writer,
                out_fh=out_fh,
                err_writer=err_writer,
                err_fh=err_fh,
                keep_jsonl_dir=args.keep_jsonl_dir,
                cleanup_remote_files=args.cleanup_remote_files,
                timeout=args.timeout,
                retries=args.retries,
                quiet=args.quiet,
            )
            total_written += wrote
            total_failed_items += fail_items
            total_failed_jobs += fail_jobs

        # Step 2: Submit new batch jobs for any remaining missing (prompt_id, model) pairs.
        if not args.collect_only:
            covered = _active_covered_pairs(jobs_state)
            # Deduplicate file uploads across models sharing the exact same prompt chunk.
            upload_cache: dict[str, str] = {}
            run_tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

            for spec in model_specs:
                missing = [
                    e
                    for e in entries
                    if (e.prompt_id, spec.label) not in done and (e.prompt_id, spec.label) not in covered
                ]
                if not missing:
                    continue
                chunks = chunk_entries(
                    missing,
                    default_system=args.system,
                    generation_config=generation_config,
                    max_requests=args.max_requests_per_batch,
                    max_bytes=max_batch_bytes,
                )
                for chunk_idx, (chunk_list, byte_size) in enumerate(chunks, 1):
                    ids = [e.prompt_id for e in chunk_list]
                    chunk_sig = hashlib.sha256(",".join(str(pid) for pid in ids).encode("ascii")).hexdigest()[:16]

                    input_file_name = upload_cache.get(chunk_sig)
                    if input_file_name is None:
                        if args.keep_jsonl_dir:
                            os.makedirs(args.keep_jsonl_dir, exist_ok=True)
                            jsonl_path = os.path.join(
                                args.keep_jsonl_dir, f"batch_input_{run_tag}_{chunk_sig}.jsonl"
                            )
                            remove_local = False
                        else:
                            fd, jsonl_path = tempfile.mkstemp(prefix="gemini_batch_in_", suffix=".jsonl")
                            os.close(fd)
                            remove_local = True

                        try:
                            with open(jsonl_path, "wb") as jf:
                                for entry in chunk_list:
                                    jf.write(build_jsonl_line(entry, args.system, generation_config))
                            display_file = f"name-llm-input-{run_tag}-{chunk_sig}"
                            print(
                                f"[UPLOAD]    {len(chunk_list)} prompt(s) ({format_bytes(byte_size)}) -> Files API ..."
                            )
                            input_file_name = upload_jsonl_file(
                                base_url=base_url,
                                api_key=api_key,
                                file_path=jsonl_path,
                                display_name=display_file,
                                timeout=args.timeout,
                                retries=args.retries,
                            )
                            upload_cache[chunk_sig] = input_file_name
                            uploaded_files_for_cleanup.append(input_file_name)
                            print(f"[UPLOADED]  {input_file_name}")
                        finally:
                            if remove_local and os.path.exists(jsonl_path):
                                try:
                                    os.remove(jsonl_path)
                                except OSError:
                                    pass
                    else:
                        print(f"[REUSE]     Reusing uploaded input {input_file_name} for {spec.label}")

                    display_job = f"{args.display_name_prefix}-{spec.label}-c{chunk_idx}-{run_tag}"
                    created = create_batch_job(
                        base_url=base_url,
                        api_key=api_key,
                        api_model=spec.api_model,
                        input_file_name=input_file_name,
                        display_name=display_job,
                        timeout=args.timeout,
                        retries=args.retries,
                    )
                    info = extract_batch_info(created)
                    batch_name = info["name"]
                    if not isinstance(batch_name, str) or not batch_name:
                        raise ApiError(f"batchGenerateContent response missing job name: {created!r}")

                    job_record = {
                        "batch_name": batch_name,
                        "model": spec.label,
                        "api_model": spec.api_model,
                        "chunk_index": chunk_idx,
                        "input_file_name": input_file_name,
                        "prompt_ids": ids,
                        "state": info["state"],
                        "done": info["done"],
                        "stats": info["stats"],
                        "responses_file": info["responses_file"],
                        "error": info["error"],
                        "created_at": utc_now(),
                        "updated_at": utc_now(),
                        "ingested": False,
                    }
                    jobs_state["jobs"].append(job_record)
                    save_jobs_state(jobs_path, jobs_state)
                    submitted_jobs += 1
                    print(
                        f"[SUBMITTED] {spec.label} (api: {spec.api_model}) | {batch_name} "
                        f"| prompts={len(ids)} | state={info['state']}"
                    )

        # Check if anything is still active / waiting for collection.
        active_exists = any(
            not j.get("ingested") and j.get("state") not in FAILED_STATES for j in jobs_state["jobs"]
        )

        if not active_exists:
            if submitted_jobs == 0 and total_written == 0:
                print("Nothing to do; all requested rows already exist (or no active jobs).")
            return 0 if total_failed_jobs == 0 else 1

        if args.submit_only:
            print()
            print(f"Submitted {submitted_jobs} new batch job(s). State saved to {jobs_path}")
            print("Run again with --status to check progress or --collect-only to wait and collect results.")
            return 0

        # Step 3: Poll until all active jobs complete and are ingested.
        print(f"\nPolling active batch jobs every {args.poll_interval:g}s (Ctrl+C to detach safely)...")
        while True:
            pending, wrote, fail_items, fail_jobs = refresh_and_collect_jobs(
                jobs_state=jobs_state,
                jobs_path=jobs_path,
                base_url=base_url,
                api_key=api_key,
                done=done,
                out_writer=out_writer,
                out_fh=out_fh,
                err_writer=err_writer,
                err_fh=err_fh,
                keep_jsonl_dir=args.keep_jsonl_dir,
                cleanup_remote_files=args.cleanup_remote_files,
                timeout=args.timeout,
                retries=args.retries,
                quiet=args.quiet,
            )
            total_written += wrote
            total_failed_items += fail_items
            total_failed_jobs += fail_jobs
            if pending == 0:
                break
            time.sleep(args.poll_interval)

        # Cleanup uploaded input files only after all jobs using them have finished.
        if args.cleanup_remote_files and uploaded_files_for_cleanup:
            for file_name in uploaded_files_for_cleanup:
                still_in_use = any(
                    not j.get("ingested")
                    and j.get("state") not in FAILED_STATES
                    and j.get("input_file_name") == file_name
                    for j in jobs_state["jobs"]
                )
                if not still_in_use:
                    try:
                        delete_remote_file(
                            base_url=base_url,
                            api_key=api_key,
                            file_name=file_name,
                            timeout=args.timeout,
                            retries=2,
                        )
                    except ApiError as exc:
                        print(f"Warning: could not delete remote input file {file_name}: {exc}", file=sys.stderr)
    finally:
        out_fh.close()
        err_fh.close()

    elapsed = time.monotonic() - started
    print()
    print(f"Wrote {total_written} row(s) to {out_path}")
    if total_failed_items:
        print(f"Failed {total_failed_items} item(s); see {errors_path}")
    if total_failed_jobs:
        print(f"Failed {total_failed_jobs} batch job(s); rerun to resubmit missing prompts.", file=sys.stderr)
    print(f"Jobs log: {jobs_path}")
    print(f"Elapsed {format_duration(elapsed)}")
    return 0 if total_failed_jobs == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate one response per prompt per Gemini Flash model using Google AI Studio "
            "Batch Mode (:batchGenerateContent) and save prompt_id,model,response rows to CSV."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--prompts",
        default=None,
        help="Prompt file (.txt one per line, .json, .jsonl, .csv) or '-' for stdin",
    )
    parser.add_argument(
        "--prompt-column",
        default=None,
        help="Column name when --prompts is a .csv file (auto-detects prompt/text/instruction/content)",
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output CSV path")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help=(
            "Comma-separated model ids (supports label=api_model mapping, e.g. "
            "gemini-3.6-flash=gemini-3.6-flash-preview)"
        ),
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=f"Google AI Studio API key; defaults to ${KEY_ENV_VARS[0]} / ${KEY_ENV_VARS[1]} or prompt",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("GEMINI_BASE_URL") or DEFAULT_BASE_URL,
        help="Gemini API base URL (env: GEMINI_BASE_URL)",
    )

    # Batch & polling options
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=30.0,
        help="Seconds between batch status polls",
    )
    parser.add_argument(
        "--max-requests-per-batch",
        type=int,
        default=DEFAULT_MAX_REQUESTS_PER_BATCH,
        help="Split into multiple batch jobs when a model exceeds this many requests",
    )
    parser.add_argument(
        "--max-batch-mb",
        type=float,
        default=DEFAULT_MAX_BATCH_MB,
        help="Maximum JSONL payload size per batch job in MiB (Gemini Files API max is 2048 MiB)",
    )
    parser.add_argument(
        "--display-name-prefix",
        default="name-llm-batch",
        help="Prefix for Gemini batch job display names",
    )
    parser.add_argument(
        "--keep-jsonl-dir",
        default=None,
        help="Optional directory to keep uploaded request JSONL and downloaded response JSONL files",
    )
    parser.add_argument(
        "--cleanup-remote-files",
        action="store_true",
        help="Delete uploaded input and output files from Google Files API after collection",
    )

    # Generation config options (omitted when None so AI Studio defaults apply)
    parser.add_argument("--system", default=None, help="Optional default system instruction")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (default: API default)")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling topP")
    parser.add_argument("--top-k", type=int, default=None, help="Top-K sampling")
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Optional maxOutputTokens (left unset by default to avoid truncating thinking models)",
    )
    parser.add_argument(
        "--thinking-level",
        choices=THINKING_LEVELS,
        default=None,
        help="Optional Gemini 3.x thinkingLevel (minimal, low, medium, high, xhigh)",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Optional thinkingBudget token count (mutually exclusive with --thinking-level)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed")

    # Execution modes
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N prompts")
    parser.add_argument("--force", action="store_true", help="Overwrite output, manifest, and jobs state")
    parser.add_argument("--dry-run", action="store_true", help="Show planned batches and exit without API calls")
    parser.add_argument(
        "--submit-only",
        "--no-wait",
        dest="submit_only",
        action="store_true",
        help="Upload and submit batch jobs, save .jobs.json, and exit without waiting",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Do not submit new jobs; wait for and collect existing jobs in .jobs.json",
    )
    parser.add_argument("--status", action="store_true", help="Check status of jobs in .jobs.json and exit")
    parser.add_argument("--cancel", action="store_true", help="Cancel all active jobs in .jobs.json and exit")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available Gemini models on Google AI Studio and exit",
    )

    # HTTP resilience
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds")
    parser.add_argument("--retries", type=int, default=5, help="Retries for transient HTTP/network failures")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-poll lines while waiting")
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

    if args.thinking_level is not None and args.thinking_budget is not None:
        parser.error("--thinking-level and --thinking-budget are mutually exclusive")
    if args.poll_interval <= 0:
        parser.error("--poll-interval must be positive")
    if args.max_requests_per_batch < 1:
        parser.error("--max-requests-per-batch must be at least 1")
    if args.max_batch_mb <= 0:
        parser.error("--max-batch-mb must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.temperature is not None and args.temperature < 0:
        parser.error("--temperature must be non-negative")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if args.max_output_tokens is not None and args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be at least 1")
    if args.thinking_budget is not None and args.thinking_budget < 0:
        parser.error("--thinking-budget must be non-negative")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.retries < 0:
        parser.error("--retries must be non-negative")

    try:
        return run(args)
    except KeyboardInterrupt:
        print(
            "\nDetached cleanly. Submitted batch jobs stay saved in .jobs.json; "
            "rerun (or use --collect-only) to resume polling and collect results.",
            file=sys.stderr,
        )
        return 130
    except ApiError as exc:
        print(f"API error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
