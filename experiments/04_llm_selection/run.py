import argparse
import hashlib
from contextlib import nullcontext
import getpass
import re
import shutil
import subprocess
import sys
import json
import os
import random
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

from prepare import HERE, ROOT, digest, read_rows, file_digest


def payload(spec, prompt):
    data = {"model": spec["model"], **spec["parameters"], "stream": True}
    if spec["protocol"] == "responses":
        data["input"] = [{"role": "user", "content": prompt}]
    elif spec["protocol"] == "chat":
        data["messages"] = [{"role": "user", "content": prompt}]
    else:
        raise ValueError("Unknown API protocol")
    return data


def text_chunk(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(x.get("text", "") for x in content if x.get("type") == "text")
    return ""


def stream_result(lines, protocol, started):

    pieces, usage, model, finish, first_ms = [], None, None, None, None
    reasoning_seen = False
    done = False
    api_provider = None
    for line in lines:
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if raw == "[DONE]":
            done = True
            break
        if not raw:
            continue
        event = json.loads(raw)
        if event.get("error") or event.get("type") in {"error", "response.failed"}:
            raise RuntimeError("Provider reported stream error")
        delta = ""
        if protocol == "responses":
            kind = event.get("type")
            if kind == "response.output_text.delta":
                delta = event.get("delta", "")
            elif kind in {"response.completed", "response.incomplete", "response.created"}:
                response = event["response"]
                usage = response.get("usage") or usage
                model = response.get("model") or model
                if kind != "response.created":
                    done = True
                    finish = response.get("status", kind)
                    if kind == "response.incomplete":
                        finish = "incomplete:" + (response.get("incomplete_details") or {}).get("reason", "unknown")
            elif kind and "reasoning" in kind:
                reasoning_seen = True
        else:
            model = event.get("model") or model
            api_provider = event.get("provider") or api_provider
            usage = event.get("usage") or usage
            choices = event.get("choices") or []
            if choices:
                choice = choices[0]
                data = choice.get("delta") or {}
                content = data.get("content")
                delta = text_chunk(content)
                reasoning_seen |= bool(data.get("reasoning_content") or data.get("reasoning") or (
                    isinstance(content, list) and any(x.get("type") == "thinking" for x in content)))
                finish = choice.get("finish_reason") or finish
        if delta:
            if first_ms is None:
                first_ms = (time.perf_counter() - started) * 1000
            pieces.append(delta)

    answer = "".join(pieces).strip()
    if not done:
        raise RuntimeError("Stream ended without terminal event")
    if not answer:
        raise RuntimeError(f"No visible answer, finish={finish}")
    reasoning_seen |= "<think>" in answer
    return {"answer": answer, "ttft_ms": first_ms, "latency_ms": (time.perf_counter() - started)*1000,
            "finish_reason": finish, "api_model": model,
            "api_provider": api_provider, "reported_cost_usd": (usage or {}).get("cost"),
            "input_tokens": (usage or {}).get("input_tokens", (usage or {}).get("prompt_tokens")),
            "output_tokens": (usage or {}).get("output_tokens", (usage or {}).get("completion_tokens")),
            "reasoning_detected": reasoning_seen,
            "status": "ok" if finish in {"stop", "completed"} and answer else "incomplete"}


def generate(client, spec, prompt, key):
    start = time.perf_counter()
    headers = {"Authorization": f"Bearer {key}", "Accept": "text/event-stream"}
    with client.stream("POST", spec["endpoint"], headers=headers, json=payload(spec, prompt)) as response:
        if response.is_error:
            response.read()
        response.raise_for_status()
        return stream_result(response.iter_lines(), spec["protocol"], start)


def redact_error(value, key):

    value = str(value).replace(key, "[REDACTED]") if key else str(value)
    value = re.sub(r"(?i)\bhf_[A-Za-z0-9_-]+", "[REDACTED]", value)
    value = re.sub(r"(?i)Bearer\s+[^\s,;\"]+", "Bearer [REDACTED]", value)
    value = re.sub(r"(?i)(https?://)[^/\s]+:[^/\s]+@", r"\1[REDACTED]@", value)
    return value.replace("\r", " ").replace("\n", " ")[:600]


def error_detail(response, key):
    try:
        body = response.json()
        error = body.get("error", body.get("message", body.get("detail", "")))
        if isinstance(error, dict):
            error = " | ".join(str(error[k]) for k in ("code", "type", "message") if k in error)
        return redact_error(error, key) if error else ""
    except (ValueError, AttributeError, httpx.ResponseNotRead):
        return ""


def curl_quote(value):

    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t") + '"'


def generate_curl(spec, prompt, key):

    executable = shutil.which("curl.exe" if os.name == "nt" else "curl")
    if not executable:
        raise RuntimeError("System curl executable not found")
    url = spec["endpoint"]
    parsed = urlparse(url)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if parsed.scheme != "https" and not (local and parsed.scheme == "http"):
        raise ValueError("Non-HTTPS remote endpoint")
    if any(c in key for c in "\r\n\x00"):
        raise ValueError("Invalid key")
    config = "\n".join([
        "url = " + curl_quote(url),
        "header = " + curl_quote("Authorization: Bearer " + key),
        'header = "Content-Type: application/json"',
        'header = "Accept: text/event-stream"',
        'header = "Expect:"',
        "data-binary = " + curl_quote(json.dumps(payload(spec, prompt), ensure_ascii=True)),
        "",
    ]).encode("ascii")
    cmd = [executable, "--disable", "--silent", "--show-error", "--no-buffer",
           "--include", "--suppress-connect-headers", "--http1.1",
           "--connect-timeout", "20", "--max-time", "120",
           "--proto", "=http,https" if local else "=https", "--config", "-"]
    env = os.environ.copy()
    if env.get(spec["key_env"]) == key:
        env.pop(spec["key_env"])
    started = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env)
    try:
        proc.stdin.write(config)
        proc.stdin.close()

        while True:
            status_line = proc.stdout.readline()
            if not status_line:
                proc.wait(timeout=5)
                detail = redact_error(proc.stderr.read().decode("utf-8", "replace"), key)
                raise RuntimeError(f"curl exit {proc.returncode}: {detail}")
            fields = status_line.decode("iso-8859-1").split()
            if len(fields) < 2 or not fields[0].startswith("HTTP/"):
                raise RuntimeError("Unexpected curl response header")
            status = int(fields[1])
            while True:
                line = proc.stdout.readline()
                if line in (b"", b"\r\n", b"\n"):
                    break
            if not 100 <= status < 200:
                break
        if status >= 300:
            body = proc.stdout.read(65536)
            request = httpx.Request("POST", url)
            response = httpx.Response(status, content=body, request=request)
            raise httpx.HTTPStatusError(f"HTTP {status}", request=request, response=response)
        def lines():
            for line in proc.stdout:
                yield line.decode("utf-8", "replace").rstrip("\r\n")
        result = stream_result(lines(), spec["protocol"], started)
        proc.stdout.read()
        if proc.wait(timeout=5) != 0:
            detail = redact_error(proc.stderr.read().decode("utf-8", "replace"), key)
            raise RuntimeError(f"curl exit {proc.returncode}: {detail}")
        return result
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stderr.close()
        if not proc.stdin.closed:
            proc.stdin.close()


def generate_with_transport(client, spec, prompt, key, transport):
    if transport == "curl":
        return generate_curl(spec, prompt, key)
    return generate(client, spec, prompt, key)


def request_id(case, alias, spec):
    return digest({"case_id": case["case_id"], "prompt_sha256":case["prompt_sha256"], "alias":alias, "spec":spec})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, default=HERE / "runs/cases_p0.jsonl")
    p.add_argument("--models-file", type=Path, default=HERE / "models.hf.json")
    p.add_argument("--models", nargs="+")
    p.add_argument("--questions", nargs="+", help="Run selected paired questions only")
    p.add_argument("--out", type=Path, default=HERE / "runs/answers_p0.jsonl")
    p.add_argument("--execute", action="store_true", help="Enable actual potentially billable calls")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--transport", choices=["httpx", "curl"], default="curl")
    p.add_argument("--prompt-key", action="store_true", help="Read selected API keys without echoing")
    args = p.parse_args()
    load_dotenv(ROOT / ".env")
    models = json.loads(args.models_file.read_text())
    aliases = args.models or list(models)
    if len(set(aliases)) != len(aliases) or not set(aliases) <= set(models):
        p.error("Unknown/duplicate model")
    cases = [c for c in read_rows(args.cases) if not args.questions or c["question_id"] in args.questions]
    if not cases or (args.questions and set(args.questions) != {c["question_id"] for c in cases}):
        p.error("No cases or unknown question IDs")
    for case in cases:
        if hashlib.sha256(case["prompt"].encode()).hexdigest() != case["prompt_sha256"]:
            p.error(f"Prompt changed: {case['case_id']}")
    if args.prompt_key and args.execute:
        if not sys.stdin.isatty():
            p.error("Use a real terminal for hidden key input")
        for name in sorted({models[a]["key_env"] for a in aliases}):
            value = getpass.getpass(f"{name} (hidden): ").strip()
            if not value:
                p.error("Empty API key")
            os.environ[name] = value
            del value
    ready = {a: bool(os.getenv(models[a]["key_env"])) for a in aliases}
    summary = {"planned_requests": len(cases)*len(aliases), "cases_sha256": file_digest(args.cases),
               "model_config_sha256": file_digest(args.models_file),
               "ready_credentials": ready,
               "missing_env": sorted({models[a]["key_env"] for a in aliases if not ready[a]}),
               "execute": args.execute, "transport": args.transport}
    print(json.dumps(summary, indent=2), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".preflight.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.execute or not all(ready.values()):
        print("No provider requests made.")
        return
    if not sys.stdin.isatty() or input("Type YES to send billable requests: ").strip() != "YES":
        return
    existing = read_rows(args.out) if args.out.exists() else []
    previous = {r["request_id"]: r["status"] for r in existing}
    jobs = [(c, a) for c in cases for a in aliases]
    random.Random(args.seed).shuffle(jobs)
    blocked = {}
    blocked_credentials = set()
    local_only = all(urlparse(models[a]["endpoint"]).hostname in {"127.0.0.1", "localhost", "::1"} for a in aliases)
    client_context = (httpx.Client(timeout=httpx.Timeout(120, connect=15), follow_redirects=False,
                                    trust_env=not local_only) if args.transport == "httpx" else nullcontext(None))
    with client_context as client, args.out.open("a", encoding="utf-8") as out:
        for i, (case, alias) in enumerate(jobs, 1):
            spec = models[alias]
            rid = request_id(case, alias, spec)
            credential_scope = (spec["endpoint"],spec["key_env"])
            if not ready[alias] or alias in blocked or credential_scope in blocked_credentials or (rid in previous and (previous[rid] == "ok" or not args.retry_errors)):
                continue
            row = {"request_id":rid, "case_id":case["case_id"], "question_id":case["question_id"],
                   "context_mode":case["context_mode"], "answer_status":case["answer_status"], "model":alias,
                   "model_requested":spec["model"],"provider":spec["provider"], "reasoning":spec["reasoning"],
                   "request_parameters":spec["parameters"], "prompt_sha256":case["prompt_sha256"],
                   "transport":args.transport}
            key = os.environ[spec["key_env"]]
            try:
                row.update(generate_with_transport(client, spec, case["prompt"], key, args.transport))
            except httpx.HTTPStatusError as e:
                code=e.response.status_code
                row.update(status="error", error_type=f"http_{code}", error_detail=error_detail(e.response, key))
                if code in {401,402}:
                    blocked_credentials.add(credential_scope)

                if code in {400,401,402,403,404,422,429}:
                    blocked[alias]=f"http_{code}"
            except (httpx.HTTPError, RuntimeError, ValueError, KeyError, OSError) as e:
                row.update(status="error", error_type=type(e).__name__, error_detail=redact_error(e, key))
                blocked[alias]=type(e).__name__
            out.write(json.dumps(row, ensure_ascii=False)+"\n")
            out.flush()
            print(f"{i}/{len(jobs)} {case['case_id']} {alias}: {row['status']}", flush=True)
            if row["status"]=="error":
                print(f"  {row['error_type']}: {row.get('error_detail','')}", flush=True)
    print("Blocked models:", blocked, flush=True)


if __name__ == "__main__":
    main()
