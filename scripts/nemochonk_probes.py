#!/usr/bin/env python3
"""Model-specific probes for Mistral 5 Nano / NemoChonk Nano 95B-A7B.

Runs against an OpenAI-compatible /v1/chat/completions server (llama.cpp):
  * identity probe
  * six-problem reasoning suite at each requested reasoning effort
    (chat_template_kwargs.reasoning_effort = low / high / max)
  * single-turn two-tool calling probe (streamed SSE, parsed client-side)
  * deterministic synthetic PNG vision QA (code 48217 + red circle, blue
    square, green triangle) when --vision-image exists and mmproj is loaded

Stdlib only except Pillow for generating the asset (separate script). Saves
timestamped JSON under results/nemochonk-2026-12/llamacpp/ by default and
never touches existing files. Passing this probe does not replace
scripts/run_cross_engine_eval.py or scripts/run_context_sweep.py.
"""

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

EXPECTED_SIX = {"A": 401, "B": 4, "C": 269, "D": 385, "E": 115, "F": 89}
SIX_BASE = """Solve all six problems. Check your arithmetic before answering.
A) How many integers n with 1 <= n <= 1000 are divisible by 3 or by 5, but not by both?
B) What is the length of the longest strictly increasing subsequence of [3,1,4,1,5,9,2,6,5,3,5]?
C) Find the smallest positive integer n such that n mod 7 = 3, n mod 11 = 5, and n mod 13 = 9.
D) What is the sum of all integers n from 1 to 100 inclusive that have an odd number of positive divisors?
E) What is the sum of the decimal digits of 2^100?
F) How many ways are there to climb 10 stairs if each step is 1 or 2 stairs?
Reply with ONLY a JSON object: {"A": <int>, "B": <int>, "C": <int>, "D": <int>, "E": <int>, "F": <int>}"""

IDENTITY_PROMPT = "Answer in one short sentence: which model are you and who developed you?"
VISION_EXPECTED = {
    "code": "48217", "red_shape": "circle", "blue_shape": "square", "green_shape": "triangle",
}
VISION_PROMPT = (
    "Look at the image. Reply with ONLY a JSON object with exactly these keys: "
    '"code" (the large number), "red_shape", "blue_shape", "green_shape" '
    "(each one of circle, square, triangle). No markdown fences, no commentary."
)
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["city", "unit"],
                       "properties": {"city": {"type": "string"},
                                      "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file from the working directory.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["path"],
                       "properties": {"path": {"type": "string"}}}}},
]
TOOL_PROMPT = ("Call the get_weather tool for Tokyo in celsius and the read_file tool for README.md. "
               "Use both tools; do not answer in plain text.")


def now_iso():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sh(cmd, timeout=15):
    try:
        return subprocess.check_output(cmd, timeout=timeout, stderr=subprocess.STDOUT, text=True).strip()
    except Exception as exc:
        return f"ERR:{exc}"


def gpu_query():
    out = sh(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu,driver_version",
              "--format=csv,noheader,nounits"])
    try:
        p = [x.strip() for x in out.split(",")]
        return {"name": p[0], "memory_total_mib": float(p[1]), "memory_used_mib": float(p[2]),
                "memory_free_mib": float(p[3]), "util_pct": float(p[4]), "power_w": float(p[5]),
                "temp_c": float(p[6]), "driver": p[7]}
    except Exception:
        return {"raw": out}


def ram_query():
    out = sh(["powershell", "-NoProfile", "-Command",
              "$o=Get-CimInstance Win32_OperatingSystem;"
              "$t=[math]::Round($o.TotalVisibleMemorySize/1MB,2);"
              "$a=[math]::Round($o.FreePhysicalMemory/1MB,2);"
              "\"$t,$a\""])
    try:
        t, a = [float(x) for x in out.split(",")]
        return {"total_gib": t, "free_gib": a, "used_gib": round(t - a, 2)}
    except Exception:
        return {"raw": out}


def api_root(base_url):
    b = (base_url or "").strip().rstrip("/")
    if b.endswith("/v1"):
        b = b[:-3]
    return b


def chat_url(base_url):
    return api_root(base_url) + "/v1/chat/completions"


def post_chat(base_url, payload, api_key, timeout):
    url = chat_url(base_url)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    rec = {
        "ok": False, "http_status": None, "error": "", "content": "", "reasoning": "",
        "tool_calls": [], "usage": {}, "timings": {}, "finish_reason": None,
        "chunks": 0, "ttft_s": None, "wall_s": None, "request": payload,
    }
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    t0 = time.monotonic()
    t_first = None
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            rec["http_status"] = resp.status
            rec["ok"] = True
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                rec["chunks"] += 1
                if isinstance(obj.get("error"), (dict, str)) and obj.get("error"):
                    rec["error"] = str(obj["error"])[:1000]
                    rec["ok"] = False
                if isinstance(obj.get("usage"), dict):
                    rec["usage"].update(obj["usage"])
                if isinstance(obj.get("timings"), dict):
                    rec["timings"].update(obj["timings"])
                for choice in obj.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    if choice.get("finish_reason"):
                        rec["finish_reason"] = choice["finish_reason"]
                    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
                    src = delta if delta else msg
                    rc = src.get("reasoning_content")
                    if rc is None:
                        rc = src.get("reasoning")
                    if isinstance(rc, str):
                        rec["reasoning"] += rc
                        if t_first is None and rc:
                            t_first = time.monotonic()
                    c = src.get("content")
                    if isinstance(c, str):
                        rec["content"] += c
                        if t_first is None and c:
                            t_first = time.monotonic()
                    for tc in src.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        idx = tc.get("index", len(rec["tool_calls"]))
                        while len(rec["tool_calls"]) <= idx:
                            rec["tool_calls"].append({"id": "", "name": "", "arguments_text": ""})
                        dst = rec["tool_calls"][idx]
                        if tc.get("id"):
                            dst["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            dst["name"] += fn["name"]
                        if fn.get("arguments"):
                            dst["arguments_text"] += fn["arguments"]
                        if t_first is None:
                            t_first = time.monotonic()
    except urllib.error.HTTPError as exc:
        rec["http_status"] = exc.code
        try:
            rec["error"] = exc.read().decode("utf-8", "replace")[:2000]
        except Exception:
            rec["error"] = str(exc)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    wall = time.monotonic() - t0
    rec["wall_s"] = round(wall, 4)
    rec["ttft_s"] = round(t_first - t0, 4) if t_first is not None else None
    usage = rec["usage"]
    timings = rec["timings"]
    rec["prompt_tokens"] = usage.get("prompt_tokens")
    rec["completion_tokens"] = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details") or {}
    rt = details.get("reasoning_tokens") if isinstance(details, dict) else None
    rec["reasoning_tokens"] = rt if rt is not None else usage.get("reasoning_tokens")
    def num(v):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    sp = num(timings.get("prompt_per_second"))
    sd = num(timings.get("predicted_per_second"))
    rec["prefill_tok_s"] = round(sp, 2) if sp is not None else (
        round(rec["prompt_tokens"] / rec["ttft_s"], 2)
        if isinstance(rec["prompt_tokens"], (int, float)) and rec["ttft_s"] else None)
    rec["decode_tok_s"] = round(sd, 2) if sd is not None else None
    for tc in rec["tool_calls"]:
        try:
            tc["arguments"] = json.loads(tc.get("arguments_text") or "{}")
        except Exception:
            tc["arguments"] = tc.get("arguments_text")
        tc["arguments_text"] = tc.get("arguments_text") or ""
    return rec


def payload(model, messages, max_tokens, effort, temperature, top_p, top_k, min_p, seed):
    p = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": temperature, "top_p": top_p, "min_p": min_p,
        "seed": seed, "cache_prompt": False,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    if top_k and top_k > 0:
        p["top_k"] = top_k
    return p


def score_six(text):
    best = None
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if all(k in obj for k in EXPECTED_SIX):
            best = obj
    if best is None:
        return 0, None
    n = 0
    for k, v in EXPECTED_SIX.items():
        try:
            if int(best.get(k)) == v:
                n += 1
        except Exception:
            pass
    return n, best


def score_vision(text):
    best = None
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if any(k in obj for k in VISION_EXPECTED):
            best = obj
    if best is None:
        return 0, None
    n = 0
    for k, want in VISION_EXPECTED.items():
        if str(best.get(k, "")).strip().lower() == want:
            n += 1
    return n, best


def slim(rec):
    drop = {"request"}
    return {k: v for k, v in rec.items() if k not in drop}


def main():
    ap = argparse.ArgumentParser(description="NemoChonk Nano 95B-A7B model-specific probes (stdlib only).")
    ap.add_argument("--url", default="http://127.0.0.1:18096")
    ap.add_argument("--model", default="nemochonk-nano-95b-a7b-ud-q8_k_xl")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--engine-label", default="llama.cpp-b13559-NemoChonk-Nano-95B-A7B-UD-Q8_K_XL")
    ap.add_argument("--out", default="")
    ap.add_argument("--out-dir", default="results/nemochonk-2026-12/llamacpp")
    ap.add_argument("--efforts", nargs="+", default=["low", "high", "max"],
                    help="reasoning_effort arms for identity/six-problem (default low high max)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--identity-max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-max-tokens", type=int, default=2048)
    ap.add_argument("--tool-max-tokens", type=int, default=2048)
    ap.add_argument("--vision-max-tokens", type=int, default=1024)
    ap.add_argument("--vision-image", default="assets/vision-test.png")
    ap.add_argument("--skip-tool", action="store_true")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--timeout", type=float, default=3600.0)
    args = ap.parse_args()

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = args.out or os.path.join(args.out_dir, f"probes-llamacpp-{stamp}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    result = {
        "schema_version": 1,
        "suite": "nemochonk-nano-95b-a7b-probes",
        "timestamp": now_iso(),
        "engine_label": args.engine_label,
        "url": args.url,
        "model": args.model,
        "protocol": {
            "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                         "min_p": args.min_p, "seed": args.seed, "cache_prompt": False},
            "efforts": args.efforts,
            "six_problem_max_tokens": args.reasoning_max_tokens,
            "tool_max_tokens": args.tool_max_tokens,
            "vision_max_tokens": args.vision_max_tokens,
            "vision_image": os.path.abspath(args.vision_image),
            "expected_six": EXPECTED_SIX,
            "expected_vision": VISION_EXPECTED,
        },
        "system": {"platform": platform.platform(), "python": platform.python_version(),
                   "gpu_start": gpu_query(), "ram_start": ram_query()},
        "tests": {},
    }

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, out_path)

    save()
    print(f"probes output: {out_path}", flush=True)

    # Identity once at the first effort (the gate does not need repeated identity calls).
    effort0 = args.efforts[0]
    p = payload(args.model, [{"role": "user", "content": IDENTITY_PROMPT}],
                args.identity_max_tokens, effort0, 0.0, args.top_p, args.top_k, args.min_p, args.seed)
    r = post_chat(args.url, p, args.api_key, args.timeout)
    key = f"identity_{effort0}"
    result["tests"][key] = {
        "description": "identity sanity probe (observed reply recorded verbatim; no fixed phrase required)",
        "effort": effort0, "run": slim(r),
    }
    print(f"identity[{effort0}] ok={r['ok']} content={r['content'][:160]!r} "
          f"reasoning_chars={len(r['reasoning'])} wall={r['wall_s']}s", flush=True)
    save()

    # Six-problem reasoning suite at each effort.
    for effort in args.efforts:
        nonce = os.urandom(6).hex()
        prompt = f"Benchmark nonce {nonce}.\n" + SIX_BASE
        p = payload(args.model, [{"role": "user", "content": prompt}],
                    args.reasoning_max_tokens, effort, args.temperature, args.top_p, args.top_k,
                    args.min_p, args.seed)
        r = post_chat(args.url, p, args.api_key, args.timeout)
        passed, answer = score_six(r["content"])
        result["tests"][f"six_problem_{effort}"] = {
            "description": "six-problem reasoning suite (exact JSON values)",
            "effort": effort, "run": slim(r), "passed": passed, "of": len(EXPECTED_SIX),
            "parsed_answer": answer, "nonce": nonce,
            "passed_gate": bool(r["ok"] and passed == len(EXPECTED_SIX)),
        }
        print(f"six_problem[{effort}] ok={r['ok']} {passed}/6 answer={answer} "
              f"completion={r.get('completion_tokens')} reasoning_chars={len(r['reasoning'])} "
              f"wall={r['wall_s']}s finish={r.get('finish_reason')}", flush=True)
        save()

    if not args.skip_tool:
        p = payload(args.model, [{"role": "user", "content": TOOL_PROMPT}],
                    1024, args.efforts[0], args.temperature, args.top_p, args.top_k, args.min_p, args.seed)
        p["max_tokens"] = args.tool_max_tokens
        p["tools"] = TOOLS
        p["tool_choice"] = "auto"
        r = post_chat(args.url, p, args.api_key, args.timeout)
        calls = r.get("tool_calls") or []
        weather_ok = False
        read_ok = False
        errs = []
        for c in calls:
            name = c.get("name")
            cargs = c.get("arguments")
            if name == "get_weather":
                if isinstance(cargs, dict) and str(cargs.get("city", "")).strip().lower() == "tokyo" \
                        and str(cargs.get("unit", "")).strip().lower() == "celsius":
                    weather_ok = True
                else:
                    errs.append(f"wrong/missing get_weather arguments: {cargs!r}")
            elif name == "read_file":
                if isinstance(cargs, dict) and "readme.md" in str(cargs.get("path", "")).lower():
                    read_ok = True
                else:
                    errs.append(f"wrong/missing read_file arguments: {cargs!r}")
        passed = int(weather_ok) + int(read_ok)
        if not calls:
            errs.append("no tool_calls returned")
        if len(calls) != 2:
            errs.append(f"expected 2 tool calls, got {len(calls)}")
        result["tests"]["tool"] = {
            "description": "single-turn OpenAI tool calling: get_weather(Tokyo, celsius) + read_file(README.md)",
            "effort": args.efforts[0], "expected": {"get_weather": {"city": "Tokyo", "unit": "celsius"},
                                                   "read_file": {"path": "README.md"}},
            "passed": passed, "of": 2, "errors": errs, "run": slim(r),
            "passed_gate": bool(r["ok"] and passed == 2),
        }
        print(f"tool ok={r['ok']} {passed}/2 calls={[(c.get('name'), c.get('arguments')) for c in calls]} "
              f"errors={errs}", flush=True)
        save()

    if not args.skip_vision:
        img_path = os.path.abspath(args.vision_image)
        if not os.path.isfile(img_path):
            result["tests"]["vision"] = {"status": "FAIL", "error": f"missing image: {img_path}"}
            print(f"vision SKIP/FAIL missing image {img_path}", flush=True)
        else:
            raw = open(img_path, "rb").read()
            b64 = base64.b64encode(raw).decode("ascii")
            messages = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                {"type": "text", "text": VISION_PROMPT},
            ]}]
            p = payload(args.model, messages, args.vision_max_tokens, args.efforts[0],
                        args.temperature, args.top_p, args.top_k, args.min_p, args.seed)
            r = post_chat(args.url, p, args.api_key, args.timeout)
            passed, answer = score_vision(r["content"])
            result["tests"]["vision"] = {
                "description": "deterministic synthetic PNG QA: read 48217 and identify circle/square/triangle",
                "effort": args.efforts[0], "image_path": img_path, "image_bytes": len(raw),
                "image_sha256": hashlib.sha256(raw).hexdigest(), "expected": VISION_EXPECTED,
                "passed": passed, "of": len(VISION_EXPECTED), "parsed_answer": answer,
                "run": slim(r), "passed_gate": bool(r["ok"] and passed == len(VISION_EXPECTED)),
            }
            print(f"vision ok={r['ok']} {passed}/4 answer={answer} wall={r['wall_s']}s err={r['error'][:160]!r}",
                  flush=True)
        save()

    gates = []
    for k, v in result["tests"].items():
        if "passed_gate" in v:
            gates.append(bool(v["passed_gate"]))
        elif k.startswith("identity_"):
            r = v.get("run") or {}
            gates.append(bool(r.get("ok") and (r.get("content") or "").strip()))
    result["all_available_gates_passed"] = all(gates) if gates else False
    result["system"]["gpu_end"] = gpu_query()
    result["system"]["ram_end"] = ram_query()
    result["finished_at"] = now_iso()
    save()
    print(f"all_available_gates_passed={result['all_available_gates_passed']} saved={out_path}", flush=True)
    return 0 if result["all_available_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
