"""Generate MD-LLMDetect counterparts against a local llama-server.

Standard library only: the host runs Python 3.14 with no third-party packages.
Reads prompts as JSON Lines, posts them to llama-server's OpenAI-compatible
endpoint with a fixed pool of concurrent workers (one per server slot), and
writes one JSON object per generation, including the server's token counts and
per-request timing, so throughput is measured rather than estimated.

Nothing is cleaned here. The raw assistant message is stored as returned; the
corpus-side processing and the reasoning-contamination audit run later, beside
the Claude records, so both paths are judged by the same rules.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request


def max_tokens_for(target_words: float, ceiling: int, reasoning_budget: int = 8000) -> int:
    """Room for reasoning AND the requested length, inside one slot's context.

    max_tokens caps the whole generation. On a reasoning model the budget is
    spent on reasoning first, so sizing it from the requested word count alone
    truncates the run before the answer starts. Measured on Qwen3.8-27B over
    300 MD-LLMDetect prompts with a target-derived budget (median 1,500
    tokens): 275 of 300 stopped at `length` while still reasoning and returned
    an empty `content`. Reasoning ran to 986 words on average and at least
    4,809 words at the top, and those were themselves truncated, so the floor
    here is deliberately well clear of that.

    Set reasoning_budget to 0 for a model that does not reason.
    """
    return int(min(ceiling, reasoning_budget + max(600, target_words * 3)))


def generate(port: int, prompt: str, max_tokens: int, timeout: int,
             thinking: bool = True, sampling: dict | None = None) -> dict:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
    }
    payload.update(sampling or {})
    if not thinking:
        # Qwen-style chat templates take this switch; harmless on templates
        # that ignore it. Requires llama-server to run with --jinja.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.load(resp)
    elapsed = time.monotonic() - t0
    choice = payload["choices"][0]
    usage = payload.get("usage", {})
    return {
        "text_raw": choice["message"].get("content") or "",
        "reasoning_raw": choice["message"].get("reasoning_content") or None,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "seconds": round(elapsed, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens-ceiling", type=int, default=24000)
    ap.add_argument("--reasoning-budget", type=int, default=8000,
                    help="tokens reserved for reasoning before the answer; 0 for "
                         "a model that does not reason")
    ap.add_argument("--no-thinking", action="store_true",
                    help="ask the chat template to turn reasoning off "
                         "(Qwen-style enable_thinking=false)")
    ap.add_argument("--request-timeout", type=int, default=1800)
    # Defaults mirror the Claude API's own defaults (temperature 1.0, no top_p
    # or top_k restriction), so a local generator can be compared with the
    # Claude records without a sampling difference confounding it. They are NOT
    # llama-server's defaults, which are temperature 0.8 / top_p 0.95 / top_k 40.
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None, help="0 disables top-k")
    ap.add_argument("--resume", action="store_true",
                    help="append to --out, skipping pair_ids already written")
    args = ap.parse_args()
    # Omitted flags are not sent at all, so llama-server applies its own
    # defaults. Set them explicitly only to mirror another provider.
    sampling = {k: v for k, v in (("temperature", args.temperature),
                                  ("top_p", args.top_p),
                                  ("top_k", args.top_k)) if v is not None}

    with open(args.prompts, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    already = set()
    if args.resume and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        already.add(json.loads(line)["pair_id"])
                    except (ValueError, KeyError):
                        pass  # a half-written final line from a killed run
        records = [r for r in records if r["pair_id"] not in already]
        print(f"resuming: {len(already)} already done, {len(records)} to go", flush=True)
    print(f"{len(records)} prompts, {args.concurrency} workers, "
          f"thinking={'off' if args.no_thinking else 'on'}, sampling={sampling}", flush=True)

    work: queue.Queue = queue.Queue()
    for rec in records:
        work.put(rec)
    out_lock = threading.Lock()
    done = {"n": 0, "completion_tokens": 0, "failed": 0, "truncated": 0, "empty": 0}
    t_start = time.monotonic()

    def worker() -> None:
        while True:
            try:
                rec = work.get_nowait()
            except queue.Empty:
                return
            row = {"pair_id": rec["pair_id"], "source_dataset": rec["source_dataset"],
                   "target_word_count": rec["target_word_count"]}
            try:
                # --no-thinking changes the request, not the budget: a chat
                # template may ignore the switch, and a zero budget would then
                # exhaust itself on reasoning and return empty text.
                row.update(generate(args.port, rec["prompt"],
                                    max_tokens_for(rec["target_word_count"],
                                                   args.max_tokens_ceiling,
                                                   args.reasoning_budget),
                                    args.request_timeout,
                                    thinking=not args.no_thinking,
                                    sampling=sampling))
            except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            with out_lock:
                fh_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh_out.flush()
                done["n"] += 1
                if row.get("error"):
                    done["failed"] += 1
                else:
                    done["completion_tokens"] += row.get("completion_tokens") or 0
                    if row.get("finish_reason") == "length":
                        done["truncated"] += 1
                    if not (row.get("text_raw") or "").strip():
                        done["empty"] += 1
                if done["n"] % 25 == 0:
                    dt = time.monotonic() - t_start
                    print(f"  {done['n']}/{len(records)}  "
                          f"{done['completion_tokens'] / dt:.1f} output tok/s aggregate",
                          flush=True)

    with open(args.out, "a" if args.resume else "w", encoding="utf-8") as fh_out:
        threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    dt = time.monotonic() - t_start
    print(f"\n{done['n']} generations, {done['failed']} failed, {dt:.1f}s wall")
    print(f"truncated at max_tokens: {done['truncated']}   empty text: {done['empty']}")
    if done["truncated"] > done["n"] * 0.02:
        print("WARNING: raise --reasoning-budget / --max-tokens-ceiling; the budget "
              "is being spent on reasoning before the answer starts")
    print(f"output tokens {done['completion_tokens']:,}")
    print(f"aggregate throughput {done['completion_tokens'] / dt:.1f} output tok/s")
    ok = max(1, done["n"] - done["failed"])
    print(f"extrapolated full pass (18,864 docs): {dt / ok * 18864 / 3600:.1f} h")


if __name__ == "__main__":
    main()
