#!/usr/bin/env python3
"""递增并发压测 OpenAI 兼容的大模型服务，并找出满足指标的最大并发。"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from transformers import AutoTokenizer


RANDOM_WORDS = (
    "river mountain forest ocean cloud stone garden window lantern copper "
    "silver quiet bright ancient modern system network model vector matrix "
    "signal memory engine planet orbit winter summer morning evening yellow "
    "purple circle square travel music paper bottle bridge station village "
    "market library camera coffee bamboo desert island thunder meadow"
).split()


@dataclass
class RequestResult:
    """单路请求的原始测量结果；失败请求也会保留错误信息。"""

    input_length: int
    concurrency: int
    attempt: int
    round_index: int
    request_index: int
    prompt_seed: int
    prompt_sha256: str
    success: bool
    input_tokens: int | None = None
    output_tokens: int | None = None
    ttft_s: float | None = None
    total_latency_s: float | None = None
    tpot_s: float | None = None
    tokens_per_second: float | None = None
    error: str | None = None


def parse_args() -> argparse.Namespace:
    """解析命令行参数，并检查会影响统计口径的关键参数。"""

    parser = argparse.ArgumentParser(
        description="Increment concurrency and benchmark an OpenAI-compatible endpoint."
    )
    parser.add_argument("--base-url", required=True, help="Example: http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True, help="Hugging Face model name or local path")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--api-mode", choices=("completions", "chat"), default="completions")
    parser.add_argument("--input-lengths", type=int, nargs="+", default=[30_000, 60_000, 128_000])
    parser.add_argument("--output-length", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--start-concurrency", type=int, default=1)
    parser.add_argument("--concurrency-step", type=int, default=1)
    parser.add_argument("--max-concurrency", type=int, default=256)
    parser.add_argument("--ttft-limit", type=float, default=30.0)
    parser.add_argument("--tps-limit", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--request-stagger", type=float, default=0.0,
                        help="Seconds between request starts; default starts all together")
    parser.add_argument("--ignore-eos", action=argparse.BooleanOptionalAction, default=True,
                        help="Send the vLLM/SGLang ignore_eos extension")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", default="benchmark_results")
    args = parser.parse_args()
    if args.rounds != 5:
        parser.error("The agreed trimmed calculation requires exactly --rounds 5")
    if min(args.input_lengths) <= 0 or args.output_length < 2:
        parser.error("Input lengths must be positive and output length must be at least 2")
    if args.start_concurrency <= 0 or args.concurrency_step <= 0:
        parser.error("Concurrency and step must be positive")
    if args.max_concurrency < args.start_concurrency:
        parser.error("--max-concurrency must be >= --start-concurrency")
    return args


def make_prompt(tokenizer: Any, target_tokens: int, seed: int) -> str:
    """根据 seed 构造随机文本，并保证正文恰好包含 target_tokens 个 token。"""

    rng = random.Random(seed)
    # 只使用普通 ASCII 单词，尽量避免 byte fallback 和特殊 token 导致回编码不一致。
    text = " ".join(rng.choices(RANDOM_WORDS, k=target_tokens))
    ids = tokenizer.encode(text, add_special_tokens=False)
    # 少数 tokenizer 会把多个单词合并成一个 token，因此不足时继续补充随机文本。
    while len(ids) < target_tokens:
        text += " " + " ".join(rng.choices(RANDOM_WORDS, k=target_tokens - len(ids) + 32))
        ids = tokenizer.encode(text, add_special_tokens=False)

    prompt = tokenizer.decode(
        ids[:target_tokens], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    actual = tokenizer.encode(prompt, add_special_tokens=False)
    # decode 后再次 encode，确认最终发出的字符串长度仍然精确。
    if len(actual) != target_tokens:
        raise RuntimeError(
            f"Tokenizer decode/encode round trip changed length: wanted {target_tokens}, got {len(actual)}. "
            "Use the exact tokenizer served by the model."
        )
    return prompt


def request_url(args: argparse.Namespace) -> str:
    """根据接口模式拼接 Completions 或 Chat Completions 地址。"""

    suffix = "completions" if args.api_mode == "completions" else "chat/completions"
    return f"{args.base_url.rstrip('/')}/{suffix}"


def request_body(args: argparse.Namespace, prompt: str, request_seed: int) -> dict[str, Any]:
    """构造 OpenAI 兼容请求；ignore_eos 是 vLLM/SGLang 扩展参数。"""

    body: dict[str, Any] = {
        "model": args.model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": args.output_length,
        "temperature": args.temperature,
        "seed": request_seed,
    }
    if args.api_mode == "completions":
        body["prompt"] = prompt
    else:
        body["messages"] = [{"role": "user", "content": prompt}]
    if args.ignore_eos:
        body["ignore_eos"] = True
    return body


async def run_request(
    client: httpx.AsyncClient,
    tokenizer: Any,
    args: argparse.Namespace,
    prompt: str,
    prompt_seed: int,
    input_length: int,
    concurrency: int,
    attempt: int,
    round_index: int,
    request_index: int,
    start_event: asyncio.Event,
) -> RequestResult:
    """执行单路流式请求并计算 TTFT、TPOT 和 Tokens/s。"""

    result = RequestResult(
        input_length=input_length,
        concurrency=concurrency,
        attempt=attempt,
        round_index=round_index,
        request_index=request_index,
        prompt_seed=prompt_seed,
        prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        success=False,
        input_tokens=input_length,
    )
    # 所有并发任务先在此等待，由当前轮次统一释放，避免创建顺序造成明显错峰。
    await start_event.wait()
    if args.request_stagger:
        await asyncio.sleep(request_index * args.request_stagger)

    # 使用单调高精度时钟，避免系统时间调整影响延迟统计。
    started = time.perf_counter()
    first_token_at: float | None = None
    output_text_parts: list[str] = []
    usage_output_tokens: int | None = None
    try:
        async with client.stream(
            "POST",
            request_url(args),
            headers={"Authorization": f"Bearer {args.api_key}"},
            json=request_body(args, prompt, prompt_seed),
        ) as response:
            if response.status_code >= 400:
                error_body = (await response.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {response.status_code}: {error_body[:1000]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                event = json.loads(data)
                usage = event.get("usage")
                if usage and usage.get("completion_tokens") is not None:
                    usage_output_tokens = int(usage["completion_tokens"])
                choices = event.get("choices") or []
                if not choices:
                    continue
                if args.api_mode == "completions":
                    piece = choices[0].get("text") or ""
                else:
                    piece = (choices[0].get("delta") or {}).get("content") or ""
                if piece:
                    # 首个包含正文的 SSE 数据块到达时间作为首 token 到达时间。
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    output_text_parts.append(piece)
        ended = time.perf_counter()
        if first_token_at is None:
            raise RuntimeError("Stream ended without any output token")

        output_text = "".join(output_text_parts)
        output_tokens = usage_output_tokens
        # 部分兼容接口不返回 usage，此时使用同一个 tokenizer 在客户端补算。
        if output_tokens is None:
            output_tokens = len(tokenizer.encode(output_text, add_special_tokens=False))
        if output_tokens != args.output_length:
            raise RuntimeError(
                f"Expected exactly {args.output_length} output tokens, got {output_tokens}"
            )
        if output_tokens < 2:
            raise RuntimeError(f"Only {output_tokens} output token(s); TPOT cannot be calculated")

        ttft = first_token_at - started
        total_latency = ended - started
        # 首 token 已计入 TTFT，因此剩余 output_tokens - 1 个 token 用于计算 TPOT。
        tpot = (total_latency - ttft) / (output_tokens - 1)
        if tpot <= 0:
            raise RuntimeError(f"Invalid TPOT {tpot}")
        result.success = True
        result.output_tokens = output_tokens
        result.ttft_s = ttft
        result.total_latency_s = total_latency
        result.tpot_s = tpot
        result.tokens_per_second = 1.0 / tpot
    # 单路失败只记录错误，不中断同一轮的其他并发请求；本轮最终会被判为不通过。
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    return result


def round_summary(results: list[RequestResult]) -> dict[str, Any]:
    """汇总一轮内所有并发请求的平均值、最大值和最小值。"""

    successful = [item for item in results if item.success]
    summary: dict[str, Any] = {
        "request_count": len(results),
        "success_count": len(successful),
        "failure_count": len(results) - len(successful),
    }
    if not successful:
        return summary
    ttft = [item.ttft_s for item in successful if item.ttft_s is not None]
    tpot = [item.tpot_s for item in successful if item.tpot_s is not None]
    tps = [item.tokens_per_second for item in successful if item.tokens_per_second is not None]
    summary.update(
        ttft_avg_s=statistics.fmean(ttft),
        ttft_max_s=max(ttft),
        tpot_avg_s=statistics.fmean(tpot),
        tpot_max_s=max(tpot),
        tps_avg=statistics.fmean(tps),
        tps_min=min(tps),
    )
    return summary


def trimmed_mean(values: list[float]) -> float:
    """5个轮次值去掉一个最大值和一个最小值，再对剩余3个取平均。"""

    if len(values) != 5:
        raise ValueError(f"Expected 5 values for trimmed mean, got {len(values)}")
    ordered = sorted(values)
    return statistics.fmean(ordered[1:-1])


def attempt_summary(
    rounds: list[dict[str, Any]], args: argparse.Namespace
) -> dict[str, Any]:
    """独立裁剪每项指标，并按 TTFT 最大值和 TPS 最小值判断是否通过。"""

    all_success = all(r["success_count"] == r["request_count"] for r in rounds)
    metrics = ("ttft_avg_s", "ttft_max_s", "tpot_avg_s", "tpot_max_s", "tps_avg", "tps_min")
    trimmed: dict[str, float | None] = {}
    for metric in metrics:
        values = [r.get(metric) for r in rounds]
        trimmed[metric] = (
            trimmed_mean([float(v) for v in values]) if all(v is not None for v in values) else None
        )
    # 判定采用保守口径：关注每轮最慢请求，而不是只看所有请求的平均水平。
    ttft_pass = trimmed["ttft_max_s"] is not None and trimmed["ttft_max_s"] < args.ttft_limit
    tps_pass = trimmed["tps_min"] is not None and trimmed["tps_min"] > args.tps_limit
    return {
        "rounds": rounds,
        "trimmed_mean": trimmed,
        "all_requests_succeeded": all_success,
        "ttft_pass": ttft_pass,
        "tps_pass": tps_pass,
        "passed": all_success and ttft_pass and tps_pass,
    }


async def run_attempt(
    client: httpx.AsyncClient,
    tokenizer: Any,
    args: argparse.Namespace,
    input_length: int,
    concurrency: int,
    attempt: int,
    request_log: Path,
) -> dict[str, Any]:
    """针对一个输入长度和并发值执行完整的5轮测试。"""

    summaries: list[dict[str, Any]] = []
    for round_index in range(1, args.rounds + 1):
        prompts: list[tuple[str, int]] = []
        for request_index in range(concurrency):
            # 将长度、并发、尝试、轮次和请求序号混入 seed，保证可复现且各路输入不同。
            prompt_seed = (
                args.seed
                + input_length * 1_000_003
                + concurrency * 10_007
                + attempt * 1_009
                + round_index * 101
                + request_index
            )
            prompts.append((make_prompt(tokenizer, input_length, prompt_seed), prompt_seed))

        start_event = asyncio.Event()
        tasks = [
            asyncio.create_task(
                run_request(
                    client, tokenizer, args, prompt, prompt_seed, input_length, concurrency,
                    attempt, round_index, request_index, start_event
                )
            )
            for request_index, (prompt, prompt_seed) in enumerate(prompts)
        ]
        # 先让所有任务完成本地准备并到达屏障，再同时放行网络请求。
        await asyncio.sleep(0)
        start_event.set()
        results = await asyncio.gather(*tasks)
        with request_log.open("a", encoding="utf-8") as handle:
            for item in results:
                handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
        summary = round_summary(results)
        summary["round_index"] = round_index
        summaries.append(summary)
        print(
            f"  attempt={attempt} round={round_index}/{args.rounds} "
            f"success={summary['success_count']}/{summary['request_count']} "
            f"ttft_max={summary.get('ttft_max_s', math.nan):.3f}s "
            f"tps_min={summary.get('tps_min', math.nan):.3f}",
            flush=True,
        )
    return attempt_summary(summaries, args)


def write_csv(summary: dict[str, Any], path: Path) -> None:
    """将每个并发、每次尝试的裁剪后指标写入 CSV。"""

    fields = [
        "input_length", "concurrency", "attempt", "passed", "all_requests_succeeded",
        "trimmed_ttft_avg_s", "trimmed_ttft_max_s", "trimmed_tpot_avg_s",
        "trimmed_tpot_max_s", "trimmed_tps_avg", "trimmed_tps_min",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for length_result in summary["length_results"]:
            for test in length_result["concurrency_tests"]:
                for attempt_index, attempt in enumerate(test["attempts"], start=1):
                    trimmed = attempt["trimmed_mean"]
                    writer.writerow({
                        "input_length": length_result["input_length"],
                        "concurrency": test["concurrency"],
                        "attempt": attempt_index,
                        "passed": attempt["passed"],
                        "all_requests_succeeded": attempt["all_requests_succeeded"],
                        "trimmed_ttft_avg_s": trimmed["ttft_avg_s"],
                        "trimmed_ttft_max_s": trimmed["ttft_max_s"],
                        "trimmed_tpot_avg_s": trimmed["tpot_avg_s"],
                        "trimmed_tpot_max_s": trimmed["tpot_max_s"],
                        "trimmed_tps_avg": trimmed["tps_avg"],
                        "trimmed_tps_min": trimmed["tps_min"],
                    })


async def main_async(args: argparse.Namespace) -> None:
    """依次测试各输入长度，并对每种长度独立递增并发。"""

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    request_log = output_dir / "requests.jsonl"
    request_log.write_text("", encoding="utf-8")

    print(f"Loading tokenizer: {args.tokenizer}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=args.trust_remote_code
    )
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=args.max_concurrency)
    timeout = httpx.Timeout(args.timeout)
    summary: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(),
        "config": vars(args),
        "decision_rule": {
            "ttft": f"trimmed mean of 5 round-level TTFT maxima < {args.ttft_limit}s",
            "tokens_per_second": f"trimmed mean of 5 round-level TPS minima > {args.tps_limit}",
            "trim": "drop one minimum and one maximum independently for every metric",
            "failure_confirmation": "rerun five rounds once; stop only if confirmation also fails",
        },
        "length_results": [],
    }

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        for input_length in args.input_lengths:
            length_result: dict[str, Any] = {
                "input_length": input_length,
                "max_supported_concurrency": 0,
                "stopped_by_failure": False,
                "concurrency_tests": [],
            }
            print(f"\n=== input_length={input_length} ===", flush=True)
            concurrency = args.start_concurrency
            while concurrency <= args.max_concurrency:
                print(f"concurrency={concurrency}", flush=True)
                attempts = [
                    await run_attempt(
                        client, tokenizer, args, input_length, concurrency, 1, request_log
                    )
                ]
                if not attempts[0]["passed"]:
                    # 首次失败可能是偶发抖动，因此相同并发再完整测试5轮。
                    print("  first attempt failed; running five-round confirmation", flush=True)
                    attempts.append(
                        await run_attempt(
                            client, tokenizer, args, input_length, concurrency, 2, request_log
                        )
                    )
                passed = attempts[-1]["passed"]
                length_result["concurrency_tests"].append(
                    {"concurrency": concurrency, "passed": passed, "attempts": attempts}
                )
                if not passed:
                    # 复测仍失败才停止；前一个通过值即该输入长度的最大支持并发。
                    length_result["stopped_by_failure"] = True
                    length_result["first_failed_concurrency"] = concurrency
                    print(f"STOP: concurrency={concurrency} failed confirmation", flush=True)
                    break
                length_result["max_supported_concurrency"] = concurrency
                concurrency += args.concurrency_step
            if not length_result["stopped_by_failure"]:
                length_result["reached_configured_max"] = True
            summary["length_results"].append(length_result)
            (output_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            write_csv(summary, output_dir / "summary.csv")

    print(f"\nResults written to {output_dir.resolve()}", flush=True)


def main() -> None:
    """程序入口。"""

    args = parse_args()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        raise SystemExit("Interrupted by user")


if __name__ == "__main__":
    main()
