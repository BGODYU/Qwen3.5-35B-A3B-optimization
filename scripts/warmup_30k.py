"""生产形状暖机：发 4 条并发 30720 token 的请求，把「首批一次性开销」提前付掉。

## 为什么需要

2026-12-09 逐请求 TTFT 分析（官方脚本落盘的 requests.jsonl）显示：
每个 prefill 批的首 token 间隔约 2.30 s，但**第一批的首 token 出现在 3.72 s**
⇒ 首批多付了约 1.4 s 的一次性开销（大概率是 torch caching allocator 第一次为
M=61440 的 MoE 中间张量 ic3 = 61440×8×2048×2 B = 2 GB 做 cudaMalloc，
外加 extend 路径上首次触发的 Triton 特化编译）。

sglang 自带的启动暖机只有 128 token，**暖不到 30K 路径** ⇒ 这笔钱一直由
正式测量的第一批来付，直接压低 TTFT_max（评分口径）。

## 为什么是 4 条并发

max_prefill_tokens=65536 ⇒ 一个 prefill 批装 2 条 30720（M=61440）。
发 4 条并发是为了让调度器无论怎么拆都至少有一批是 M=61440 的正式形状。

## 口径

prompt 的构造方式与官方基准脚本一致（随机 ASCII 单词 → encode → 取前 N 个 token
→ decode → 复验 encode 后仍是 N 个 token），所以**请求形状与正式测量完全相同**。
请求走 `/v1/completions`，和官方脚本同一条路径。

本脚本**不是**官方基准脚本，只是启动前的暖机；不产生任何成绩。

用法（容器内，服务已就绪之后）：
  python3 warmup_30k.py [port] [n_reqs] [n_tokens]
"""
import asyncio
import json
import random
import sys
import urllib.request

MODEL = "/data/models/Qwen3.5-35B-A3B"

WORDS = (
    "the of and to a in that is was he for it with as his on be at by not this had but "
    "from or have an they which one you were her all she there would their we him been "
    "has when who will more no if out so said what up its about into than them can only "
    "other new some could time these two may then do first any my now such like our "
    "over man me even most made after also did many before must through back years "
    "where much your way well down should because each just those people how too little "
    "state good very make world still own see men work long get here between both life "
    "being under never day same another know while last might us great old year off "
    "come since against go came right used take three".split()
)


def make_prompt(tokenizer, target_tokens, seed):
    """和官方基准脚本同款的构造：保证正文恰好 target_tokens 个 token。"""
    rng = random.Random(seed)
    text = " ".join(rng.choices(WORDS, k=target_tokens))
    ids = tokenizer.encode(text, add_special_tokens=False)
    while len(ids) < target_tokens:
        text += " " + " ".join(rng.choices(WORDS, k=target_tokens - len(ids) + 32))
        ids = tokenizer.encode(text, add_special_tokens=False)
    prompt = tokenizer.decode(
        ids[:target_tokens], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    actual = tokenizer.encode(prompt, add_special_tokens=False)
    if len(actual) != target_tokens:
        raise RuntimeError(
            "tokenizer round trip changed length: wanted %d got %d"
            % (target_tokens, len(actual))
        )
    return prompt


def post_sync(url, body):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        r.read()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    n_reqs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    n_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 30720

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt = make_prompt(tok, n_tokens, 20261209)
    body = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": 8,
        "temperature": 0.0,
        "ignore_eos": True,
    }
    url = "http://127.0.0.1:%d/v1/completions" % port
    print("[warmup] %d 条并发 × %d token -> %s" % (n_reqs, n_tokens, url), flush=True)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(
            asyncio.gather(*[
                loop.run_in_executor(None, post_sync, url, body) for _ in range(n_reqs)
            ])
        )
    finally:
        loop.close()
    print("[warmup] 完成", flush=True)


if __name__ == "__main__":
    main()
