#!/usr/bin/env python3
"""Encode the LIBERO task instructions once with the Wan UMT5-XXL encoder, so that policy servers need no T5.

    python -m lwm.precompute_text --wan $LWM_MODELS/Wan2.1-T2V-1.3B --out data/text_cache [--extra prompts.txt]
"""
import argparse
from pathlib import Path

from loopedwam.data.text import DEFAULT_PROMPT, encode_prompts, load_text_encoder, prompt_path
from loopedwam.utils import atomic_save

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--wan', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--extra', help='text file with one more instruction per line')
    a = p.parse_args()
    from libero.libero import benchmark
    tasks = {benchmark.get_benchmark_dict()[s]().get_task(t).language for s in SUITES for t in range(10)}
    if a.extra:
        tasks |= {line.strip() for line in Path(a.extra).read_text().splitlines() if line.strip()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = [q for q in sorted(DEFAULT_PROMPT.format(task=t) for t in tasks) if not prompt_path(out, q).exists()]
    print(f'{len(tasks)} instructions, {len(prompts)} to encode', flush=True)
    if not prompts:
        return
    encoder, tokenizer = load_text_encoder(a.wan, 'cuda')
    for lo in range(0, len(prompts), 16):
        batch = prompts[lo:lo + 16]
        for prompt, (context, mask) in zip(batch, encode_prompts(encoder, tokenizer, batch)):
            atomic_save(dict(context=context, mask=mask), prompt_path(out, prompt))
    print('done', flush=True)


if __name__ == '__main__':
    main()
