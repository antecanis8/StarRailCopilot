"""
Speed benchmark: PP-OCRv3 (pponnxcr) vs PP-OCRv6 tiers (rapidocr).

Usage:
    python dev_tools/ocr_bench/speed_test.py [--dataset <dir>] [--images <glob>] [--rounds 3]

Measures rec-only (single line) and det+rec (detect_and_ocr) latency.
A tier is eliminated when its average detect+rec time exceeds 2x of v3.
"""
import argparse
import glob as globlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import cv2
import numpy as np

from module.ocr.models import OCR_MODEL


def collect_images(args):
    images = []
    if args.dataset:
        index = os.path.join(args.dataset, 'index.jsonl')
        with open(index, 'r', encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                for key in ('image_file',):
                    if row.get(key):
                        path = os.path.join(args.dataset, 'images', row[key])
                        images.append(('row', path))
                for path in row.get('image_files', []):
                    images.append(('row', os.path.join(args.dataset, 'images', path)))
    if args.images:
        for path in sorted(globlib.glob(args.images, recursive=True)):
            images.append(('file', path))
    if not images:
        # Fallback: any screenshot-like png in assets
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for path in sorted(globlib.glob(os.path.join(root, 'assets', 'cn', '**', '*.png'), recursive=True)):
            images.append(('file', path))
    # unique, cap
    seen = set()
    unique = []
    for kind, path in images:
        if path not in seen and os.path.exists(path):
            seen.add(path)
            unique.append((kind, path))
    return unique[:args.limit]


def load(path):
    img = cv2.imread(path)
    if img is None:
        return None
    return img


def bench_model(model, images, rounds):
    # returns dict call -> avg seconds
    times = {'single': [], 'detect': []}
    loaded = [(p, load(p)) for _, p in images]
    loaded = [(p, im) for p, im in loaded if im is not None]
    if not loaded:
        return None
    # warmup
    model.ocr_single_line(loaded[0][1])
    model.detect_and_ocr(loaded[0][1])
    for _ in range(rounds):
        for _, im in loaded:
            t = time.perf_counter()
            model.ocr_single_line(im)
            times['single'].append(time.perf_counter() - t)
            t = time.perf_counter()
            model.detect_and_ocr(im)
            times['detect'].append(time.perf_counter() - t)
    return {k: sum(v) / len(v) for k, v in times.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default=None, help='collected dataset dir with index.jsonl')
    parser.add_argument('--images', default=None, help='glob of images')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--tiers', default='small', help='comma separated v6 tiers to test')
    args = parser.parse_args()

    images = collect_images(args)
    print(f'Benchmarking on {len(images)} images')

    results = {}

    v3 = OCR_MODEL.get_by_lang('cn')
    results['v3'] = bench_model(v3, images, args.rounds)

    from dev_tools.ocr_bench.v6_text_system import V6TextSystem
    for tier in args.tiers.split(','):
        tier = tier.strip()
        if not tier:
            continue
        try:
            m = V6TextSystem(tier)
            results[f'v6-{tier}'] = bench_model(m, images, args.rounds)
        except Exception as e:
            print(f'v6-{tier} unavailable: {e}')
            results[f'v6-{tier}'] = {'error': str(e)}

    base = results['v3']['detect'] if results.get('v3') else None
    print(f"\n{'model':<12}{'single(s)':>12}{'detect(s)':>12}{'vs v3':>10}  verdict")
    for name, r in results.items():
        if r is None or 'error' in r:
            print(f'{name:<12}ERROR: {r}')
            continue
        ratio = r['detect'] / base if base else float('inf')
        verdict = '' if name == 'v3' else ('ELIMINATED (>2x)' if ratio > 2 else 'pass')
        print(f"{name:<12}{r['single']:>12.4f}{r['detect']:>12.4f}{ratio:>9.1f}x  {verdict}")


if __name__ == '__main__':
    main()
