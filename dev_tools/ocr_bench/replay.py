"""
Replay the collected OCR dataset through the evaluation matrix.

Usage:
    python dev_tools/ocr_bench/replay.py --dataset <dir> [--tiers tiny,small] [--out results.json]

Matrix: model in {v3, v6-<tier>...} x flags in {A,B off; B on; A+B on}.
Writes a results JSON for report.py.

Baseline self-check: the (v3, A+B on) column must reproduce 100% of the
labels collected in production, otherwise the harness reports a bug.
"""
import argparse
import importlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import cv2

import module.config.server as server
from module.exception import ScriptError
from module.logger import logger
from module.ocr.flags import ocr_flags


class DummyButton:
    def __init__(self, name, shape):
        h, w = shape[:2]
        self.name = name
        self.area = (0, 0, w, h)
        self.button = (0, 0, w, h)


def load_rows(dataset):
    rows = []
    with open(os.path.join(dataset, 'index.jsonl'), 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_image(dataset, name):
    path = os.path.join(dataset, 'images', name)
    img = cv2.imread(path)
    return img


_WRAPPER_CACHE = {}


def get_wrapper(row, image_shape):
    key = (row['wrapper_module'], row['wrapper_class'], row['button'], row['lang'])
    if key in _WRAPPER_CACHE:
        return _WRAPPER_CACHE[key]
    mod = importlib.import_module(row['wrapper_module'])
    cls = getattr(mod, row['wrapper_class'])
    button = DummyButton(row['button'], image_shape)
    try:
        wrapper = cls(button, lang=row['lang'], name=row['button'])
    except TypeError:
        try:
            wrapper = cls(lang=row['lang'])
        except TypeError:
            wrapper = cls()
    _WRAPPER_CACHE[key] = wrapper
    return wrapper


def get_keyword_classes(row):
    classes = {}
    for matched in row.get('matched_list') or []:
        if not matched:
            continue
        kmod = matched.get('keyword_module')
        kcls = matched.get('keyword_class')
        if not kmod or not kcls:
            continue
        key = f'{kmod}.{kcls}'
        if key not in classes:
            mod = importlib.import_module(kmod)
            classes[key] = getattr(mod, kcls)
    return list(classes.values())


def labels(row):
    return [m for m in (row.get('matched_list') or []) if m]


def replay_row(wrapper, model, row, images, keyword_classes):
    """Returns (matched_ids, texts) where matched_ids are keyword ids found by replay."""
    wrapper.model = model
    if row['call'] == 'single':
        text = wrapper.ocr_single_line(images[0], direct_ocr=True)
        texts = [text]
    elif row['call'] == 'multi':
        texts = [t for t, _ in wrapper.ocr_multi_lines(images)]
    else:  # detect
        results = wrapper.detect_and_ocr(images[0], direct_ocr=True)
        texts = [r.ocr_text for r in results]

    matched_ids = set()
    for text in texts:
        if not isinstance(text, str):
            continue
        for klass in keyword_classes:
            try:
                kw = klass.find(text)
            except ScriptError:
                continue
            matched_ids.add(str(getattr(kw, 'id', kw)))
    return matched_ids, texts


def score_row(row, matched_ids):
    """
    A labeled row is a hit when every collected label id is reproduced.
    Rows without labels (digit classes, unmatched) are not scored.
    """
    lab = labels(row)
    if not lab:
        return None
    label_ids = {str(m['keyword']) for m in lab}
    return 1 if label_ids <= matched_ids else 0


def run_config(name, model_factory, disable_a, disable_b, rows, dataset):
    model = model_factory()
    stats = {
        'name': name, 'disable_a': disable_a, 'disable_b': disable_b,
        'scored': 0, 'hit': 0, 'per_area': {}, 'time_single': [], 'time_detect': [],
        'errors': 0,
    }
    for row in rows:
        images = []
        for f in ([row['image_file']] if row.get('image_file') else []) + row.get('image_files', []):
            img = load_image(dataset, f)
            if img is not None:
                images.append(img)
        if not images:
            continue
        try:
            wrapper = get_wrapper(row, images[0].shape)
            keyword_classes = get_keyword_classes(row)
            start = time.perf_counter()
            with ocr_flags.toggled(a=disable_a, b=disable_b):
                matched_ids, _ = replay_row(wrapper, model, row, images, keyword_classes)
            elapsed = time.perf_counter() - start
            stats['time_detect' if row['call'] == 'detect' else 'time_single'].append(elapsed)
            s = score_row(row, matched_ids)
            if s is not None:
                stats['scored'] += 1
                stats['hit'] += s
                area = row['wrapper_module']
                a = stats['per_area'].setdefault(area, {'scored': 0, 'hit': 0})
                a['scored'] += 1
                a['hit'] += s
        except Exception as e:
            stats['errors'] += 1
            logger.warning(f'replay error on row {row.get("time")}: {e}')
    stats['time_single_avg'] = (sum(stats['time_single']) / len(stats['time_single'])) if stats['time_single'] else None
    stats['time_detect_avg'] = (sum(stats['time_detect']) / len(stats['time_detect'])) if stats['time_detect'] else None
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--tiers', default='tiny,small', help='v6 tiers to test')
    parser.add_argument('--out', default=None, help='output results json')
    args = parser.parse_args()

    # SRC code paths branch on server.lang in many wrappers
    server.server = 'cn'
    server.lang = 'cn'

    rows = load_rows(args.dataset)
    print(f'Loaded {len(rows)} rows, {sum(1 for r in rows if labels(r))} labeled')

    from module.ocr.models import OCR_MODEL
    from dev_tools.ocr_bench.v6_text_system import V6TextSystem

    # columns: bare (A off B off), B only, A+B on
    configs = [
        ('v3_bare', lambda: OCR_MODEL.get_by_lang('cn'), True, True),
        ('v3_B', lambda: OCR_MODEL.get_by_lang('cn'), True, False),
        ('v3_AB_current', lambda: OCR_MODEL.get_by_lang('cn'), False, False),
    ]
    for tier in filter(None, (t.strip() for t in args.tiers.split(','))):
        configs.append((f'v6{tier}_bare', (lambda t: lambda: V6TextSystem(t))(tier), True, True))
        configs.append((f'v6{tier}_B', (lambda t: lambda: V6TextSystem(t))(tier), True, False))
        configs.append((f'v6{tier}_AB', (lambda t: lambda: V6TextSystem(t))(tier), False, False))

    results = []
    for name, factory, da, db in configs:
        print(f'Running {name} ...')
        results.append(run_config(name, factory, da, db, rows, args.dataset))
        r = results[-1]
        rate = r['hit'] / r['scored'] * 100 if r['scored'] else float('nan')
        print(f"  hit {r['hit']}/{r['scored']} ({rate:.1f}%), errors {r['errors']}")

    # Baseline self-check
    baseline = next((r for r in results if r['name'] == 'v3_AB_current'), None)
    if baseline and baseline['scored'] and baseline['hit'] < baseline['scored']:
        print('WARNING: baseline v3_AB_current did not reproduce all labels '
              f'({baseline["hit"]}/{baseline["scored"]}). Collection or replay has a bug.')

    out = args.out or os.path.join(args.dataset, 'results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f'Results written to {out}')


if __name__ == '__main__':
    main()
