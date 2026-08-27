"""
Render the markdown report from replay.py results.json.

Usage:
    python dev_tools/ocr_bench/report.py --results <results.json> [--out report.md]

Decision rules (agreed before looking at any results):
- Main:   total keyword hit rate of the best (v6 tier, +B) column >= v3_AB_current.
- Guard:  any task area with n >= 30 degrading more than 2pp vs v3_AB_current
          is flagged for manual review (not an automatic veto).
- Speed:  a tier whose avg latency > 2x v3 is eliminated (see speed_test.py).
"""
import argparse
import json
import os


def rate(r):
    return r['hit'] / r['scored'] * 100 if r.get('scored') else float('nan')


def fmt(r):
    return f"{r['hit']}/{r['scored']} ({rate(r):.1f}%)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    with open(args.results, 'r', encoding='utf-8') as f:
        results = json.load(f)
    by_name = {r['name']: r for r in results}
    baseline = by_name.get('v3_AB_current')

    lines = []
    add = lines.append
    add('# OCR Replay Report: PP-OCRv3 vs PP-OCRv6\n')

    add('## Overall keyword hit rate\n')
    add('| config | A | B | hit rate | single avg | detect avg | errors |')
    add('|---|---|---|---|---|---|---|')
    for r in results:
        ta = r.get('time_detect_avg')
        ts = r.get('time_single_avg')
        add(f"| {r['name']} | {'off' if r['disable_a'] else 'on'} | "
            f"{'off' if r['disable_b'] else 'on'} | {fmt(r)} | "
            f"{ts:.4f}s | {ta:.4f}s | {r['errors']} |")

    add('\n## Decision\n')
    if baseline is None:
        add('No baseline column found.')
    else:
        base_rate = rate(baseline)
        add(f'- Baseline (v3 + A + B): **{fmt(baseline)}**')
        if baseline['scored'] and baseline['hit'] < baseline['scored']:
            add(f"- ⚠️ Baseline self-check FAILED ({baseline['scored'] - baseline['hit']} rows "
                f"not reproduced). Fix collection/replay before trusting any number below.")
        candidates = [r for r in results if r['name'].startswith('v6') and r['name'].endswith('_B')]
        for c in sorted(candidates, key=lambda r: -rate(r)):
            verdict = 'PASS' if rate(c) >= base_rate else 'FAIL'
            add(f"- Main criterion {c['name']}: {fmt(c)} vs baseline {base_rate:.1f}% -> **{verdict}**")
            bare = by_name.get(c['name'][:-2] + '_bare')
            ab = by_name.get(c['name'][:-2] + '_AB')
            if bare:
                add(f"  - Bare model vs bare v3: {fmt(bare)} vs "
                    f"{fmt(by_name['v3_bare'])} (secondary criterion)")
            if ab:
                gain = rate(ab) - rate(c)
                add(f"  - A-class hack gain on v6: {rate(ab):.1f}% - {rate(c):.1f}% = "
                    f"{gain:+.1f}pp ({'A still helps, keep A' if gain > 0.5 else 'A is useless, can be removed'})")

        add('\n## Guard: per-area regressions vs baseline (>2pp with n>=30)\n')
        flagged = False
        for c in candidates:
            for area, a in c['per_area'].items():
                b = baseline['per_area'].get(area)
                if not b or a['scored'] < 30 or b['scored'] < 30:
                    continue
                diff = (a['hit'] / a['scored'] - b['hit'] / b['scored']) * 100
                if diff < -2:
                    flagged = True
                    add(f"- ⚠️ {c['name']} / {area}: {diff:+.1f}pp "
                        f"({a['hit']}/{a['scored']} vs {b['hit']}/{b['scored']}) -> manual review")
        if not flagged:
            add('- None.')

    add('\n## Per-area breakdown\n')
    areas = sorted({a for r in results for a in r['per_area']})
    header = ['area'] + [r['name'] for r in results]
    add('| ' + ' | '.join(header) + ' |')
    add('|' + '---|' * len(header))
    for area in areas:
        cells = [area]
        for r in results:
            a = r['per_area'].get(area)
            cells.append(f"{a['hit']}/{a['scored']}" if a else '-')
        add('| ' + ' | '.join(cells) + ' |')

    text = '\n'.join(lines) + '\n'
    out = args.out or os.path.join(os.path.dirname(args.results), 'report.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)
    print(f'Report written to {out}')


if __name__ == '__main__':
    main()
