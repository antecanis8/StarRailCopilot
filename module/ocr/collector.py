import hashlib
import json
import os
import threading
import time

from module.logger import logger

_COLLECT_DIR = os.environ.get('SRC_OCR_COLLECT', '')
ENABLED = bool(_COLLECT_DIR)


def image_hash(image) -> str:
    import numpy as np
    return hashlib.md5(np.ascontiguousarray(image).tobytes()).hexdigest()


class OcrCollector:
    """
    Collect OCR samples during normal runs, enabled by environment variable:

        SRC_OCR_COLLECT=./screenshots/ocr_dataset python gui.py

    Writes `<dir>/index.jsonl` and cropped images to `<dir>/images/`.
    Every hook is wrapped in try/except and never breaks the main flow.
    """
    MAX_PER_BUTTON = 10

    def __init__(self, folder):
        self.folder = folder
        self.image_dir = os.path.join(folder, 'images')
        os.makedirs(self.image_dir, exist_ok=True)
        self.index_file = os.path.join(folder, 'index.jsonl')
        self._lock = threading.Lock()
        self._seen = set()
        self._count = {}
        self._local = threading.local()
        self._load_existing()
        import atexit
        atexit.register(self._flush)

    def _load_existing(self):
        if not os.path.exists(self.index_file):
            return
        with open(self.index_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                self._seen.add((row['button'], row['image']))
                self._count[row['button']] = self._count.get(row['button'], 0) + 1

    # ------------------------------------------------------------------ hooks

    @property
    def _pending(self):
        if not hasattr(self._local, 'pending'):
            self._local.pending = None
        return self._local.pending

    def _flush(self):
        row = self._pending
        if row is None:
            return
        self._local.pending = None
        self._write(row)

    def _write(self, row):
        with self._lock:
            with open(self.index_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')

    def _save_image(self, image) -> str:
        digest = image_hash(image)
        file = f'{digest}.png'
        path = os.path.join(self.image_dir, file)
        if not os.path.exists(path):
            from PIL import Image
            Image.fromarray(image).save(path)
        return file

    def _base_row(self, ocr, call) -> dict:
        import module.config.server as server
        return {
            'time': round(time.time(), 3),
            'server': server.lang,
            'lang': ocr.lang,
            'wrapper_class': type(ocr).__name__,
            'wrapper_module': type(ocr).__module__,
            'button': ocr.name,
            'call': call,
        }

    def _over_limit(self, button) -> bool:
        return self._count.get(button, 0) >= self.MAX_PER_BUTTON

    def capture_multi(self, ocr, image_list):
        """Like capture() but for ocr_multi_lines(), one row with many images."""
        if not ENABLED:
            return
        try:
            self._flush()
            if self._over_limit(ocr.name):
                self._local.pending = None
                return
            row = self._base_row(ocr, call='pending')
            hashes = [image_hash(image) for image in image_list]
            row['image'] = hashlib.md5(''.join(hashes).encode()).hexdigest()
            if (ocr.name, row['image']) in self._seen:
                self._local.pending = None
                return
            row['image_files'] = [self._save_image(image) for image in image_list]
            self._seen.add((ocr.name, row['image']))
            self._local.pending = row
        except Exception as e:
            logger.warning(f'OcrCollector.capture_multi failed: {e}')
            self._local.pending = None

    def capture(self, ocr, image, direct_ocr=False):
        """
        Called after crop and before pre_process, so the saved image is the
        raw input the OCR pipeline received in production.
        """
        if not ENABLED:
            return
        try:
            self._flush()
            if self._over_limit(ocr.name):
                self._local.pending = None
                return
            row = self._base_row(ocr, call='pending')
            row['image'] = image_hash(image)
            row['image_file'] = self._save_image(image)
            row['direct_ocr'] = bool(direct_ocr)
            if (ocr.name, row['image']) in self._seen:
                self._local.pending = None
                return
            self._seen.add((ocr.name, row['image']))
            self._local.pending = row
        except Exception as e:
            logger.warning(f'OcrCollector.capture failed: {e}')
            self._local.pending = None

    def record_single(self, ocr, raw_result, score=None):
        """raw_result is the string before after_process()."""
        if not ENABLED:
            return
        try:
            row = self._pending
            if row is None:
                return
            row['call'] = 'single'
            row['raw_text'] = raw_result
            row['score'] = score
            row['weak_format_matched'] = self._weak_check(ocr, raw_result)
            # Not flushed here: matched_single_line() may add match info soon.
        except Exception as e:
            logger.warning(f'OcrCollector.record_single failed: {e}')
            self._local.pending = None

    def record_detect(self, ocr, results):
        """results: list of BoxedResult before after_process()."""
        if not ENABLED:
            return
        try:
            row = self._pending
            if row is None:
                return
            row['call'] = 'detect'
            row['raw_texts'] = [
                {'text': r.ocr_text, 'score': float(r.score)} for r in results
            ]
        except Exception as e:
            logger.warning(f'OcrCollector.record_detect failed: {e}')
            self._local.pending = None

    def record_multi(self, ocr, raw_results):
        """raw_results: list of (text, score) before after_process()."""
        if not ENABLED:
            return
        try:
            row = self._pending
            if row is None:
                return
            row['call'] = 'multi'
            row['raw_texts'] = [
                {'text': t, 'score': float(s) if s is not None else None}
                for t, s in raw_results
            ]
        except Exception as e:
            logger.warning(f'OcrCollector.record_multi failed: {e}')
            self._local.pending = None

    def record_match(self, ocr, keyword):
        """keyword: matched Keyword object, or None. Appends, does not flush."""
        if not ENABLED:
            return
        try:
            row = self._pending
            if row is None:
                return
            if keyword is None:
                matched = None
            else:
                matched = {
                    'keyword': str(getattr(keyword, 'id', keyword)),
                    'name': str(keyword),
                    'keyword_class': type(keyword).__name__,
                    'keyword_module': type(keyword).__module__,
                    'by': 'fuzzy',
                }
            row.setdefault('matched_list', []).append(matched)
            self._count[ocr.name] = self._count.get(ocr.name, 0) + 1
        except Exception as e:
            logger.warning(f'OcrCollector.record_match failed: {e}')
            self._local.pending = None

    def finalize(self):
        """Flush the pending row. Call at the end of matched_* methods."""
        if not ENABLED:
            return
        try:
            self._flush()
        except Exception as e:
            logger.warning(f'OcrCollector.finalize failed: {e}')
            self._local.pending = None

    def drop(self):
        """Discard pending row without writing."""
        if not ENABLED:
            return
        self._local.pending = None

    # ------------------------------------------------------------------ utils

    @staticmethod
    def _weak_check(ocr, raw_result) -> bool | None:
        """
        Cheap sanity check for digit wrappers which have no keyword labels.
        """
        try:
            from module.ocr.ocr import Digit, DigitCounter
            if isinstance(ocr, DigitCounter):
                return '/' in raw_result
            if isinstance(ocr, Digit):
                import re
                return bool(re.search(r'\d', raw_result))
        except Exception:
            pass
        return None


_collector = None


def get_collector():
    global _collector
    if not ENABLED:
        return None
    if _collector is None:
        _collector = OcrCollector(_COLLECT_DIR)
        logger.info(f'OcrCollector enabled, saving to {_COLLECT_DIR}')
    return _collector


def capture(ocr, image, direct_ocr=False):
    if ENABLED:
        get_collector().capture(ocr, image, direct_ocr=direct_ocr)


def record_single(ocr, raw_result, score=None):
    if ENABLED:
        get_collector().record_single(ocr, raw_result, score)


def record_detect(ocr, results):
    if ENABLED:
        get_collector().record_detect(ocr, results)


def record_multi(ocr, raw_results):
    if ENABLED:
        get_collector().record_multi(ocr, raw_results)


def capture_multi(ocr, image_list):
    if ENABLED:
        get_collector().capture_multi(ocr, image_list)


def record_match(ocr, keyword):
    if ENABLED:
        get_collector().record_match(ocr, keyword)


def finalize():
    if ENABLED:
        get_collector().finalize()


def drop():
    if ENABLED:
        get_collector().drop()
