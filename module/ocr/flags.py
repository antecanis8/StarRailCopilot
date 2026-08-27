import threading
from contextlib import contextmanager


class OcrFlags:
    """
    Toggles to disable buckets of OCR special-handling, for offline benchmarks only.

    - Bucket A: compensations of model recognition errors (e.g. replacing
      mis-recognized characters like `Oh` -> `0h`, dropping redundant characters).
    - Bucket B: compensations of game UI conditions (e.g. extracting white letters
      from complex backgrounds, enlarging small boxes, prefix matching of truncated
      text).
    - Bucket C (not toggleable): pure value parsing (regex, digit extraction) and
      inference configs (`rec_batch_num`).

    Both are enabled in production. `dev_tools/ocr_bench/` replays turn them off
    to measure how much each bucket still contributes.
    """

    def __init__(self):
        self.disable_a = False
        self.disable_b = False
        self._local = threading.local()

    def _stack(self):
        if not hasattr(self._local, 'stack'):
            self._local.stack = [(False, False)]
        return self._local.stack

    @property
    def a_disabled(self):
        return self.disable_a or self._stack()[-1][0]

    @property
    def b_disabled(self):
        return self.disable_b or self._stack()[-1][1]

    @contextmanager
    def toggled(self, a=None, b=None):
        """
        Temporarily disable buckets within the context.
        Pass a=False/b=False style values where True means "disabled".
        """
        prev = self._stack()[-1]
        current = (
            prev[0] if a is None else bool(a),
            prev[1] if b is None else bool(b),
        )
        self._stack().append(current)
        try:
            yield self
        finally:
            self._stack().pop()


ocr_flags = OcrFlags()
