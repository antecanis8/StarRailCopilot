"""
Adapter wrapping rapidocr (PP-OCRv6) into the pponnxcr TextSystem API,
so it can be injected into SRC `Ocr` instances during offline benchmarks.

Usage:
    model = V6TextSystem('small')          # 'tiny' | 'small' | 'medium'
    text, score = model.ocr_single_line(img)
    results = model.detect_and_ocr(img)    # list of BoxedResult-like objects
"""
import numpy as np


class V6BoxedResult:
    def __init__(self, box, ocr_text, score, text_img=None):
        self.box = np.asarray(box, dtype=np.float32)
        self.ocr_text = ocr_text
        self.score = float(score)
        self.text_img = text_img

    def __str__(self):
        return f'BoxedResult[{self.ocr_text}, {self.score:.3f}]'

    __repr__ = __str__


class _DetectorShim:
    """Mimic pponnxcr TextDetector attributes that SRC touches."""

    def __init__(self, box_thresh=0.6, unclip_ratio=1.6):
        self.box_thresh = box_thresh
        self.unclip_ratio = unclip_ratio


class _RecognizerShim:
    def __init__(self):
        self.rec_batch_num = 1


class V6TextSystem:
    def __init__(self, model_type='small', drop_score=0.5):
        from rapidocr import RapidOCR
        self.model_type = model_type
        self.drop_score = drop_score
        self.text_detector = _DetectorShim(box_thresh=0.6)
        self.text_recognizer = _RecognizerShim()
        params = {}
        if model_type != 'small':
            from rapidocr.utils.typings import ModelType
            tier = ModelType[model_type.upper()]
            params = {
                'Det.model_type': tier,
                'Rec.model_type': tier,
            }
        self.engine = RapidOCR(params=params) if params else RapidOCR()

    # ------------------------------------------------------------------ api

    def ocr_single_line(self, img):
        res = self.engine(
            img, use_det=False, use_cls=False, use_rec=True)
        if res is None or not res.txts:
            return '', 0.0
        return res.txts[0], float(res.scores[0])

    def ocr_lines(self, img_list):
        return [self.ocr_single_line(img) for img in img_list]

    def detect_and_ocr(self, img, drop_score=None, unclip_ratio=None, box_thresh=None):
        if drop_score is None:
            drop_score = self.drop_score
        if box_thresh is None:
            box_thresh = self.text_detector.box_thresh
        res = self.engine(
            img, use_det=True, use_cls=False, use_rec=True,
            text_score=drop_score, box_thresh=box_thresh,
            unclip_ratio=unclip_ratio if unclip_ratio is not None else self.text_detector.unclip_ratio)
        if res is None or res.boxes is None or len(res.boxes) == 0:
            return []
        results = []
        for box, text, score in zip(res.boxes, res.txts, res.scores):
            results.append(V6BoxedResult(box, text, score))
        return results
