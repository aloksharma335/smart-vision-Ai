class InferencePipeline:
    # ...existing code...

    def detect_objects(self, image_path: str, confidence_threshold: float = 0.5, iou_threshold: float = 0.45, max_det: int = 100, **kwargs):
        """
        Run YOLO detection on image_path.
        Accepts `confidence_threshold` for compatibility with callers.
        """
        # ensure model attribute name matches your implementation (self.yolo or self.detector)
        model = getattr(self, "yolo_model", None) or getattr(self, "detector", None)
        if model is None:
            raise RuntimeError("YOLO model not loaded")

        # forward any extra kwargs to ultralytics predict
        results = model.predict(source=image_path, conf=confidence_threshold, iou=iou_threshold, max_det=max_det, **kwargs)

        # ...existing postprocessing...
        return results
# ...existing code...