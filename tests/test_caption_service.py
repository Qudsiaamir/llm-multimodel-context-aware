from multimodal_context import caption_service


def test_get_device_returns_supported_value():
    assert caption_service.get_device() in {"cpu", "cuda"}


def test_load_caption_model_caches_model(monkeypatch):
    calls = {"processor": 0, "model": 0}

    class FakeProcessorLoader:
        @staticmethod
        def from_pretrained(model_name):
            calls["processor"] += 1
            return f"processor:{model_name}"

    class FakeModel:
        def to(self, device):
            return f"model:{device}"

    class FakeModelLoader:
        @staticmethod
        def from_pretrained(model_name):
            calls["model"] += 1
            return FakeModel()

    monkeypatch.setattr(caption_service, "_caption_model", None)
    monkeypatch.setattr(caption_service, "MODEL_NAME_OR_PATH", "fake-model")
    monkeypatch.setattr(caption_service, "get_device", lambda: "cpu")
    monkeypatch.setattr(caption_service, "AutoProcessor", FakeProcessorLoader)
    monkeypatch.setattr(caption_service, "BlipForConditionalGeneration", FakeModelLoader)

    first_load = caption_service.load_caption_model()
    second_load = caption_service.load_caption_model()

    assert first_load == ("processor:fake-model", "model:cpu", "cpu")
    assert second_load == first_load
    assert calls == {"processor": 1, "model": 1}

