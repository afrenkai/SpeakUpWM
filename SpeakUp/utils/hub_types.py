from transformers import PretrainedConfig


class SpeakUpConfig(PretrainedConfig):
    model_type = "speakup"

    def __init__(
        self, encoder: dict | None = None, model: dict | None = None, objective: dict | None = None, **settings: object
    ) -> None:
        self.encoder = encoder or {}
        self.model = model or {}
        self.objective = objective or {}
        super().__init__(**settings)
