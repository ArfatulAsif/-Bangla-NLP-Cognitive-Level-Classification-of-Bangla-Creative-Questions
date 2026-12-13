"""Single source of truth for the BanglaBERT configuration (used by train.py and
by analysis/stimulus_effect so cached runs are shared and comparable)."""
from modeling.common.hf_models import HFClassifier
from modeling.common.torch_base import TrainConfig

MODEL_KEY = "m06_banglabert"
PRETRAINED = "csebuetnlp/banglabert"
KW = dict(lr=3e-5, epochs=4, batch_size=32, batch_size_pair=16, max_len_pair=256, max_len_single=96)


def make_classifier(seed: int = 42) -> HFClassifier:
    tc = TrainConfig(lr=KW["lr"], epochs=KW["epochs"], batch_size=KW["batch_size"], patience=2)
    return HFClassifier(PRETRAINED, tc, seed=seed, max_len_single=KW["max_len_single"], max_len_pair=KW["max_len_pair"],
                        head="cls", batch_size_pair=KW["batch_size_pair"])
