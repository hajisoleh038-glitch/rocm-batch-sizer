from rocm_batch_sizer.models import ModelProfile
from rocm_batch_sizer.sizer import activation_gb_per_batch, size_models, size_one


def test_activation_positive():
    profile = ModelProfile("m", 8, "bf16", 4096, 0.35, 88)
    assert activation_gb_per_batch(profile) > 0


def test_size_one_safe_batch():
    profile = ModelProfile("llama", 8, "bf16", 4096, 0.35, 88)
    row = size_one(profile, 192, 12)
    assert row["recommended_max_batch"] > 4
    assert row["flags"] == ["safe"]


def test_size_models_count():
    profiles = [ModelProfile("tiny", 1, "int8", 2048, 0.2, 80)]
    report = size_models(profiles, 64, 8)
    assert report["model_count"] == 1
