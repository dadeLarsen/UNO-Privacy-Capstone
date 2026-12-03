from dataclasses import replace
from typing import get_args

import pytest

from model_service import settings as settings_module
from model_service.settings import DEFAULT_CONDITIONS, DEFAULT_REWRITE_CONDITIONS, RewriteStyle, Settings


@pytest.fixture(autouse=True)
def no_service_environment(monkeypatch):
    for name in ("MODEL_SERVICE_CONDITION", "MODEL_SERVICE_REWRITE_CONDITION", "MODEL_SERVICE_DEVICE",
                 "MODEL_SERVICE_IDLE_RELEASE_SECONDS"):
        monkeypatch.delenv(name, raising=False)


# A CUDA build of llama.cpp answers no while it sees no NVIDIA GPU, as a build without a GPU backend does.
@pytest.mark.parametrize("sees_gpu, device", [(True, "gpu"), (False, "cpu")])
def test_the_default_condition_follows_what_llama_cpp_can_use(monkeypatch, sees_gpu, device):
    monkeypatch.setattr(settings_module, "gpu_offload_supported", lambda: sees_gpu)
    settings = Settings.from_env()
    assert settings.condition is None
    assert settings.condition_path == DEFAULT_CONDITIONS[device]
    assert settings.rewrite_condition_paths == DEFAULT_REWRITE_CONDITIONS[device]


def test_a_device_picks_its_default_conditions_whatever_the_hardware(monkeypatch):
    monkeypatch.setattr(settings_module, "gpu_offload_supported", lambda: False)
    assert Settings(device="gpu").condition_path == DEFAULT_CONDITIONS["gpu"]
    assert Settings(device="gpu").rewrite_condition_paths == DEFAULT_REWRITE_CONDITIONS["gpu"]
    monkeypatch.setenv("MODEL_SERVICE_DEVICE", "CPU")
    assert Settings.from_env().condition_path == DEFAULT_CONDITIONS["cpu"]


@pytest.mark.parametrize("device", ["gpu", "cpu"])
def test_every_style_has_a_default_rewrite_condition_on_each_device(device):
    conditions = DEFAULT_REWRITE_CONDITIONS[device]
    assert tuple(conditions) == get_args(RewriteStyle) == ("paraphrase", "simplify_for_kids", "simplify_for_adults")
    assert all(path.is_file() for path in conditions.values())


def test_a_given_rewrite_condition_runs_for_every_style_and_may_come_with_a_device(monkeypatch):
    given = DEFAULT_REWRITE_CONDITIONS["cpu"]["paraphrase"]
    # The device still picks the classifier's default condition; the rewrite condition names its own device.
    settings = Settings(rewrite_condition=str(given), device="gpu")
    assert settings.rewrite_condition_paths == dict.fromkeys(get_args(RewriteStyle), given)
    assert settings.condition_path == DEFAULT_CONDITIONS["gpu"]
    monkeypatch.setenv("MODEL_SERVICE_REWRITE_CONDITION", str(given))
    assert Settings.from_env().rewrite_condition == given


def test_only_gpu_and_cpu_name_a_device():
    # The conditions say gpu, whichever GPU backend llama.cpp was built with.
    with pytest.raises(ValueError, match="device must be gpu, cpu, or unset, not 'cuda'"):
        Settings(device="cuda")


def test_a_given_condition_is_kept(monkeypatch):
    given = DEFAULT_CONDITIONS["cpu"]
    assert Settings(condition=str(given)).condition_path == given
    monkeypatch.setenv("MODEL_SERVICE_CONDITION", str(given))
    assert Settings.from_env().condition == given


def test_a_condition_plus_a_device_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="a condition or a device, not both"):
        Settings(condition=DEFAULT_CONDITIONS["cpu"], device="cpu")
    monkeypatch.setenv("MODEL_SERVICE_CONDITION", str(DEFAULT_CONDITIONS["cpu"]))
    monkeypatch.setenv("MODEL_SERVICE_DEVICE", "cpu")
    with pytest.raises(ValueError, match="a condition or a device, not both"):
        Settings.from_env()


def test_a_device_flag_alone_is_not_mistaken_for_a_condition_plus_a_device():
    # __main__ applies flags with replace(), which validates again.
    settings = replace(Settings.from_env(), device="cpu")
    assert settings.condition is None
    assert settings.condition_path == DEFAULT_CONDITIONS["cpu"]


def test_the_idle_release_time_defaults_to_five_minutes_and_must_be_positive(monkeypatch):
    assert Settings.from_env().idle_release_seconds == 300
    monkeypatch.setenv("MODEL_SERVICE_IDLE_RELEASE_SECONDS", "45")
    assert Settings.from_env().idle_release_seconds == 45
    with pytest.raises(ValueError, match="idle_release_seconds must be positive"):
        Settings(idle_release_seconds=0)


def test_a_missing_condition_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        Settings(condition=tmp_path / "missing.toml")
