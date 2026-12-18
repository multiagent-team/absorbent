"""Тесты конфигурации: парсинг YAML, поиск файла, резолв моделей, ключи API."""

from __future__ import annotations

from pathlib import Path

import pytest

from absorbent.config import (
    DEFAULT_BATCH_SIZE,
    Config,
    ConfigError,
    ModelSpec,
    Provider,
    api_key_from,
    batch_size_for,
    load_config,
)

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def _repo_cfg() -> Config:
    return load_config(str(REPO_CONFIG))


class TestLoadConfig:
    def test_explicit_path(self, sample_config: Path) -> None:
        cfg = load_config(str(sample_config))
        assert isinstance(cfg, Config)
        # Провайдеры из штатного файла.
        assert set(cfg.providers) == {"deepseek", "llama-swap", "mistral"}
        assert cfg.providers["deepseek"].base_url == "https://api.deepseek.com"
        assert cfg.providers["deepseek"].api_key_env == "DEEPSEEK_API_KEY"
        assert cfg.providers["llama-swap"].api_key_env == ""
        # Категории моделей.
        assert set(cfg.stt) == {"whisper-turbo", "voxtral-transcribe-2"}
        assert cfg.stt["whisper-turbo"].backend == "whisper"
        assert cfg.stt["whisper-turbo"].whisper_model == "turbo"
        assert cfg.stt["whisper-turbo"].default is True
        assert cfg.stt["voxtral-transcribe-2"].backend == "voxtral"
        assert cfg.stt["voxtral-transcribe-2"].provider == "mistral"
        assert cfg.stt["voxtral-transcribe-2"].model == "voxtral-mini-latest"
        assert cfg.stt["voxtral-transcribe-2"].api_model == "voxtral-mini-latest"
        assert cfg.vision["deepseek-flash"].default is True
        assert cfg.llm["deepseek-flash"].default is True
        assert not cfg.llm["deepseek-v4-pro"].default

    def test_missing_explicit_path(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="не найден"):
            load_config(str(tmp_path / "nope.yaml"))

    def test_search_order(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        user = tmp_path / "xdg/absorbent/config.yaml"
        user.parent.mkdir(parents=True)
        user.write_text("providers: {user: {}}")
        assert "user" in load_config(None).providers
        (tmp_path / "config.yaml").write_text("providers: {local: {}}")
        assert "local" in load_config(None).providers
        assert "user" in load_config(str(user)).providers

    @pytest.mark.parametrize("value", [None, "", "relative"])
    def test_xdg_fallback(self, tmp_path, monkeypatch, value):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        if value is None:
            monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        else:
            monkeypatch.setenv("XDG_CONFIG_HOME", value)
        user = tmp_path / ".config/absorbent/config.yaml"
        with pytest.raises(ConfigError) as err:
            load_config(None)
        assert str(user) in str(err.value)
        user.parent.mkdir(parents=True)
        user.write_text("providers: {home: {}}")
        assert "home" in load_config(None).providers

    def test_non_dict_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("- just\n- a\n- list\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="YAML-словарём"):
            load_config(str(path))

    def test_provider_must_be_dict(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("providers:\n  bad: 42\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="словарём"):
            load_config(str(path))

    def test_model_must_be_dict(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("llm:\n  bad: 42\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="словарём"):
            load_config(str(path))


class TestResolve:
    def test_defaults(self) -> None:
        cfg = _repo_cfg()
        stt_provider, stt_spec = cfg.resolve("stt")
        assert stt_spec.name == "whisper-turbo"
        assert stt_provider.name == "whisper"  # whisper-бэкенд не имеет провайдера.
        assert stt_provider.base_url == ""
        _, vision_spec = cfg.resolve("vision")
        assert vision_spec.name == "deepseek-flash"
        _, llm_spec = cfg.resolve("llm")
        assert llm_spec.name == "deepseek-flash"

    def test_named(self) -> None:
        cfg = _repo_cfg()
        provider, spec = cfg.resolve("vision", "gemma4-26b-vision")
        assert spec.name == "gemma4-26b-vision"
        assert provider.name == "llama-swap"
        assert provider.base_url == "http://127.0.0.1:12434/v1"

    def test_unknown_name_lists_valid(self) -> None:
        cfg = _repo_cfg()
        with pytest.raises(ConfigError) as err:
            cfg.resolve("stt", "no-such")
        assert "неизвестная модель 'no-such'" in str(err.value)
        assert "whisper-turbo" in str(err.value)
        assert "voxtral" in str(err.value)

    def test_no_default_in_category(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text(
            "providers:\n  p: {base_url: u, api_key_env: K}\nvision:\n  m1: {provider: p}\n",
            encoding="utf-8",
        )
        cfg = load_config(str(path))
        with pytest.raises(ConfigError, match="default: true"):
            cfg.resolve("vision")

    def test_unknown_provider(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("llm:\n  m1: {provider: ghost, default: true}\n", encoding="utf-8")
        cfg = load_config(str(path))
        with pytest.raises(ConfigError, match="ghost"):
            cfg.resolve("llm")

    def test_empty_category(self) -> None:
        cfg = Config()
        with pytest.raises(ConfigError, match="не задана модель"):
            cfg.resolve("stt")

    def test_api_model_falls_back_to_name(self) -> None:
        spec = ModelSpec(name="only-name", provider="p")
        assert spec.api_model == "only-name"
        assert spec.default is False
        assert spec.whisper_model == ""


class TestApiKey:
    def test_empty_env_name_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SOME_VAR", raising=False)
        assert api_key_from(Provider(name="p", base_url="u", api_key_env="")) is None

    def test_missing_env_var_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ABSORBENT_MISSING_KEY", raising=False)
        with pytest.raises(ConfigError, match="missing env var ABSORBENT_MISSING_KEY"):
            api_key_from(Provider(name="p", base_url="u", api_key_env="ABSORBENT_MISSING_KEY"))

    def test_present_env_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ABSORBENT_TEST_KEY", "sekret")
        assert api_key_from(Provider(name="p", base_url="u", api_key_env="ABSORBENT_TEST_KEY")) == "sekret"


class TestDefaultName:
    def test_repo_config_defaults(self) -> None:
        cfg = _repo_cfg()
        assert cfg.default_name("stt") == "whisper-turbo"
        assert cfg.default_name("vision") == "deepseek-flash"
        assert cfg.default_name("llm") == "deepseek-flash"

    def test_none_without_default(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("providers:\n  p: {base_url: u}\nllm:\n  m1: {provider: p}\n",
                        encoding="utf-8")
        assert load_config(str(path)).default_name("llm") is None

    def test_none_for_empty_category(self) -> None:
        assert Config().default_name("vision") is None


class TestBatchSize:
    """Размер батча: значения по умолчанию, приоритет модели и ошибки."""

    def test_provider_default_and_explicit(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text(
            "providers:\n"
            "  plain: {base_url: u}\n"
            "  sized: {base_url: u, batch_size: 4}\n",
            encoding="utf-8",
        )
        cfg = load_config(str(path))
        assert DEFAULT_BATCH_SIZE == 1
        assert cfg.providers["plain"].batch_size == DEFAULT_BATCH_SIZE
        assert cfg.providers["sized"].batch_size == 4

    def test_model_default_null_and_explicit(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text(
            "providers:\n  p: {base_url: u, batch_size: 2}\n"
            "llm:\n"
            "  absent: {provider: p}\n"
            "  nulled: {provider: p, batch_size: null}\n"
            "  sized: {provider: p, batch_size: 8}\n",
            encoding="utf-8",
        )
        cfg = load_config(str(path))
        assert cfg.llm["absent"].batch_size is None
        assert cfg.llm["nulled"].batch_size is None
        assert cfg.llm["sized"].batch_size == 8

    def test_model_value_overrides_provider(self) -> None:
        provider = Provider(name="p", base_url="u", batch_size=5)
        assert batch_size_for(provider, ModelSpec(name="m", batch_size=9)) == 9

    def test_missing_model_value_falls_back_to_provider(self) -> None:
        provider = Provider(name="p", base_url="u", batch_size=7)
        assert batch_size_for(provider, ModelSpec(name="m")) == 7

    @pytest.mark.parametrize("raw", ["0", "-2", '"3"', "true"])
    def test_provider_batch_rejected(self, tmp_path: Path, raw: str) -> None:
        path = tmp_path / "config.yaml"
        path.write_text(f"providers:\n  p: {{base_url: u, batch_size: {raw}}}\n", encoding="utf-8")
        with pytest.raises(ConfigError) as err:
            load_config(str(path))
        assert str(err.value) == "у провайдера 'p' размер батча должен быть положительным целым числом"

    @pytest.mark.parametrize("raw", ["0", "-2", '"3"', "true"])
    def test_model_batch_rejected(self, tmp_path: Path, raw: str) -> None:
        path = tmp_path / "config.yaml"
        path.write_text(f"llm:\n  m: {{provider: p, batch_size: {raw}}}\n", encoding="utf-8")
        with pytest.raises(ConfigError) as err:
            load_config(str(path))
        assert str(err.value) == (
            "у модели 'm' в категории 'llm' размер батча должен быть положительным целым числом"
        )
