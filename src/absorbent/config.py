"""Загрузка и валидация конфигурации Absorbent из YAML."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def _config_candidates() -> tuple[Path, Path]:
    """Относительный XDG_CONFIG_HOME стандарт предписывает игнорировать."""
    directory = Path(os.environ.get("XDG_CONFIG_HOME", ""))
    if not directory.is_absolute():
        directory = Path.home() / ".config"
    return Path("config.yaml"), directory / "absorbent" / "config.yaml"


class ConfigError(Exception):
    """Ошибка конфигурации: отсутствующий файл, ключ или переменная окружения."""


# Ключ-заглушка для провайдеров без авторизации: клиент OpenAI SDK не
# принимает api_key=None, а подставлять ему реальный OPENAI_API_KEY из
# окружения нельзя — тот уехал бы на чужой (например, локальный) сервер.
PLACEHOLDER_API_KEY = "not-needed"

# Размер батча по умолчанию, если его не задали ни провайдер, ни модель.
DEFAULT_BATCH_SIZE: int = 1


@dataclass
class Provider:
    """Провайдер OpenAI-совместимого API."""

    name: str
    base_url: str
    api_key_env: str = ""
    batch_size: int = DEFAULT_BATCH_SIZE


@dataclass
class ModelSpec:
    """Спецификация модели в одной из категорий (stt, vision, llm)."""

    name: str
    provider: str = ""
    backend: str = ""
    whisper_model: str = ""
    model: str = ""
    default: bool = False
    # None означает «размер батча берётся у провайдера».
    batch_size: int | None = None

    @property
    def api_model(self) -> str:
        """Имя модели для API (для whisper-бэкенда не используется)."""
        return self.model or self.name


@dataclass
class Config:
    """Полностью разобранная конфигурация."""

    providers: dict[str, Provider] = field(default_factory=dict)
    stt: dict[str, ModelSpec] = field(default_factory=dict)
    vision: dict[str, ModelSpec] = field(default_factory=dict)
    llm: dict[str, ModelSpec] = field(default_factory=dict)

    def default_name(self, category: str) -> str | None:
        """Имя модели категории с default: true (или None, если дефолта нет)."""
        for spec in getattr(self, category).values():
            if spec.default:
                return spec.name
        return None

    def resolve(self, category: str, name: str | None = None) -> tuple[Provider, ModelSpec]:
        """Вернуть (provider, spec) для имени или дефолта категории."""
        table = getattr(self, category)
        if name is None:
            name = self.default_name(category)
            if name is None:
                raise ConfigError(f"в категории '{category}' не задана модель с default: true")
        if name not in table:
            valid = ", ".join(table) or "(нет моделей)"
            raise ConfigError(f"неизвестная модель '{name}' в категории '{category}'; доступны: {valid}")
        spec = table[name]
        return self._provider_for(spec), spec

    def _provider_for(self, spec: ModelSpec) -> Provider:
        if spec.backend == "whisper":
            return Provider(name="whisper", base_url="")
        if spec.provider not in self.providers:
            raise ConfigError(f"модель '{spec.name}' ссылается на неизвестного провайдера '{spec.provider}'")
        return self.providers[spec.provider]


def batch_size_for(provider: Provider, spec: ModelSpec) -> int:
    """Размер батча для модели: её значение перекрывает значение провайдера.

    Если у модели batch_size не задан (None), берётся размер батча провайдера.
    """
    return provider.batch_size if spec.batch_size is None else spec.batch_size


def api_key_from(provider: Provider) -> str | None:
    """Ключ API провайдера из переменной окружения; None при пустой api_key_env.

    None означает «своего ключа у провайдера нет»: клиенту OpenAI SDK его
    заменяет PLACEHOLDER_API_KEY (None SDK не принимает).
    """
    if not provider.api_key_env:
        return None
    value = os.environ.get(provider.api_key_env)
    if not value:
        raise ConfigError(f"missing env var {provider.api_key_env}")
    return value


def _positive_batch_size(value: object, message: str) -> int:
    """Проверить размер батча: строго положительное целое, bool целым не считается."""
    if type(value) is not int or value <= 0:
        raise ConfigError(message)
    return value


def _parse_model_table(raw: dict, category: str) -> dict[str, ModelSpec]:
    table: dict[str, ModelSpec] = {}
    for name, body in raw.items():
        if not isinstance(body, dict):
            raise ConfigError(f"модель '{name}' в категории '{category}' должна быть словарём")
        value = body.get("batch_size")
        batch_size = (
            None if value is None else
            _positive_batch_size(
                value,
                f"у модели '{name}' в категории '{category}' размер батча"
                " должен быть положительным целым числом",
            )
        )
        table[name] = ModelSpec(
            name=name,
            provider=str(body.get("provider", "")),
            backend=str(body.get("backend", "")),
            whisper_model=str(body.get("whisper_model", "")),
            model=str(body.get("model", "")),
            default=bool(body.get("default", False)),
            batch_size=batch_size,
        )
    return table


def load_config(path: str | None) -> Config:
    """Загрузить конфигурацию из path или первого существующего кандидата."""
    chosen: Path | None = None
    if path is not None:
        chosen = Path(path)
        if not chosen.is_file():
            raise ConfigError(f"файл конфигурации не найден: {path}")
    else:
        candidates = _config_candidates()
        chosen = next((p for p in candidates if p.is_file()), None)
        if chosen is None:
            raise ConfigError("конфигурация не найдена; искал: " + ", ".join(map(str, candidates)))
    with open(chosen, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"конфигурация '{chosen}' должна быть YAML-словарём")

    providers: dict[str, Provider] = {}
    for name, body in (raw.get("providers") or {}).items():
        if not isinstance(body, dict):
            raise ConfigError(f"провайдер '{name}' должен быть словарём")
        providers[name] = Provider(
            name=name,
            base_url=str(body.get("base_url", "")),
            api_key_env=str(body.get("api_key_env", "")),
            batch_size=(
                DEFAULT_BATCH_SIZE if "batch_size" not in body else
                _positive_batch_size(
                    body["batch_size"],
                    f"у провайдера '{name}' размер батча должен быть положительным целым числом",
                )
            ),
        )

    return Config(
        providers=providers,
        stt=_parse_model_table(raw.get("stt") or {}, "stt"),
        vision=_parse_model_table(raw.get("vision") or {}, "vision"),
        llm=_parse_model_table(raw.get("llm") or {}, "llm"),
    )
