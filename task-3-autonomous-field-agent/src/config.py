"""Application configuration for the Autonomous Field Agent."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOWED_JWT_ALGORITHMS: frozenset[str] = frozenset(
    {"RS256", "RS384", "RS512", "ES256", "HS256"}
)
ASYMMETRIC_JWT_ALGORITHMS: frozenset[str] = frozenset(
    {"RS256", "RS384", "RS512", "ES256"}
)

_INSECURE_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "",
        "changeme",
        "change-me",
        "secret",
        "your-secret-key",
        "your_jwt_secret_key_here",
        "your_api_key_here",
        "placeholder",
        "dev-secret",
        "test-secret",
    }
)


def _is_insecure_secret(value: str) -> bool:
    normalized = value.strip().lower()
    return normalized in _INSECURE_PLACEHOLDERS or len(value.strip()) < 32


class Settings(BaseSettings):
    """Settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    ENVIRONMENT: Literal["development", "test", "staging", "production"] = "production"

    JWT_ALGORITHM: str = "RS256"
    JWT_SECRET_KEY: Optional[SecretStr] = Field(default=None)
    JWT_PRIVATE_KEY: Optional[SecretStr] = Field(default=None)
    JWT_PUBLIC_KEY: Optional[str] = Field(default=None)
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=30, ge=1, le=1440)
    JWT_ISSUER: str = Field(default="datheon-agent-auth", min_length=1, max_length=256)
    JWT_AUDIENCE: str = Field(default="datheon-agent-api", min_length=1, max_length=256)

    APPROVAL_FINANCIAL_THRESHOLD: Decimal = Field(
        default=Decimal("500.00"), ge=Decimal("0.00")
    )
    PREVENT_SELF_APPROVAL: bool = True

    GEMINI_API_KEY: Optional[SecretStr] = Field(default=None)

    @field_validator("JWT_ALGORITHM")
    @classmethod
    def validate_jwt_algorithm(cls, value: str) -> str:
        alg = value.strip()
        if alg not in ALLOWED_JWT_ALGORITHMS:
            raise ValueError(
                f"Unsupported JWT_ALGORITHM '{alg}'. "
                f"Allowed algorithms: {sorted(ALLOWED_JWT_ALGORITHMS)}."
            )
        return alg

    @model_validator(mode="after")
    def validate_security_posture(self) -> "Settings":
        is_prod_like = self.ENVIRONMENT in {"production", "staging"}

        if is_prod_like:
            if self.JWT_ALGORITHM not in ASYMMETRIC_JWT_ALGORITHMS:
                raise ValueError(
                    "Production and staging require an asymmetric JWT_ALGORITHM."
                )
            if not self.JWT_PUBLIC_KEY or not self.JWT_PUBLIC_KEY.strip():
                raise ValueError(
                    "JWT_PUBLIC_KEY is required in production and staging."
                )

        if self.JWT_ALGORITHM == "HS256":
            if self.JWT_SECRET_KEY is None or _is_insecure_secret(
                self.JWT_SECRET_KEY.get_secret_value()
            ):
                raise ValueError(
                    "JWT_SECRET_KEY must be at least 32 characters for HS256."
                )
        else:
            has_pub = bool(self.JWT_PUBLIC_KEY and self.JWT_PUBLIC_KEY.strip())
            has_priv = bool(
                self.JWT_PRIVATE_KEY
                and self.JWT_PRIVATE_KEY.get_secret_value().strip()
            )
            if not (has_pub or has_priv):
                raise ValueError(
                    f"Asymmetric algorithm {self.JWT_ALGORITHM} requires "
                    "JWT_PUBLIC_KEY and/or JWT_PRIVATE_KEY."
                )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()
