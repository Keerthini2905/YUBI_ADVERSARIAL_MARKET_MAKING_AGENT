"""Validated risk limits and strategy parameter schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import orjson
from pydantic import BaseModel, Field, model_validator


class RiskLimits(BaseModel):
    """Hard risk limits enforced by the independent RiskGate."""

    max_position: int = Field(default=40, gt=0)
    max_notional: int = Field(default=1_000_000, gt=0)
    max_order_size: int = Field(default=15, gt=0)
    max_orders_per_sec: int = Field(default=120, gt=0)
    price_band_ticks: int = Field(default=100, gt=0)
    max_drawdown_ticks: int = Field(default=5_000, gt=0)
    max_loss_per_window_ticks: int = Field(default=3_000, gt=0)
    loss_window_ms: int = Field(default=10_000, gt=0)
    stale_data_ms: int = Field(default=2_000, gt=0)
    max_rejects_window: int = Field(default=10, gt=0)
    reject_window_ms: int = Field(default=5_000, gt=0)
    reject_pause_ms: int = Field(default=500, gt=0)

    @classmethod
    def from_file(cls, path: Path | str) -> RiskLimits:
        """Load and validate RiskLimits from JSON file."""
        data = orjson.loads(Path(path).read_bytes())
        return cls.model_validate(data)


class ToxicityWeights(BaseModel):
    """Logistic regression weights for toxicity scoring."""

    bias: float = -2.2
    ofi: float = 1.2
    trade_imb: float = 1.4
    vpin: float = 1.8
    markout: float = 1.6


class StrategyParams(BaseModel):
    """Calibrated strategy parameters loaded from config/params.json."""

    gamma: float = Field(default=0.08, gt=0.0)
    tau: float = Field(default=10.0, gt=0.0)
    base_size: int = Field(default=4, gt=0)
    k_default: float = Field(default=0.8, gt=0.0)
    sigma_ewma_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    quote_interval_ms: int = Field(default=10, ge=1)
    stale_requote_ticks: int = Field(default=2, ge=1)
    tox_weights: ToxicityWeights = Field(default_factory=ToxicityWeights)
    tox_widen_alpha: float = Field(default=1.5, ge=0.0)
    tox_thresh_widen: float = Field(default=0.30, gt=0.0, lt=1.0)
    tox_thresh_one_sided: float = Field(default=0.60, gt=0.0, lt=1.0)
    tox_thresh_pull: float = Field(default=0.85, gt=0.0, lt=1.0)
    tox_hysteresis: float = Field(default=0.05, ge=0.0, lt=0.25)
    pull_cooldown_ms: int = Field(default=250, ge=1)
    regime_gamma_scale: dict[str, float] = Field(
        default_factory=lambda: {"CALM": 1.0, "VOLATILE": 1.5, "TRENDING": 1.3}
    )
    regime_spread_scale: dict[str, float] = Field(
        default_factory=lambda: {"CALM": 1.0, "VOLATILE": 1.4, "TRENDING": 1.25}
    )
    regime_size_scale: dict[str, float] = Field(
        default_factory=lambda: {"CALM": 1.0, "VOLATILE": 0.7, "TRENDING": 0.8}
    )
    soft_limit_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    unwind_aggressive_ratio: float = Field(default=0.90, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_thresholds(self) -> StrategyParams:
        if not (self.tox_thresh_widen < self.tox_thresh_one_sided < self.tox_thresh_pull):
            raise ValueError("Toxicity thresholds must satisfy widen < one_sided < pull")
        return self

    @classmethod
    def from_file(cls, path: Path | str) -> StrategyParams:
        """Load and validate StrategyParams from JSON file."""
        data = orjson.loads(Path(path).read_bytes())
        return cls.model_validate(data)


ProfileName = Literal["safe", "balanced", "tournament"]
