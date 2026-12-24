"""bobby: configurable Fisher forecasts for angular power spectra and supernovae.

    from bobby import Forecast
    fc = Forecast("configs/my_forecast.json")
    fc.run()

See README.md, FEATURES.md and configs/TEMPLATE.json.
"""
from .config import ConfigError, load_config
from .forecast import Forecast

__all__ = ["Forecast", "load_config", "ConfigError"]
