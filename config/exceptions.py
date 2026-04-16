"""config/exceptions.py — Config-layer exception types."""


class ConfigurationError(Exception):
    """Raised when config values are inconsistent across sources."""
