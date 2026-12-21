"""Exception hierarchy. Callers can catch ``AdvRagError`` to handle any library error."""


class AdvRagError(Exception):
    """Base class for all errors raised by advrag."""


class ConfigError(AdvRagError):
    """Invalid or missing configuration."""


class RegistryError(AdvRagError):
    """Unknown or duplicate component name in a registry."""


class BudgetExceededError(AdvRagError):
    """An LLM call was refused because it could push spend past a configured limit."""


class NoRecordedResponseError(AdvRagError, KeyError):
    """No LLM is connected, and this exact request has no response recorded ahead of time."""

    def __str__(self) -> str:  # KeyError would show the message in quotes
        return str(self.args[0])


class PricingNotFoundError(AdvRagError):
    """No price is configured for a model, so its cost cannot be tracked (calls are refused)."""
