"""Project-wide exception types."""


class HumanoidTeleopError(Exception):
    """Base class for errors raised by this package."""


class ConfigError(HumanoidTeleopError):
    """Configuration is missing, malformed, or inconsistent."""


class ModelError(HumanoidTeleopError):
    """The robot or scene model could not be loaded or does not match expectations."""


class RenderingUnavailableError(HumanoidTeleopError):
    """No OpenGL context could be created for offscreen rendering."""


class SourceError(HumanoidTeleopError):
    """A video or pose source could not be opened or read."""


class PerceptionError(HumanoidTeleopError):
    """The pose estimator could not be created or failed on a frame."""
