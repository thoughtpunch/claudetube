"""Compatibility provider for existing claude-code configurations and imports."""

from claudetube.providers.capabilities import PROVIDER_INFO, ProviderInfo
from claudetube.providers.host import HostProvider


class ClaudeCodeProvider(HostProvider):
    @property
    def info(self) -> ProviderInfo:
        return PROVIDER_INFO["claude-code"]
