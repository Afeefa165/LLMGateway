class ProviderError(Exception):
    def __init__(
        self,
        provider: str,
        message: str,
        status_code: int | None = None
    ):
        self.provider = provider
        self.message = message
        self.status_code = status_code

        super().__init__(message)