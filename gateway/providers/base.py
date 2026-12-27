from abc import ABC, abstractmethod

from abc import ABC, abstractmethod


class BaseProvider(ABC):

    @abstractmethod
    async def chat(self, request):
        pass
