"""Request priority and cooperative cancellation between GPU submissions."""

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar


class ForecastAbandoned(Exception):
    pass


forecast_abandoned = ContextVar('forecast_abandoned', default=None)


def check_forecast():
    abandoned = forecast_abandoned.get()
    if abandoned is not None and abandoned():
        raise ForecastAbandoned()


class PolicyAdmission:
    def __init__(self):
        self.changed = asyncio.Condition()
        self.active = False
        self.waiters = []

    @asynccontextmanager
    async def slot(self, priority):
        ticket = priority, object()
        async with self.changed:
            self.waiters.append(ticket)
            try:
                await self.changed.wait_for(
                    lambda: not self.active and min(self.waiters, key=lambda item: item[0]) is ticket
                )
                self.active = True
            finally:
                self.waiters.remove(ticket)
                self.changed.notify_all()
        try:
            yield
        finally:
            async with self.changed:
                self.active = False
                self.changed.notify_all()
