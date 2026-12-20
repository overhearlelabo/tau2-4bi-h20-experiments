"""Raise τ² rollout concurrency when all slots are busy and policy GPUs have headroom."""

import asyncio
from contextlib import asynccontextmanager
from statistics import mean
import subprocess

from .source import call_stats


class RolloutConcurrency:
    def __init__(self, initial: int, ceiling: int, count: int, gpu_ids: str, step: int):
        self.limit = min(initial, count) if ceiling else initial
        self.ceiling = min(ceiling, count) if ceiling else self.limit
        self.gpu_ids = gpu_ids
        self.step = step
        self.total = count
        self.started = 0
        self.active = 0
        self.finished = 0
        self.done = asyncio.Event()
        self.semaphore = asyncio.Semaphore(self.limit)

    @asynccontextmanager
    async def slot(self):
        async with self.semaphore:
            self.started += 1
            self.active += 1
            try:
                yield
            finally:
                self.active -= 1
                self.finished += 1
                if self.finished == self.total:
                    self.done.set()

    def gpu_utilization(self):
        try:
            result = subprocess.check_output(
                ["nvidia-smi", "-i", self.gpu_ids, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            )
            return mean(int(line) for line in result.splitlines())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    async def monitor(self):
        consecutive = 0
        while not self.done.is_set():
            try:
                await asyncio.wait_for(self.done.wait(), timeout=60)
            except TimeoutError:
                pass
            if self.done.is_set():
                return
            utilization = await asyncio.to_thread(self.gpu_utilization)
            stats = call_stats()
            user = stats.get("user", {})
            errors = sum(stats.get(leg, {}).get("errors", 0) for leg in ("agent", "user"))
            queued = self.total - self.started
            headroom = utilization is not None and utilization < 75
            user_calls = user.get("calls", 0)
            user_latency = user.get("seconds", 0) / user_calls if user_calls else 0.0
            can_raise = (
                self.active >= self.limit and queued >= 16 and self.limit < self.ceiling
                and headroom and errors == 0 and user_calls >= 8 and user_latency < 15
            )
            consecutive = consecutive + 1 if can_raise else 0
            print(f"[tau2-concurrency] step={self.step} limit={self.limit} active={self.active} "
                  f"queued={queued} completed={self.finished} gpu_util={utilization} "
                  f"api_mean_s={user_latency:.2f} api_errors={errors}", flush=True)
            if consecutive >= 2:
                new_limit = min(self.ceiling, self.limit + 32)
                for _ in range(new_limit - self.limit):
                    self.semaphore.release()
                self.limit = new_limit
                consecutive = 0
                print(f"[tau2-concurrency] step={self.step} raised_limit={self.limit}", flush=True)
