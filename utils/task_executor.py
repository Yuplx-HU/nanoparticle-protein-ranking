"""Parallel / serial task executor with retry support.

Usage:
    executor = TaskExecutor("Processing papers", verbose=True, timeout=60)
    succeed, failed = executor.execute(
        sync_func=my_worker,
        task_names=["task1", "task2"],
        unique_kwargs_list=[{"arg": 1}, {"arg": 2}],
        common_kwargs={"shared": True},
        max_retry_times=3,
        parallel=True,
    )
"""

import asyncio
import time
import concurrent.futures
from typing import Callable

from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio


class TaskExecutor:
    """Execute a list of tasks with optional parallelism and retries.

    Each task calls `sync_func` with its own `unique_kwargs` merged
    into `common_kwargs`.  Parallel mode uses asyncio + ThreadPoolExecutor.
    """

    def __init__(
        self,
        description: str = "Processing tasks",
        verbose: bool = True,
        timeout: float | None = None,
        task_interval: float = 0.0,
    ):
        self.description = description
        self.verbose = verbose
        self.timeout = timeout
        self.task_interval = task_interval
        self._executor = concurrent.futures.ThreadPoolExecutor()

    # ---- internals ----

    async def _async_task(
        self,
        sync_func: Callable,
        task_name: str,
        unique_kwargs: dict,
        common_kwargs: dict,
        result_processor: Callable | None,
    ) -> dict:
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(sync_func, **unique_kwargs, **common_kwargs),
                timeout=self.timeout,
            )
            if result_processor:
                result_processor(result)
            if self.task_interval > 0:
                await asyncio.sleep(self.task_interval)
            return {
                "status": True,
                "name": task_name,
                "unique_kwargs": unique_kwargs,
                "result": result,
            }
        except asyncio.TimeoutError:
            tqdm_asyncio.write(f"  Timeout [{task_name}]")
            return {"status": False, "name": task_name, "unique_kwargs": unique_kwargs}
        except Exception as e:
            tqdm_asyncio.write(f"  Error [{task_name}]: {e}")
            return {"status": False, "name": task_name, "unique_kwargs": unique_kwargs}

    def _sync_task(
        self,
        sync_func: Callable,
        task_name: str,
        unique_kwargs: dict,
        common_kwargs: dict,
        result_processor: Callable | None,
    ) -> dict:
        try:
            future = self._executor.submit(
                sync_func, **unique_kwargs, **common_kwargs
            )
            result = future.result(timeout=self.timeout)
            if result_processor:
                result_processor(result)
            if self.task_interval > 0:
                time.sleep(self.task_interval)
            return {
                "status": True,
                "name": task_name,
                "unique_kwargs": unique_kwargs,
                "result": result,
            }
        except concurrent.futures.TimeoutError:
            tqdm.write(f"  Timeout [{task_name}]")
            return {"status": False, "name": task_name, "unique_kwargs": unique_kwargs}
        except Exception as e:
            tqdm.write(f"  Error [{task_name}]: {e}")
            return {"status": False, "name": task_name, "unique_kwargs": unique_kwargs}

    # ---- public ----

    def execute(
        self,
        sync_func: Callable,
        task_names: list[str],
        unique_kwargs_list: list[dict] | None = None,
        common_kwargs: dict | None = None,
        result_processor: Callable | None = None,
        max_retry_times: int = 1,
        parallel: bool = True,
    ) -> tuple[list[dict], list[dict]]:
        """Run all tasks and return (succeeded, failed).

        Each retry round only re-runs tasks that failed in the previous round.
        """
        if unique_kwargs_list is None:
            unique_kwargs_list = [{} for _ in task_names]
        if common_kwargs is None:
            common_kwargs = {}

        if len(task_names) != len(unique_kwargs_list):
            raise ValueError("task_names and unique_kwargs_list must have equal length")

        succeed: list[dict] = []
        failed: list[dict] = [
            {"status": False, "name": n, "unique_kwargs": k}
            for n, k in zip(task_names, unique_kwargs_list)
        ]

        for retry in range(max_retry_times):
            if not failed:
                break

            if parallel:
                tasks = [
                    self._async_task(
                        sync_func,  t["name"], t["unique_kwargs"],
                        common_kwargs, result_processor,
                    )
                    for t in failed
                ]
                desc = f"{self.description} (try {retry + 1})"
                results = asyncio.run(
                    tqdm_asyncio.gather(
                        *tasks, desc=desc, leave=False,
                        disable=not self.verbose, mininterval=0.01,
                    )
                )
            else:
                results = []
                desc = f"{self.description} (try {retry + 1})"
                for t in tqdm(
                    failed, desc=desc, leave=False,
                    disable=not self.verbose, mininterval=0.01,
                ):
                    results.append(
                        self._sync_task(
                            sync_func, t["name"], t["unique_kwargs"],
                            common_kwargs, result_processor,
                        )
                    )

            failed = []
            for r in results:
                if r["status"]:
                    succeed.append(r)
                else:
                    failed.append(r)

        return succeed, failed
