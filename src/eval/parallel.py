"""Bounded parallel API work with results saved by the caller's thread."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
from threading import Lock

from src.agent.llm import BudgetExceeded


def evaluate(items, infer, workers):
    if workers == 1:
        for item in items:
            yield infer(item)
        return
    remaining = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(remaining, workers)):
            futures = [pool.submit(infer, item) for item in batch]
            budget_stop = None
            for future in as_completed(futures):
                try:
                    yield future.result()
                except BudgetExceeded as error:
                    budget_stop = error
            if budget_stop is not None:
                raise budget_stop


def serial_generator(generate):
    """Keep a shared CUDA loader and model on one generation at a time."""
    lock = Lock()

    def run(*args, **kwargs):
        with lock:
            return generate(*args, **kwargs)

    return run
