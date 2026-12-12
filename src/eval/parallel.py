"""Bounded parallel API work with results saved by the caller's thread."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
from threading import Lock

from src.agent.llm import BudgetExceeded


class EvaluationBlocked(RuntimeError):
    """An API or setup failure that should pause the run."""


def evaluate(items, infer, workers, *, first_serial=False):
    remaining = iter(items)
    if first_serial:
        for item in islice(remaining, 1):
            yield infer(item)
    if workers == 1:
        for item in remaining:
            yield infer(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(remaining, workers)):
            futures = [pool.submit(infer, item) for item in batch]
            stop = None
            for future in as_completed(futures):
                try:
                    result = future.result()
                except (BudgetExceeded, EvaluationBlocked) as error:
                    if stop is None:
                        stop = error
                else:
                    yield result
            if stop is not None:
                raise stop


def serial_generator(generate):
    """Keep a shared CUDA loader and model on one generation at a time."""
    lock = Lock()

    def run(*args, **kwargs):
        with lock:
            return generate(*args, **kwargs)

    return run
