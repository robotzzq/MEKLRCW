from typing import Any


def get_instance(module: Any, config: dict, *args) -> Any:
    return getattr(module, config["type"])(*args, **config["args"])
