import argparse
import logging
import time
from typing import Union


def setup_logger(
    name: str, clevel: Union[int, str] = logging.INFO, log_file: str = None
) -> logging.Logger:
    """Setup logger.

    Args:
        name (str): The logger name.
        clevel (int): The Logger level.
    Returns:
        logger (logging.Logger): The logger.
    """
    logger = logging.getLogger(name)
    ch = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s %(name)s] %(message)s",
        datefmt="%m/%d %H:%M:%S",
    )
    ch.setFormatter(formatter)
    ch.setLevel(clevel)
    logger.setLevel(clevel)
    logger.addHandler(ch)
    if log_file is not None:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        fh.setLevel(clevel)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def logging_args(args: Union[dict, argparse.Namespace]):
    """Logging a nicely formatted list of dictionary.

    Arguments:
        dictionary (dict): The dict of arguments.
    """
    if isinstance(args, argparse.Namespace):
        longest_key = max([len(key) for key in vars(args)])
    else:
        longest_key = max([len(key) for key in args])
    print("Program was launched with the following arguments:")
    for key, item in vars(args).items():
        print(f"~ {key:>{longest_key}} \t {item}")

    print("")
    # Wait a bit until program execution continues
    time.sleep(0.1)
