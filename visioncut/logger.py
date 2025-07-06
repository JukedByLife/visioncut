import logging
import os
import sys


def get_logger(name: str = "visioncut", log_to_file: bool = True) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s:%(lineno)d - %(message)s")


    # ✅ Console handler (only if not already added)
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        if sys.stdout.isatty() or "pytest" in sys.modules:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.DEBUG)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)

    # ✅ File handler (only if not already added)
    if log_to_file and not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        log_dir = os.path.join(os.path.expanduser("~"), ".visioncut_logs")
        os.makedirs(log_dir, exist_ok=True)
        file_path = os.path.join(log_dir, "visioncut.log")
        file_handler = logging.FileHandler(file_path, mode='w')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
