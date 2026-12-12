# The code in this file is mostly taken from the dynamo-release package

import functools
import logging
import sys
import time
from collections.abc import Sized
from contextlib import contextmanager


def silence_logger(name):
    """Given a logger name, silence it completely.

    :param name: name of the logger
    :type name: str
    """
    package_logger = logging.getLogger(name)
    package_logger.setLevel(logging.CRITICAL + 100)
    package_logger.propagate = False


def set_logger_level(name, level):
    """Given a logger name, silence it completely.

    :param name: name of the logger
    :type name: str
    """
    package_logger = logging.getLogger(name)
    package_logger.setLevel(level)


def format_logging_message(msg, logging_level, indent_level=1, indent_space_num=6):
    indent_str = "-" * indent_space_num
    prefix = indent_str * indent_level
    prefix = "|" + prefix[1:]
    if logging_level == logging.INFO:
        prefix += ">"
    elif logging_level == logging.WARNING:
        prefix += "?"
    elif logging_level == logging.CRITICAL:
        prefix += "!!"
    elif logging_level == logging.DEBUG:
        prefix += ">>>"
    new_msg = prefix + " " + str(msg)
    return new_msg


class Logger:
    """Logger for pyaging's text output and file logging."""

    FORMAT = "%(message)s"

    def __init__(self, namespace="main", level=None):
        self.namespace = namespace
        # Only a logger created here is configured; one that already exists
        # (the root logger, the application's, or "pyaging" after import) keeps
        # its handlers, propagation and level unless a level is passed.
        existed = isinstance(logging.Logger.manager.loggerDict.get(namespace), logging.Logger)
        self.logger = logging.getLogger(namespace)
        owned = not existed and self.logger is not logging.getLogger()
        self.previous_timestamp = time.time()  # in seconds
        # Start times of the progress steps still open, innermost last.
        self._progress_starts = []
        self.time_passed = 0
        self.warning_logged = False
        self.report_hook_percent_state = None
        self.indent_level = 1

        # ensure only one stream handler exists in one logger instance
        if owned and len(self.logger.handlers) == 0:
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setFormatter(logging.Formatter(self.FORMAT))
            self.logger.addHandler(stream_handler)
        # May be None (e.g. only a NullHandler): progress output then skips its line control.
        self.logger_stream_handler = next(
            (handler for handler in self.logger.handlers if isinstance(handler, logging.StreamHandler)),
            None,
        )

        if owned:
            self.logger.propagate = False
        self.log_time()

        if level is not None:
            self.logger.setLevel(level)
        elif owned:
            self.logger.setLevel(logging.INFO)

    def namespaced(self, namespace):
        """Function decorator to set the logging namespace for the duration of
        the function.

        :param namespace: the namespace
        :type namespace: str
        """

        def wrapper(func):
            @functools.wraps(func)
            def inner(*args, **kwargs):
                previous = self.namespace
                try:
                    self.namespace = namespace
                    return func(*args, **kwargs)
                finally:
                    self.namespace = previous

            return inner

        return wrapper

    @contextmanager
    def namespaced_context(self, namespace):
        """Context manager to set the logging namespace.

        :param namespace: the namespace
        :type namespace: str
        """
        previous = self.namespace
        self.namespace = namespace
        try:
            yield
        finally:
            self.namespace = previous

    def namespace_message(self, message):
        """Add namespace information at the beginning of the logging message.

        :param message: the logging message
        :type message: str

        :return: namespaced message
        :rtype: string
        """
        return f"[{self.namespace}] {message}"

    def setLevel(self, *args, **kwargs):
        return self.logger.setLevel(*args, **kwargs)

    def debug(self, message, indent_level=1, *args, **kwargs):
        message = format_logging_message(message, logging.DEBUG, indent_level=indent_level)
        return self.logger.debug(message, *args, **kwargs)

    def info(self, message, indent_level=1, *args, **kwargs):
        message = format_logging_message(message, logging.INFO, indent_level=indent_level)
        return self.logger.info(message, *args, **kwargs)

    def first_info(self, message, indent_level=1, *args, **kwargs):
        self.start_time = time.time()  # Store the start time
        message = format_logging_message("🏗️ " + message, logging.INFO, indent_level=indent_level)
        return self.logger.info(message, *args, **kwargs)

    def done(self, indent_level=1, *args, **kwargs):
        if hasattr(self, "start_time"):
            elapsed_time = time.time() - self.start_time
            message = format_logging_message(
                f"🎉 Done! [{elapsed_time:.4f}s]",
                logging.INFO,
                indent_level=indent_level,
            )
        else:
            message = format_logging_message("🎉 Done!", logging.INFO, indent_level=indent_level)

        return self.logger.info(message, *args, **kwargs)

    def warning(self, message, indent_level=1, *args, **kwargs):
        self.warning_logged = True
        message = format_logging_message(message, logging.WARNING, indent_level=indent_level)
        return self.logger.warning(message, *args, **kwargs)

    def exception(self, message, indent_level=1, *args, **kwargs):
        message = format_logging_message(message, logging.ERROR, indent_level=indent_level)
        return self.logger.exception(message, *args, **kwargs)

    def critical(self, message, indent_level=1, *args, **kwargs):
        message = format_logging_message(message, logging.CRITICAL, indent_level=indent_level)
        return self.logger.critical(message, *args, **kwargs)

    def error(self, message, indent_level=1, *args, **kwargs):
        message = format_logging_message("🛑 " + message, logging.ERROR, indent_level=indent_level)
        return self.logger.error(message, *args, **kwargs)

    def info_insert_adata(
        self,
        key,
        adata_attr="obsm",
        log_level=logging.NOTSET,
        indent_level=1,
        *args,
        **kwargs,
    ):
        message = f"<insert> {key} to {adata_attr} in AnnData Object."
        if log_level in (logging.NOTSET, logging.DEBUG):
            self.debug(message, *args, indent_level=indent_level, **kwargs)
        elif log_level == logging.INFO:
            self.info(message, *args, indent_level=indent_level, **kwargs)
        elif log_level == logging.WARN:
            self.warning(message, *args, indent_level=indent_level, **kwargs)
        elif log_level == logging.ERROR:
            self.error(message, *args, indent_level=indent_level, **kwargs)
        elif log_level == logging.CRITICAL:
            self.critical(message, *args, indent_level=indent_level, **kwargs)
        else:
            raise NotImplementedError

    def info_insert_adata_var(self, key, log_level, indent_level, *args, **kwargs):
        return self.info_insert_adata(
            key,
            *args,
            adata_attr="var",
            log_level=log_level,
            indent_level=indent_level,
            **kwargs,
        )

    def info_insert_adata_obsm(self, key, log_level, indent_level, *args, **kwargs):
        return self.info_insert_adata(
            key,
            *args,
            adata_attr="obsm",
            log_level=log_level,
            indent_level=indent_level,
            **kwargs,
        )

    def info_insert_adata_uns(self, key, log_level, indent_level, *args, **kwargs):
        return self.info_insert_adata(
            key,
            *args,
            adata_attr="uns",
            log_level=log_level,
            indent_level=indent_level,
            **kwargs,
        )

    @contextmanager
    def _stream_terminator(self, terminator=None):
        """Use ``terminator`` (None keeps the current one) and flush afterwards."""
        handler = self.logger_stream_handler
        if handler is None:
            yield
            return
        saved_terminator = handler.terminator
        if terminator is not None:
            handler.terminator = terminator
        try:
            yield
        finally:
            handler.flush()
            handler.terminator = saved_terminator

    def _flush_stream(self):
        if self.logger_stream_handler is not None:
            self.logger_stream_handler.flush()

    def log_time(self):
        now = time.time()
        self.time_passed = now - self.previous_timestamp
        self.previous_timestamp = now
        return self.time_passed

    def report_progress(self, percent=None, count=None, total=None, progress_name="", indent_level=1):
        if percent is None:
            assert (count is not None) and (total is not None)
            percent = count / total * 100
        if progress_name != "":
            progress_name = "[" + str(progress_name) + "] "
        message = "\r" + format_logging_message(
            f"{progress_name}in progress: {percent:.4f}%",
            logging_level=logging.INFO,
            indent_level=indent_level,
        )
        # Partial progress stays on one line; completion ends it.
        with self._stream_terminator(None if percent == 100 else ""):
            self.logger.info(message)

    def start_progress(self, message, indent_level=1, *args, **kwargs):
        now = time.time()
        self.previous_timestamp = now
        self._progress_starts.append(now)
        message = format_logging_message("⚙️ " + message, logging.INFO, indent_level=indent_level)
        self.logger.info(message, *args, **kwargs)
        self._flush_stream()

    def _cancel_progress(self):
        """Discard a failed step without logging a successful completion."""
        if self._progress_starts:
            self._progress_starts.pop()
        if not self._progress_starts:
            self.warning_logged = False

    def finish_progress(self, progress_name="", time_unit="s", indent_level=1):
        now = time.time()
        # Nested steps each measure from their own start; an unmatched finish
        # measures from the last start_progress or log_time.
        started = self._progress_starts.pop() if self._progress_starts else self.previous_timestamp
        self.time_passed = now - started

        self._flush_stream()

        token = "⚠️" if self.warning_logged else "✅"

        if time_unit == "s":
            self.info(
                token + f" {progress_name} [{self.time_passed:.4f}s]",
                indent_level=indent_level,
            )
        elif time_unit == "ms":
            self.info(
                token + f" {progress_name} [{self.time_passed * 1e3:.4f}ms]",
                indent_level=indent_level,
            )
        else:
            raise NotImplementedError
        self._flush_stream()
        self.warning_logged = False

    def request_report_hook(self, bn: int, rs: int, ts: int) -> None:
        """A callback required by the request lib:
        The reporthook argument should be a callable that accepts a block number, a read size, and the
        total file size of the URL target. The data argument should be valid URL encoded data.

        Parameters
        ----------
        bs :
            block number
        rs :
            read size
        ts :
            total size
        """
        if ts <= 0:
            self.report_hook_percent_state = None
            return

        if bn == 0 or self.report_hook_percent_state is None:
            self.report_hook_percent_state = 0

        cur_percent = min(rs * bn / ts, 1)

        # The completed transfer is reported once, below.
        if cur_percent < 1 and cur_percent - self.report_hook_percent_state > 0.01:
            self.report_progress(percent=cur_percent * 100, indent_level=self.indent_level)
            self.report_hook_percent_state = cur_percent
        if rs * bn >= ts:
            self.report_hook_percent_state = None
            self.report_progress(count=100, total=100, indent_level=self.indent_level)  # 100%


class LoggerManager:
    DEBUG = logging.DEBUG
    INFO = logging.INFO
    CRITICAL = logging.CRITICAL
    EXCEPTION = logging.ERROR

    main_logger = Logger("pyaging")
    temp_timer_logger = Logger("pyaging.temp-timer")

    @staticmethod
    def get_main_logger():
        return LoggerManager.main_logger

    @staticmethod
    def gen_logger(namespace: str):
        return Logger(namespace)

    @staticmethod
    def get_temp_timer_logger():
        return LoggerManager.temp_timer_logger

    @staticmethod
    def progress_logger(generator, logger=None, progress_name="", indent_level=1):
        if logger is None:
            logger = LoggerManager.get_temp_timer_logger()
        logger.log_time()
        total = len(generator) if isinstance(generator, Sized) else None
        prev_progress_percent = 0
        for i, item in enumerate(generator, start=1):
            if total is None or total == 0:
                yield item
                continue
            new_progress_percent = i / total * 100
            # report every `interval` percent
            if new_progress_percent - prev_progress_percent > 1 or new_progress_percent >= 100:
                logger.report_progress(
                    count=i,
                    total=total,
                    progress_name=progress_name,
                    indent_level=indent_level,
                )
                prev_progress_percent = new_progress_percent
            yield item


def main_info(message, indent_level=1):
    LoggerManager.main_logger.info(message, indent_level)


def main_debug(message, indent_level=1):
    LoggerManager.main_logger.debug(message, indent_level)


def main_warning(message, indent_level=1):
    LoggerManager.main_logger.warning(message, indent_level)


def main_exception(message, indent_level=1):
    LoggerManager.main_logger.exception(message, indent_level)


def main_critical(message, indent_level=1):
    LoggerManager.main_logger.critical(message, indent_level)


def main_tqdm(generator, desc="", indent_level=1, logger=None):
    """a TQDM style wrapper for logging something like a loop.
    e.g.
    for item in main_tqdm(alist, desc=""):
        do something

    Parameters
    ----------
    generator : [type]
        same as what you put in tqdm
    desc : str, optional
        description of your progress
    """
    if logger is None:
        logger = LoggerManager.main_logger
    return LoggerManager.progress_logger(generator, logger=logger, progress_name=desc, indent_level=indent_level)


def main_log_time():
    LoggerManager.main_logger.log_time()


def main_silence():
    LoggerManager.main_logger.setLevel(logging.CRITICAL + 100)


def main_finish_progress(progress_name=""):
    LoggerManager.main_logger.finish_progress(progress_name=progress_name)


def main_info_insert_adata(key, adata_attr="obsm", indent_level=1, *args, **kwargs):
    LoggerManager.main_logger.info_insert_adata(key, *args, adata_attr=adata_attr, indent_level=indent_level, **kwargs)


def main_info_insert_adata_var(key, indent_level=1, *args, **kwargs):
    main_info_insert_adata(key, "var", indent_level, *args, **kwargs)


def main_info_insert_adata_uns(key, indent_level=1, *args, **kwargs):
    main_info_insert_adata(key, "uns", indent_level, *args, **kwargs)


def main_info_insert_adata_obsm(key, indent_level=1, *args, **kwargs):
    main_info_insert_adata(key, "obsm", indent_level, *args, **kwargs)


def main_info_insert_adata_obs(key, indent_level=1, *args, **kwargs):
    main_info_insert_adata(key, "obs", indent_level, *args, **kwargs)


def main_info_insert_adata_layer(key, indent_level=1, *args, **kwargs):
    main_info_insert_adata(key, "layers", indent_level, *args, **kwargs)


def main_info_verbose_timeit(msg):
    LoggerManager.main_logger.info(msg)


def main_set_level(level):
    LoggerManager.main_logger.setLevel(level)
