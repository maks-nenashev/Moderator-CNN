"""FindWay CNN — centralized startup diagnostics.

Presentation layer only.

Responsibilities:
    - Unified engine startup dashboard
    - Engine initialization status
    - ANSI terminal formatting
    - InsightFace diagnostic filtering
    - VIRS runtime lifecycle logging
"""

from __future__ import annotations

import logging
import os
import sys

from contextlib import contextmanager, redirect_stdout
from datetime import datetime
from pathlib import Path


# ============================================================
# TERMINAL CONFIGURATION
# ============================================================

WIDTH = 72

DEBUG = os.getenv(
    "FINDWAY_STARTUP_DEBUG", "0"
) == "1"

USE_COLOR = (
    sys.stdout.isatty()
    and "NO_COLOR" not in os.environ
)

BASE_DIR = Path(__file__).resolve().parents[2]

LOG_PATH = (
    BASE_DIR / "runs" / "logs" / "cnn_startup.log"
)


class Color:

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    WHITE = "\033[97m"


def paint(text: str, color: str) -> str:
    """Apply terminal colors when supported."""

    if not USE_COLOR:
        return text

    return f"{color}{text}{Color.RESET}"


def separator(char: str = "─") -> None:

    print(
        paint(char * WIDTH, Color.CYAN),
        flush=True,
    )


# ============================================================
# STARTUP DASHBOARD
# ============================================================

class StartupDashboard:

    def __init__(self) -> None:

        self._states: dict[str, str] = {}

    def header(self, version: str) -> None:

        print()

        separator("═")

        print(
            paint(
                "F I N D W A Y   /   C N N".center(WIDTH),
                Color.CYAN + Color.BOLD,
            )
        )

        print(
            "COMPUTER VISION INFRASTRUCTURE".center(WIDTH)
        )

        print(
            f"ENGINE v{version}".center(WIDTH)
        )

        separator("═")

        print()

        print(
            paint(
                "  COMPUTATIONAL ENGINES",
                Color.DIM,
            )
        )

        separator()

    def engine(
        self,
        name: str,
        architecture: str,
        status: str = "READY",
    ) -> None:

        self._states[name] = status

        colors = {
            "READY": Color.GREEN,
            "STANDBY": Color.YELLOW,
            "FAILED": Color.RED,
        }

        status_color = colors.get(
            status,
            Color.WHITE,
        )

        print(
            f"  {name:<22}"
            f"{architecture:<34}"
            f"{paint(status, status_color)}",
            flush=True,
        )

    def failure(
        self,
        name: str,
        architecture: str,
        error: Exception,
    ) -> None:

        self.engine(
            name,
            architecture,
            status="FAILED",
        )

        print(
            paint(
                f"    ERROR: {error}",
                Color.RED,
            ),
            flush=True,
        )

    def virs_configuration(self) -> None:

        from app.items.config import (
            CATEGORY_CONFIGS,
            DEFAULT_CONFIG,
            OTHER_CONFIG,
            SYSTEM_VERSION,
        )

        config = DEFAULT_CONFIG

        print()
        separator()

        print(
            paint(
                "  VIRS CONFIGURATION",
                Color.CYAN + Color.BOLD,
            )
        )

        separator()

        fields = {
            "Version": SYSTEM_VERSION,
            "Categories": ", ".join(CATEGORY_CONFIGS),
            "Detector": config.detection.model_id,
            "Descriptor": (
                f"{config.embedding.dimensions}D"
            ),
            "General Visual": (
                f"{OTHER_CONFIG.embedding.dimensions}D (other, Lazy)"
                if OTHER_CONFIG is not None
                else "Disabled"
            ),
            "Device": config.runtime.device.upper(),
            "Initialization": "Lazy",
            "Offline mode": (
                "Enabled"
                if config.runtime.offline_mode
                else "Disabled"
            ),
            "Concurrency": (
                config.runtime.max_concurrent_inference
            ),
            "Identity matching": (
                "Disabled"
                if config.bicycle.identity_threshold is None
                else "Configured"
            ),
            "API prefix": "/api/v1/items",
        }

        for key, value in fields.items():

            print(
                f"  {key:<22}{value}"
            )

    def complete(self) -> None:

        ready = sum(
            state == "READY"
            for state in self._states.values()
        )

        standby = sum(
            state == "STANDBY"
            for state in self._states.values()
        )

        failed = sum(
            state == "FAILED"
            for state in self._states.values()
        )

        print()
        separator("═")

        print(
            f"  {paint(f'READY: {ready}', Color.GREEN)}"
            f"  |  "
            f"{paint(f'STANDBY: {standby}', Color.YELLOW)}"
            f"  |  "
            f"{paint(f'FAILED: {failed}', Color.RED)}"
        )

        if failed:

            message = (
                "  INITIALIZATION COMPLETE WITH ERRORS"
            )

            color = Color.YELLOW

        else:

            message = (
                "  ENGINE INITIALIZATION COMPLETE"
            )

            color = Color.GREEN

        print(
            paint(
                message,
                color + Color.BOLD,
            )
        )

        separator("═")

        print(flush=True)


# ============================================================
# INSIGHTFACE DIAGNOSTIC FILTER
# ============================================================

class InsightFaceOutput:

    """Filter known verbose messages, preserving diagnostics."""

    NOISE_PREFIXES = (
        "Applied providers:",
        "find model:",
        "set det-size:",
    )

    def __init__(self, terminal, logfile):

        self.terminal = terminal
        self.logfile = logfile
        self.pending = ""

    def write(self, text: str) -> int:

        self.logfile.write(text)
        self.pending += text

        while "\n" in self.pending:

            line, self.pending = (
                self.pending.split("\n", 1)
            )

            self._display(line + "\n")

        return len(text)

    def _display(self, text: str) -> None:

        if DEBUG or not text.lstrip().startswith(
            self.NOISE_PREFIXES
        ):

            self.terminal.write(text)

    def flush(self) -> None:

        self.logfile.flush()
        self.terminal.flush()

    def finish(self) -> None:

        if self.pending:

            self._display(self.pending)
            self.pending = ""

        self.flush()


@contextmanager
def insightface_diagnostics():

    """Capture known InsightFace startup verbosity only.

    stderr remains untouched.
    Unknown messages remain visible.
    Exceptions propagate to the original caller.
    """

    try:

        LOG_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        logfile = LOG_PATH.open(
            "a",
            encoding="utf-8",
        )

    except OSError as exc:

        print(
            f"[STARTUP] Diagnostic log unavailable: {exc}",
            file=sys.stderr,
        )

        yield
        return

    with logfile:

        logfile.write(
            f"\n--- {datetime.now().isoformat()} ---\n"
        )

        output = InsightFaceOutput(
            sys.stdout,
            logfile,
        )

        try:

            with redirect_stdout(output):
                yield

        finally:

            output.finish()


# ============================================================
# VIRS RUNTIME LOGGING
# ============================================================

def configure_virs_logging() -> None:

    logger = logging.getLogger(
        "app.items.runtime"
    )

    logger.setLevel(logging.INFO)

    if not any(
        getattr(handler, "_findway_virs", False)
        for handler in logger.handlers
    ):

        handler = logging.StreamHandler(
            sys.stdout
        )

        handler._findway_virs = True

        handler.setFormatter(
            logging.Formatter(
                "[VIRS] %(levelname)s | %(message)s"
            )
        )

        logger.addHandler(handler)

    logger.propagate = False
