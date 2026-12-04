"""Run the EHR and Chromium on the host."""

import socket
import threading
import time
from typing import Any

from charcot_gym.domain.access import DEFAULT_REQUESTER, RequesterContext
from charcot_gym.ehr_web.backends import BackendUnavailableError
from charcot_gym.ehr_web.browser import BrowserConfig, BrowserDriver
from charcot_gym.ehr_web.state import EhrState
from charcot_gym.task import Task


class LocalBackend:
    """Own a loopback Uvicorn server and Chromium process."""

    def __init__(self, *, requester: RequesterContext = DEFAULT_REQUESTER) -> None:
        self._requester = requester
        self._state: EhrState | None = None
        self._driver: BrowserDriver | None = None
        self._uvicorn: Any = None
        self._server_thread: threading.Thread | None = None
        self._server_socket: socket.socket | None = None
        self.cold_start_seconds = 0.0

    def reset(
        self, task: Task, seed: int, config: BrowserConfig, *, capture_audit: bool = False
    ) -> BrowserDriver:
        """Serve the task state on an ephemeral loopback port."""
        try:
            import uvicorn
        except ImportError as error:
            raise RuntimeError("Install the ehr-web extra to run the browser EHR.") from error
        from charcot_gym.ehr_web.app import create_ehr_app

        self._state = EhrState(task, seed, requester=self._requester if capture_audit else None)
        try:
            server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._server_socket = server_socket
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind(("127.0.0.1", 0))
            server_socket.listen(128)
            host, port = server_socket.getsockname()
            self._uvicorn = uvicorn.Server(
                uvicorn.Config(
                    create_ehr_app(self._state, task),
                    host=host,
                    port=port,
                    log_level="critical",
                    access_log=False,
                    lifespan="off",
                )
            )
            self._server_thread = threading.Thread(
                target=self._uvicorn.run,
                kwargs={"sockets": [server_socket]},
                daemon=True,
            )
            self._server_thread.start()
            deadline = time.monotonic() + 10
            while not self._uvicorn.started and self._server_thread.is_alive():
                if time.monotonic() >= deadline:
                    break
                threading.Event().wait(0.01)
            if not self._uvicorn.started:
                raise RuntimeError("The local EHR web server did not start.")
            self._driver = BrowserDriver(f"http://{host}:{port}", config)
            self.cold_start_seconds = self._driver.cold_start_seconds
        except BaseException as error:
            self.close()
            if isinstance(error, Exception):
                raise BackendUnavailableError("The local EHR episode could not start.") from error
            raise
        return self._driver

    def snapshot(self) -> dict[str, Any]:
        """Read the in-process FHIR chart."""
        assert self._state is not None
        return self._state.snapshot()

    def audit_events(self) -> tuple[dict[str, Any], ...] | None:
        """Return detached chart receipts from the current local episode."""
        return self._state.audit_events() if self._state is not None else None

    def patients(self) -> list[dict[str, Any]]:
        """Read the in-process patient schedule."""
        assert self._state is not None
        return self._state.patients()

    def check_alive(self) -> None:
        """Distinguish a lost browser from an invalid action."""
        if self._driver is None or not self._driver.is_connected():
            raise BackendUnavailableError("The local EHR browser disconnected.")

    def close(self) -> None:
        """Close Chromium before stopping the EHR server."""
        try:
            if self._driver is not None:
                self._driver.close()
        finally:
            if self._uvicorn is not None:
                self._uvicorn.should_exit = True
            if self._server_thread is not None and self._server_thread.ident is not None:
                self._server_thread.join(timeout=3)
            if self._server_socket is not None:
                self._server_socket.close()
            self._driver = None
            self._uvicorn = None
            self._server_thread = None
            self._server_socket = None
