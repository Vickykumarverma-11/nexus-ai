"""Tests for application lifecycle management."""

import pytest

from nexus_ai.lifecycle import ApplicationLifecycle


def test_lifecycle_starts_and_closes() -> None:
    lifecycle = ApplicationLifecycle()

    lifecycle.start()
    assert lifecycle.is_started is True
    assert lifecycle.is_closed is False

    lifecycle.close()
    assert lifecycle.is_started is False
    assert lifecycle.is_closed is True


def test_cleanup_runs_when_closed() -> None:
    lifecycle = ApplicationLifecycle()
    cleaned: list[str] = []

    lifecycle.register_cleanup(lambda: cleaned.append("closed"))
    lifecycle.start()
    lifecycle.close()

    assert cleaned == ["closed"]


def test_cleanup_runs_in_reverse_registration_order() -> None:
    lifecycle = ApplicationLifecycle()
    cleaned: list[str] = []

    lifecycle.register_cleanup(lambda: cleaned.append("first"))
    lifecycle.register_cleanup(lambda: cleaned.append("second"))

    lifecycle.close()

    assert cleaned == ["second", "first"]


def test_cleanup_runs_only_once() -> None:
    lifecycle = ApplicationLifecycle()
    cleaned: list[str] = []

    lifecycle.register_cleanup(lambda: cleaned.append("closed"))

    lifecycle.close()
    lifecycle.close()

    assert cleaned == ["closed"]


def test_cannot_register_cleanup_after_close() -> None:
    lifecycle = ApplicationLifecycle()
    lifecycle.close()

    with pytest.raises(RuntimeError, match="after shutdown"):
        lifecycle.register_cleanup(lambda: None)


def test_cannot_start_after_close() -> None:
    lifecycle = ApplicationLifecycle()
    lifecycle.close()

    with pytest.raises(RuntimeError, match="closed application"):
        lifecycle.start()


def test_cleanup_failure_is_propagated() -> None:
    lifecycle = ApplicationLifecycle()

    def failing_cleanup() -> None:
        raise ValueError("cleanup failed")

    lifecycle.register_cleanup(failing_cleanup)

    with pytest.raises(ValueError, match="cleanup failed"):
        lifecycle.close()

    assert lifecycle.is_closed is True
    assert lifecycle.is_started is False


def test_lifecycle_starts_and_closes_application() -> None:
    events: list[str] = []

    class FakeApplication:
        def start(self) -> None:
            events.append("start")

        def close(self) -> None:
            events.append("close")

    lifecycle = ApplicationLifecycle(application=FakeApplication())

    lifecycle.start()
    assert lifecycle.is_started is True

    lifecycle.close()

    assert events == ["start", "close"]
    assert lifecycle.is_closed is True


def test_lifecycle_closes_application_when_startup_fails() -> None:
    events: list[str] = []

    class FakeApplication:
        def start(self) -> None:
            events.append("start")
            raise RuntimeError("startup failed")

        def close(self) -> None:
            events.append("close")

    lifecycle = ApplicationLifecycle(application=FakeApplication())

    with pytest.raises(RuntimeError, match="startup failed"):
        lifecycle.start()

    assert events == ["start", "close"]
    assert lifecycle.is_closed is True
    assert lifecycle.is_started is False
