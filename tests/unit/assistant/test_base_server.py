"""Tests for the shared AbstractAssistantServer hooks."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from eva.assistant.base_server import AbstractAssistantServer


def test_signal_assistant_hangup_calls_the_worker_hook():
    hook = MagicMock()

    AbstractAssistantServer.signal_assistant_hangup(SimpleNamespace(on_assistant_hangup=hook))

    hook.assert_called_once_with()


def test_signal_assistant_hangup_without_a_hook_is_a_no_op():
    AbstractAssistantServer.signal_assistant_hangup(SimpleNamespace(on_assistant_hangup=None))


def test_signal_assistant_hangup_never_raises():
    hook = MagicMock(side_effect=RuntimeError("simulator gone"))

    AbstractAssistantServer.signal_assistant_hangup(SimpleNamespace(on_assistant_hangup=hook))

    hook.assert_called_once_with()
