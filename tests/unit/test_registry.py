import pytest

from advrag.core.errors import RegistryError
from advrag.core.registry import LLM_CLIENTS, Registry
from advrag.llm.fake import FakeLLM


def test_register_and_create() -> None:
    reg: Registry[object] = Registry("widget")

    @reg.register("basic")
    class Basic:
        def __init__(self, size: int = 1) -> None:
            self.size = size

    obj = reg.create("basic", size=3)
    assert isinstance(obj, Basic)
    assert obj.size == 3
    assert "basic" in reg
    assert reg.names() == ["basic"]


def test_duplicate_registration_fails() -> None:
    reg: Registry[object] = Registry("widget")
    reg.register("a")(object)
    with pytest.raises(RegistryError):
        reg.register("a")(object)


def test_unknown_name_lists_known_options() -> None:
    reg: Registry[object] = Registry("widget")
    reg.register("a")(object)
    with pytest.raises(RegistryError, match="Registered: a"):
        reg.create("b")


def test_fake_llm_is_registered() -> None:
    assert isinstance(LLM_CLIENTS.create("fake"), FakeLLM)
