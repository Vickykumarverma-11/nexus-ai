"""Smoke tests confirming the package is installed and importable."""

import pytest

import nexus_ai
from nexus_ai.main import main


def test_version_is_defined() -> None:
    assert nexus_ai.__version__ == "0.1.0"


def test_main_prints_banner(capsys: pytest.CaptureFixture[str]) -> None:
    main()
    assert capsys.readouterr().out == f"Nexus AI {nexus_ai.__version__}\n"
