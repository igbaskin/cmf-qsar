"""The OpenGL settings that the application makes under WSL (plan item G5).

Under WSLg the 3D view is black unless Qt and PyOpenGL both use the EGL interface. The function
that makes the two settings must act only under WSL, must not overwrite a choice of the user,
and must leave the offscreen platform alone (the test suite and the continuous integration use
it).
"""
import pytest

from cmfqsar.gui import app as A

NAMES = ("QT_XCB_GL_INTEGRATION", "PYOPENGL_PLATFORM", "QT_QPA_PLATFORM", "WSL_DISTRO_NAME")


@pytest.fixture
def clean(monkeypatch):
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(A.sys, "platform", "linux")
    monkeypatch.setattr(A.platform, "release", lambda: "6.6.0-generic")
    return monkeypatch


def test_wsl_is_recognised_by_its_environment_variable(clean):
    import os
    clean.setenv("WSL_DISTRO_NAME", "Ubuntu")
    assert A._use_egl_under_wsl() is True
    assert os.environ["QT_XCB_GL_INTEGRATION"] == "xcb_egl"
    assert os.environ["PYOPENGL_PLATFORM"] == "egl"


def test_wsl_is_recognised_by_the_kernel_name(clean):
    import os
    clean.setattr(A.platform, "release", lambda: "5.15.167.4-microsoft-standard-WSL2")
    assert A._use_egl_under_wsl() is True
    assert os.environ["PYOPENGL_PLATFORM"] == "egl"


def test_another_linux_desktop_is_left_as_it_is(clean):
    import os
    assert A._use_egl_under_wsl() is False
    assert "PYOPENGL_PLATFORM" not in os.environ and "QT_XCB_GL_INTEGRATION" not in os.environ


@pytest.mark.parametrize("system", ["win32", "darwin"])
def test_windows_and_macos_are_left_as_they_are(clean, system):
    import os
    clean.setattr(A.sys, "platform", system)
    clean.setenv("WSL_DISTRO_NAME", "Ubuntu")          # even if the variable leaked in
    assert A._use_egl_under_wsl() is False
    assert "PYOPENGL_PLATFORM" not in os.environ


def test_the_offscreen_platform_is_left_as_it_is(clean):
    import os
    clean.setenv("WSL_DISTRO_NAME", "Ubuntu")
    clean.setenv("QT_QPA_PLATFORM", "offscreen")
    assert A._use_egl_under_wsl() is False
    assert "PYOPENGL_PLATFORM" not in os.environ


def test_a_choice_of_the_user_is_kept(clean):
    import os
    clean.setenv("WSL_DISTRO_NAME", "Ubuntu")
    clean.setenv("PYOPENGL_PLATFORM", "glx")
    A._use_egl_under_wsl()
    assert os.environ["PYOPENGL_PLATFORM"] == "glx"
    assert os.environ["QT_XCB_GL_INTEGRATION"] == "xcb_egl"
