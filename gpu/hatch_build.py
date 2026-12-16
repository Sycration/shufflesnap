"""Wheel build hook: compile the engine and tag the wheel py3-none-<platform> (it is a ctypes library)."""
import os
import sys
import sysconfig

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_lib  # noqa: E402


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        build_lib.build()
        build_data["pure_python"] = False
        platform = f"macosx-{build_lib.MACOS}-arm64" if build_lib.APPLE else sysconfig.get_platform()
        build_data["tag"] = "py3-none-" + platform.replace("-", "_").replace(".", "_")
