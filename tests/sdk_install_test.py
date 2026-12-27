"""Check the relocatable SDK component, including legacy tool names."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def check_sdk(cmake, build, config, bindir, libdir):
    with tempfile.TemporaryDirectory() as tmp:
        command = [cmake, "--install", build, "--prefix", "/sdk", "--component", "acmmp_sdk"]
        if config:
            command.extend(["--config", config])
        subprocess.run(command, env=dict(os.environ, DESTDIR=tmp), check=True)
        sdk = Path(tmp) / "sdk"
        lib = sdk / libdir
        if not (lib / "libacmmp.so.3").samefile(lib / "libacmmp.so") or (lib / "libacmmp.so.2").exists():
            raise AssertionError("incompatible View and Options layouts must not reuse ABI 2")
        for name in ("acmmp_post_cloud", "acmmp_reconstruct", "acmmp_replay_fusion",
                     "acmmp_select_views", "ACMMP", "acmmp_refuse", "acmmp_select"):
            subprocess.run([sdk / bindir / name, "--help"], check=True)


if __name__ == "__main__":
    check_sdk(*sys.argv[1:])
