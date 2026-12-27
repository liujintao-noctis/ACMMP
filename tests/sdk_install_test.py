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
            tool = sdk / bindir / name
            help_text = subprocess.check_output([tool, "--help"], text=True)
            if name in ("acmmp_reconstruct", "acmmp_replay_fusion", "ACMMP", "acmmp_refuse"):
                if "indoor V5" not in help_text or "--priors" not in help_text:
                    raise AssertionError(f"missing indoor defaults in {name} help")


if __name__ == "__main__":
    check_sdk(*sys.argv[1:])
