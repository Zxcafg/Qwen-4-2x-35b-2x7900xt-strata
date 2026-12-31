"""Patch serve/longvideo.py to delegate local video files to an external STRATA_VIDEO_PAGE hook.

Usage:
    python3 longvideo-page-hook.py /path/to/strata/serve/longvideo.py

When the file pointed to by STRATA_VIDEO_PAGE exists, every local video sent through the
Strata server (WebUI or API) is processed by that script outside the engine's Python/ROCm
environment. Removing or renaming the script disables the hook without restarting the engine.
"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()


def rep(old: str, new: str) -> None:
    global s
    assert s.count(old) == 1, f"Expected unique match for: {old!r}"
    s = s.replace(old, new)


rep("import re\n", "import re\nimport subprocess\n")
rep(
    'ASK = ("These',
    '# Optional external video pipeline (set STRATA_VIDEO_PAGE to your script path).\n'
    'PAGE = os.environ.get("STRATA_VIDEO_PAGE", "")\n'
    'ASK = ("These',
)
rep(
    "        if seconds and seconds > DIRECT_S:\n",
    "        if seconds and seconds > (0 if PAGE and os.path.isfile(PAGE) else DIRECT_S):\n",
)
rep(
    "def notes(path: str,",
    '''def page_notes(path: str, progress) -> str:
    """Run the external STRATA_VIDEO_PAGE script isolated from the engine's libraries."""
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
    env["PATH"] = "/usr/local/bin:/usr/bin:/bin"
    run = subprocess.Popen(
        ["/usr/bin/python3", "-B", PAGE, path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    out = []
    for line in run.stdout:
        if line.startswith("PROGRESS "):
            progress(line[9:].strip())
        else:
            out.append(line)
    if run.wait():
        raise ValueError("".join(out)[-600:] or "STRATA_VIDEO_PAGE failed")
    return "".join(out)


def notes(path: str,''',
)
rep(
    "    st = os.stat(path)\n",
    "    if PAGE and os.path.isfile(PAGE):\n        return page_notes(path, progress)\n    st = os.stat(path)\n",
)
open(p, "w", encoding="utf-8").write(s)
print(f"Patched {p}")
