import ast
import glob


def test_jetson_code_is_python36():
    paths = [p for p in glob.glob("jetson/**/*.py", recursive=True) if not p.endswith("snap.py")]
    assert paths
    for path in paths:
        src = open(path).read()
        ast.parse(src, path, feature_version=(3, 7))   # 3.14's ast accepts >= 3.7 only
        for banned in ("dataclasses", "from __future__ import annotations", "breakpoint(", ":="):
            assert banned not in src, (path, banned)
    # the real 3.6 check runs on the Jetson: deploy.sh does `python3 -m compileall -q`
