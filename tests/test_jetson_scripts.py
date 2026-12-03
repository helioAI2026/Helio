import shlex


def test_deploy_rsync_excludes_are_separate_options():
    lines = [l for l in open("jetson/deploy.sh") if l.startswith("rsync") and "jetson/ " in l]
    assert len(lines) == 1
    args = shlex.split(lines[0].replace("${RSYNC_OPTS:-}", ""))
    sources = [a for a in args[1:] if not a.startswith("-") and args[args.index(a) - 1] != "--exclude"]
    assert sources == ["jetson/", "$JETSON:$DEST/"], sources
    excludes = [args[i + 1] for i, a in enumerate(args) if a == "--exclude"]
    assert set(excludes) >= {"samples", "snap.py", "serial_upload.py", "__pycache__", "model"}
