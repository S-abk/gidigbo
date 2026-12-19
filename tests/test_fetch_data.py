"""The explicit CI pin never consults a fallback or the network in these tests."""
import pytest

from src import fetch_data as fetch

PIN = "a" * 40


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RAW_DIR", tmp_path)
    monkeypatch.setattr(fetch, "latest_commit", lambda: pytest.fail("second lookup"))
    monkeypatch.setattr(fetch, "pinned_commit", lambda: pytest.fail("pin fallback"))
    monkeypatch.setattr(fetch, "_get", lambda url: pytest.fail("unexpected download"))


def test_exact_commit_and_cache(tmp_path, monkeypatch):
    urls = []
    monkeypatch.setattr(fetch, "_get", lambda url: urls.append(url) or b"EVENT,FIGHTER\n")
    for _ in range(2):
        fetch.main(["--commit", PIN])
    assert urls == [f"https://raw.githubusercontent.com/{fetch.SOURCE_REPO}/{PIN}/{f}" for f in fetch.RAW_FILES]
    assert (tmp_path / fetch.MARKER).read_text() == PIN + "\n"


@pytest.mark.parametrize("value", ["", "0" * 40, "a" * 39, "a" * 41, PIN.upper(), "z" * 40, PIN + "\n"])
def test_invalid_pin(value, monkeypatch):
    with pytest.raises(SystemExit):
        fetch.main(["--commit", value])
    for source, option in (("latest_commit", "--print-latest-commit"), ("pinned_commit", "--print-pinned-commit")):
        monkeypatch.setattr(fetch, source, lambda: value)
        with pytest.raises(ValueError):
            fetch.main([option])


@pytest.mark.parametrize("extra", [["--latest"], ["--print-latest-commit"], ["--print-pinned-commit"], ["--commit", PIN]])
def test_conflicting_options(extra):
    with pytest.raises(SystemExit):
        fetch.main(["--commit", PIN, *extra])


@pytest.mark.parametrize("fault", ["checkout", "missing", "mismatch", "incomplete"])
def test_no_silent_fallback(tmp_path, monkeypatch, fault):
    if fault == "checkout":
        (tmp_path / ".git").mkdir()
    else:
        if fault != "incomplete":
            for name in fetch.RAW_FILES:
                (tmp_path / name).write_bytes(b"EVENT\n")
        if fault != "missing":
            (tmp_path / fetch.MARKER).write_text("b" * 40 if fault == "mismatch" else PIN)
        monkeypatch.setattr(fetch, "download_raw", lambda _: None)
    with pytest.raises(SystemExit):
        fetch.main(["--commit", PIN])
