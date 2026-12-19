"""Execute workflow run blocks with fake Python and Git commands only."""
import re
import subprocess
import textwrap
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
REFRESH = (WORKFLOWS / "refresh.yml").read_text()
TESTS = (WORKFLOWS / "tests.yml").read_text()
PIN = "b" * 40
OLD = "c" * 40
MAIN = "refs/heads/main"


def block(workflow, marker):
    body = workflow.split(marker, 1)[1].split("        run: |\n", 1)[1]
    return textwrap.dedent(re.split(r"(?m)^      - ", body, 1)[0])


# No training, network access, real index or credentials. An absent/stale
# candidate directory and an incorrect previous snapshot are observable here.
FAKES = r"""
python() {
  echo "$*" >> calls
  [[ "$*" != *"$FAIL_AT"* ]] || return 1
  case "$*" in
    "-m src.fetch_data --print-latest-commit") echo "$LATEST" ;;
    "-m src.fetch_data --print-pinned-commit") cat models/pin ;;
    "-m src.fetch_data --commit "*) ;;
    "-m src.train")
      [[ ! -e models && -s "$RUNNER_TEMP/previous_models/pin" ]]
      mkdir models
      echo untrusted > models/pin ;;
    "-m src.release_verification inventory") echo verified ;;
    "-m pytest -q"|"-m src.release_verification candidate "*|"-m src.release_verification stage "*) ;;
    *) return 1 ;;
  esac
}
git() {
  echo "git $*" >> calls
  [[ "$1" != "$FAIL_AT" ]] || return 1
  case "$1" in
    rev-parse) echo head ;;
    diff) if [[ "$UNCHANGED" != true ]]; then echo models/model.joblib; fi ;;
    config|commit|push) ;;
    *) return 1 ;;
  esac
}
"""


@pytest.fixture
def runner(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/pin").write_text(OLD)
    (tmp_path / "calls").touch()
    output = tmp_path / "outputs"

    def run(script, **env):
        output.write_text("")
        result = subprocess.run(
            ["bash", "-c", FAKES + script], cwd=tmp_path, text=True, capture_output=True,
            env={"PATH": "/usr/bin:/bin", "RUNNER_TEMP": str(tmp_path), "GITHUB_OUTPUT": str(output),
                 "LATEST": PIN, "GITHUB_REF": MAIN, "GITHUB_SHA": "head", "FAIL_AT": "never",
                 "FORCE": "", "UNCHANGED": "false", "ALLOW_PUBLICATION": "", **env},
        )
        outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
        return result.returncode, outputs, (tmp_path / "calls").read_text().splitlines()

    return run


def test_ci_paths(runner):
    shipped, clean = TESTS.split("\n  test:\n")
    assert "  shipped-models:" in shipped and "name: Shipped model verification" in shipped
    for job in (shipped, clean):
        assert "timeout-minutes: 30" in job
    assert "src.train" not in shipped
    offsets = [shipped.index(token) for token in (
        "Snapshot committed models", "--print-pinned-commit", '--commit "$pin"', "src.build_dataset",
        'src.release_verification shipped --expected-commit "$pin"', "python -m pytest -q",
        "AppTest.from_file", "Verify committed model artifacts are unchanged",
    )]
    assert offsets == sorted(offsets)
    status, _, calls = runner(block(clean, "Train once"))
    assert status == 0
    assert calls == [
        "-m src.fetch_data --print-pinned-commit", f"-m src.fetch_data --commit {OLD}", "-m src.train",
        "-m src.release_verification inventory", "-m pytest -q",
        f"-m src.release_verification candidate --expected-commit {OLD} --digest verified",
    ]


CHECK = block(REFRESH, "id: check")
VERIFY = block(REFRESH, "id: verify")
PUBLISH = block(REFRESH, "Publish only")


def test_refresh_authorization_and_step_dependencies():
    assert "if: github.ref == 'refs/heads/main'" in REFRESH
    assert "if: steps.check.outputs.changed == 'true'" in REFRESH
    assert "continue-on-error" not in REFRESH
    guard = REFRESH.split("Publish only", 1)[1].split("if: >-", 1)[1].split("shell:", 1)[0]
    assert " ".join(guard.split()) == (
        "success() && steps.check.outcome == 'success' && steps.verify.outcome == 'success' && "
        "github.ref == 'refs/heads/main' && vars.GIDIGBO_ALLOW_MODEL_PUBLICATION == 'true'"
    )
    assert "DIGEST: ${{ steps.verify.outputs.digest }}" in REFRESH
    assert REFRESH.count("PIN: ${{ steps.check.outputs.latest }}") == 2
    assert REFRESH.count("inputs.force") == 1


@pytest.mark.parametrize("allow,ref", [("", MAIN), ("false", MAIN), ("TRUE", MAIN),
                                       ("true", "refs/heads/topic"), ("true", "refs/tags/main")])
def test_force_only_requests_training(runner, allow, ref):
    status, outputs, _ = runner(CHECK, LATEST=OLD, FORCE="true")
    assert status == 0 and outputs == {"latest": OLD, "changed": "true"}
    status, _, calls = runner(PUBLISH, PIN=OLD, DIGEST="verified", FORCE="true",
                              ALLOW_PUBLICATION=allow, GITHUB_REF=ref)
    assert status != 0
    assert not any("stage" in cmd or cmd.startswith("git ") for cmd in calls)


def test_schedule_no_change(runner):
    status, outputs, _ = runner(CHECK, LATEST=OLD)
    assert status == 0 and outputs == {"latest": OLD, "changed": "false"}


@pytest.mark.parametrize("fail", ["--commit", "src.train", "inventory", "pytest", "candidate"])
def test_failed_mandatory_step_cannot_issue_digest(runner, fail):
    status, outputs, calls = runner(VERIFY, PIN=PIN, FAIL_AT=fail)
    assert status != 0 and not outputs
    assert fail in calls[-1]


@pytest.mark.parametrize("fail", ["stage", "diff", "commit", "push"])
def test_publish_errors_stop_immediately(runner, fail):
    status, _, calls = runner(PUBLISH, ALLOW_PUBLICATION="true", PIN=PIN, DIGEST="verified", FAIL_AT=fail)
    assert status != 0 and fail in calls[-1]
    assert not any("push" in cmd for cmd in calls[:-1])


@pytest.mark.parametrize("unchanged", ["true", "false"])
def test_authorized_refresh(runner, tmp_path, unchanged):
    status, check, _ = runner(CHECK)
    assert status == 0 and check == {"latest": PIN, "changed": "true"}
    status, verified, _ = runner(VERIFY, PIN=check["latest"])
    assert status == 0 and verified == {"digest": "verified"}
    status, _, calls = runner(PUBLISH, PIN=check["latest"], DIGEST=verified["digest"],
                              ALLOW_PUBLICATION="true", UNCHANGED=unchanged)
    assert status == 0
    assert calls[:10] == [
        "-m src.fetch_data --print-latest-commit", "-m src.fetch_data --print-pinned-commit",
        f"-m src.fetch_data --commit {PIN}", "-m src.train", "-m src.release_verification inventory",
        "-m pytest -q", f"-m src.release_verification candidate --expected-commit {PIN} "
        f"--previous-dir {tmp_path}/previous_models --digest verified",
        "git rev-parse HEAD", "-m src.release_verification stage --digest verified", "git diff --cached --name-only",
    ]
    if unchanged == "true":
        assert len(calls) == 10
    else:
        assert calls[-2:] == [f"git commit -m Refresh data and model (scrape_ufc_stats@{PIN})",
                              "git push origin HEAD:refs/heads/main"]
