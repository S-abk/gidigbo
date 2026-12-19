"""Execute workflow run blocks with fake Python and Git commands only."""
import itertools
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from src import quality_gate, release_verification as policy
from test_model_quality import _write_release_dir
from test_release_verification import candidate, fights, release, trainer_evidence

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
  [[ -z "${GITHUB_TOKEN:-}" || ( "$GITHUB_TOKEN" == synthetic-read && "$*" == "-m src.fetch_data --print-"* ) ]]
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
python3() { python "$@"; }
git() {
  if [[ "$1" == -c ]]; then
    [[ "$2" == credential.helper= && "$3" == -c && "$4" == 'credential.helper=!'* ]]
    [[ "$5" == push && "$GITHUB_TOKEN" == synthetic ]]
    shift 4
  else
    [[ -z "${GITHUB_TOKEN:-}" ]]
  fi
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
        if script == CHECK:
            env["GITHUB_TOKEN"] = "synthetic-read"
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", FAKES + script], cwd=tmp_path, text=True, capture_output=True,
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


READ_JOB, WRITE_JOB = REFRESH.split("\n  publish:\n")
AUTHORIZE = block(READ_JOB, "id: authorize")
CHECK = block(REFRESH, "id: check")
VERIFY = block(REFRESH, "id: verify")
STAGE = block(WRITE_JOB, "id: stage")
PUSH = block(WRITE_JOB, "Push with")
TRANSFER_IF = READ_JOB.split("id: transfer", 1)[1].split("if: >-", 1)[1].split("uses:", 1)[0].strip()
PUBLISH_IF = WRITE_JOB.split("if: ", 1)[1].splitlines()[0]
PUSH_IF = WRITE_JOB.split("Push with", 1)[1].split("if: ", 1)[1].splitlines()[0]


def actions_allows(expression, fields, success=True):
    """Evaluate the workflow's conjunctions with Actions' case-insensitive string equality."""
    for condition in expression.split("&&"):
        if condition.strip() == "success()":
            if not success:
                return False
            continue
        key, expected = re.fullmatch(r"([\w.]+) == '([^']*)'", condition.strip()).groups()
        if fields[key].casefold() != expected.casefold():
            return False
    return True


def test_refresh_authorization_and_step_dependencies():
    assert "if: github.ref == 'refs/heads/main'" in REFRESH
    assert "if: steps.check.outputs.changed == 'true'" in REFRESH
    assert "continue-on-error" not in REFRESH
    assert "permissions:\n  contents: read" in READ_JOB and "contents: write" not in READ_JOB
    assert "needs: refresh" in WRITE_JOB and "permissions:\n      contents: write" in WRITE_JOB
    for job in (READ_JOB, WRITE_JOB):
        assert job.count("persist-credentials:") == job.count("persist-credentials: false") == 1
        assert job.count("secrets.GITHUB_TOKEN") == 1
        assert "timeout-minutes: 30" in job
    assert READ_JOB.index("id: authorize") < READ_JOB.index("actions/checkout") < READ_JOB.index("Install dependencies")
    assert READ_JOB.index("id: check") < READ_JOB.index("secrets.GITHUB_TOKEN") < READ_JOB.index("id: verify")
    assert WRITE_JOB.index("id: stage") < WRITE_JOB.index("Push with") < WRITE_JOB.index("secrets.GITHUB_TOKEN")
    assert "ref: ${{ github.sha }}" in WRITE_JOB
    assert "transfer: ${{ steps.transfer.outcome }}" in READ_JOB
    assert "digest: ${{ steps.verify.outputs.digest }}" in READ_JOB
    assert "pin: ${{ steps.check.outputs.latest }}" in READ_JOB
    assert "PIN: ${{ steps.check.outputs.latest }}" in READ_JOB
    assert "DIGEST: ${{ needs.refresh.outputs.digest }}" in WRITE_JOB
    assert "PIN: ${{ needs.refresh.outputs.pin }}" in WRITE_JOB
    assert READ_JOB.count("verified-models-${{ github.run_attempt }}") == 2
    assert "name: ${{ needs.refresh.outputs.artifact }}" in WRITE_JOB
    assert "path: verified-models" in WRITE_JOB
    assert REFRESH.count("inputs.force") == 1
    assert TRANSFER_IF.startswith("success() &&") and PUBLISH_IF.startswith("success() &&")


@pytest.mark.parametrize("operation", ["get", "store", "erase"])
def test_push_helper_only_supplies_ephemeral_credentials(tmp_path, operation):
    helper = PUSH.split("'credential.helper=!", 1)[1].split("' push", 1)[0]
    result = subprocess.run(["sh", "-ec", f"{helper} {operation}"], cwd=tmp_path,
                            env={"GITHUB_TOKEN": "synthetic"}, check=True, text=True, capture_output=True)
    assert result.stdout == ("username=x-access-token\npassword=synthetic\n" if operation == "get" else "")
    assert not result.stderr and not list(tmp_path.iterdir())


@pytest.mark.parametrize("allow", ["", "false", "TRUE", "True", "true"])
@pytest.mark.parametrize("ref", [MAIN, "refs/heads/Main", "refs/heads/MAIN", "refs/heads/topic", "refs/tags/main"])
def test_force_only_requests_training(runner, allow, ref):
    branch_if = READ_JOB.split("    if: ", 1)[1].splitlines()[0]
    admitted = actions_allows(branch_if, {"github.ref": ref})
    assert admitted == (ref.casefold() == MAIN)
    status, auth, _ = runner(AUTHORIZE, ALLOW_PUBLICATION=allow, GITHUB_REF=ref)
    assert (status == 0) == (ref == MAIN)
    allowed = ref == MAIN and allow == "true"
    assert auth == ({"publish": "yes"} if allowed else {})
    # Include skipped mandatory steps even when the enclosing job reports success.
    outcomes = ("success", "failure", "cancelled", "skipped")
    for check, verify, transfer, result in itertools.product(outcomes, repeat=4):
        upload = admitted and not status and actions_allows(TRANSFER_IF, {
            "steps.authorize.outputs.publish": auth.get("publish", ""),
            "steps.check.outcome": check, "steps.verify.outcome": verify,
        })
        assert upload == (allowed and check == verify == "success")
        writable = actions_allows(PUBLISH_IF, {
            "needs.refresh.result": result, "needs.refresh.outputs.transfer": transfer if upload else "skipped",
        })
        assert writable == (allowed and check == verify == transfer == result == "success")
    status, outputs, _ = runner(CHECK, LATEST=OLD, FORCE="true")
    assert status == 0 and outputs == {"latest": OLD, "changed": "true"}
    if not allowed:
        status, _, calls = runner(STAGE, PIN=OLD, DIGEST="verified", FORCE="true",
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
    status, outputs, calls = runner(STAGE, ALLOW_PUBLICATION="true", PIN=PIN, DIGEST="verified", FAIL_AT=fail)
    if fail == "push":
        assert status == 0 and outputs == {"push": "yes"}
        status, _, calls = runner(PUSH, GITHUB_TOKEN="synthetic", FAIL_AT=fail)
    else:
        assert not outputs
    assert status != 0 and fail in calls[-1]
    assert not any("push" in cmd for cmd in calls[:-1])


def test_stale_checkout_and_push_guard(runner):
    status, outputs, calls = runner(STAGE, ALLOW_PUBLICATION="true", GITHUB_SHA="different")
    assert status != 0 and not outputs and calls == ["git rev-parse HEAD"]
    for outcome, push in itertools.product(("success", "failure", "cancelled", "skipped"), ("yes", "")):
        fields = {"steps.stage.outcome": outcome, "steps.stage.outputs.push": push}
        assert actions_allows(PUSH_IF, fields) == (outcome == "success" and push == "yes")
        assert not actions_allows(PUSH_IF, fields, success=False)


@pytest.mark.parametrize("unchanged", ["true", "false"])
def test_authorized_refresh(runner, tmp_path, unchanged):
    status, auth, _ = runner(AUTHORIZE, ALLOW_PUBLICATION="true")
    assert status == 0 and auth == {"publish": "yes"}
    status, check, _ = runner(CHECK)
    assert status == 0 and check == {"latest": PIN, "changed": "true"}
    status, verified, _ = runner(VERIFY, PIN=check["latest"])
    assert status == 0 and verified == {"digest": "verified"}
    status, outputs, calls = runner(STAGE, PIN=check["latest"], DIGEST=verified["digest"],
                                    ALLOW_PUBLICATION="true", UNCHANGED=unchanged)
    assert status == 0
    assert calls[:10] == [
        "-m src.fetch_data --print-latest-commit", "-m src.fetch_data --print-pinned-commit",
        f"-m src.fetch_data --commit {PIN}", "-m src.train", "-m src.release_verification inventory",
        "-m pytest -q", f"-m src.release_verification candidate --expected-commit {PIN} "
        f"--previous-dir {tmp_path}/previous_models --digest verified",
        "git rev-parse HEAD", "-m src.release_verification stage --digest verified --from-dir verified-models",
        "git diff --cached --name-only",
    ]
    if unchanged == "true":
        assert len(calls) == 10 and not outputs
    else:
        assert outputs == {"push": "yes"}
        status, _, calls = runner(PUSH, GITHUB_TOKEN="synthetic")
        assert status == 0
        assert calls[-2:] == [f"git commit -m Refresh data and model (scrape_ufc_stats@{PIN})",
                              "git push origin HEAD:refs/heads/main"]


@pytest.mark.parametrize("fault", [None, "changed", "missing", "extra", "scratch", "symlink", "wrong_digest"])
def test_verified_transfer(candidate, tmp_path, monkeypatch, fault):
    source = candidate["models_dir"]
    (source / "candidate_xgboost.joblib").write_bytes(b"scratch")
    digest = policy.verify(**candidate)

    # Apply the upload step's includes/exclusions and simulate extraction into a fresh job.
    patterns = READ_JOB.split("id: transfer", 1)[1].split("path: |", 1)[1].split("if-no-files-found:", 1)[0]
    selected = set()
    for pattern in patterns.split():
        matches = set(source.parent.glob(pattern.lstrip("!")))
        if pattern.startswith("!"):
            selected -= matches
        else:
            selected |= matches
    assert {path.name for path in selected} == set(quality_gate.REQUIRED_RELEASE_ARTIFACTS)
    workspace = tmp_path / "publish"
    received = workspace / "verified-models"
    received.mkdir(parents=True)
    for path in selected:
        shutil.copyfile(path, received / path.name)
    models = _write_release_dir(workspace)
    (models / "model.joblib").write_bytes(b"previous")
    incoming = received / "model.joblib"
    match fault:
        case "changed":
            incoming.write_bytes(b"tampered")
        case "missing":
            incoming.unlink()
        case "extra":
            (received / "unrelated").write_bytes(b"extra")
        case "scratch":
            (received / "candidate_xgboost.joblib").write_bytes(b"scratch")
        case "symlink":
            incoming.unlink()
            incoming.symlink_to(source / "model.joblib")
        case "wrong_digest":
            digest = "0" * 64

    calls = []

    def run(command, *, check):
        assert check
        calls.append(command)

    def blob(command):
        assert command[:3] == ["git", "cat-file", "blob"]
        return (workspace / command[-1].removeprefix(":")).read_bytes()

    monkeypatch.chdir(workspace)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", blob)
    args = ["stage", "--digest", digest, "--from-dir", "verified-models"]
    if fault:
        with pytest.raises(SystemExit) as exc:
            policy.main(args)
        assert exc.value.code == 1 and not calls
        assert (models / "model.joblib").read_bytes() == b"previous"
    else:
        policy.main(args)
        assert calls == [["git", "diff", "--cached", "--quiet"],
                         ["git", "add", "--", *sorted(f"models/{p.name}" for p in selected)]]
        assert policy.digest(policy.inventory(models, shipped=True)) == digest
