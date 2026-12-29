"""scripts/check_commit_privacy.py のテスト。

このファイル自体がチェックに引っかからないよう、偽の鍵などは文字列をつないで作る。
"""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_commit_privacy as cp  # noqa: E402

AT = "@"
FAKE_AWS = "AKIA" + "ABCDEFGH12345678"
FAKE_MAIL = "taro.test" + AT + "gmail.com"
FAKE_IP = "52.10." + "20.30"


def _levels(text, terms=()):
    return [f.level for f in cp.scan_text(text, "x", terms)]


@pytest.mark.parametrize("text", [
    FAKE_AWS,
    "sk-" + "ant-api03-abcdefghijkl",
    "gh" + "p_" + "a" * 36,
    "-----BEGIN RSA " + "PRIVATE KEY-----",
    "pass" + "word = 'Abcdef123456789'",
    '"api' + '_key": "Zx81kfkf93kdkd02"',
    "https://user:" + "pw12345" + AT + "host.example.com/",
    FAKE_MAIL,
    "http://" + FAKE_IP + ":5000",
    "090-" + "1234-5678",
])
def test_ng(text):
    assert cp.NG in _levels(text)


@pytest.mark.parametrize("text", [
    "http://127.0.0.1:50021", "0.0.0.0", "192.168.0.10", "http://1.2.3.4:5000", "http://<EC2-IP>:5000",
    "Co-Authored-By: Claude <noreply" + AT + "anthropic.com>",
    "api_key = os.environ['API_KEY']", "password = settings.password", "access_token = load_access_token",
    "2026-12-29 16-56-13", "max_tokens=512", "@pytest.mark.parametrize",
])
def test_safe(text):
    assert _levels(text) == []


def test_home_path_is_check_only():
    assert _levels("C:\\Users\\" + "someone\\x") == [cp.CHECK]
    assert _levels("/home/" + "<user>/x") == []


@pytest.mark.parametrize("text", ["12," + "300円", "5" + "万円", "¥" + "4,000"])
def test_money_is_check_only(text):
    assert _levels(text) == [cp.CHECK]


def test_registered_terms(tmp_path):
    path = tmp_path / "terms.txt"
    path.write_text("# メモ\n\n山田花子\n", encoding="utf-8")
    terms = cp.load_terms(path)
    assert terms == ["山田花子"]
    assert _levels("山田花子さんへ", terms) == [cp.NG]
    assert cp.load_terms(tmp_path / "none.txt") == []


def test_value_is_masked():
    assert all(FAKE_AWS not in f.sample for f in cp.scan_text(FAKE_AWS, "x"))


@pytest.mark.parametrize("path,level", [
    (".env", cp.NG), ("a/.env.local", cp.NG), ("a/server.pem", cp.NG), ("a/shot.png", cp.CHECK),
])
def test_paths(path, level):
    assert level in [f.level for f in cp.scan_path(path)]


def test_safe_paths():
    assert cp.scan_path(".env.example") == []
    assert cp.scan_path("src/pipeline.py") == []


@pytest.fixture
def repo(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t" + AT + "example.com",
                        "-c", "commit.gpgsign=false", *args],
                       cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "a.txt").write_text("ok\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "init")
    git("tag", "base")
    monkeypatch.setattr(cp, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cp, "TERMS_PATH", tmp_path / "none.txt")
    monkeypatch.setattr(cp.load_terms, "__defaults__", (tmp_path / "none.txt",))
    return tmp_path, git


def test_staged_reports_added_line(repo, capsys):
    root, git = repo
    (root / "日本語.txt").write_text("1行目\n" + FAKE_MAIL + "\n", encoding="utf-8")
    git("add", ".")
    assert cp.main(["--staged"]) == 1
    out = capsys.readouterr().out
    assert "日本語.txt:2" in out and FAKE_MAIL not in out


def test_staged_ignores_removed_line(repo):
    root, git = repo
    (root / "a.txt").write_text(FAKE_MAIL + "\n", encoding="utf-8")
    git("commit", "-qam", "x")
    (root / "a.txt").write_text("ok\n", encoding="utf-8")
    git("add", ".")
    assert cp.main(["--staged"]) == 0


def test_range_finds_secret_deleted_later(repo):
    root, git = repo
    (root / "a.txt").write_text(FAKE_AWS + "\n", encoding="utf-8")
    git("commit", "-qam", "add")
    (root / "a.txt").write_text("ok\n", encoding="utf-8")
    git("commit", "-qam", "remove")
    assert cp.main(["--range", "base..HEAD"]) == 1


def test_messages_are_checked(repo):
    root, git = repo
    message = root / "msg.txt"
    message.write_text("連絡先 " + FAKE_MAIL, encoding="utf-8")
    assert cp.main(["--staged", "--message-file", str(message)]) == 1
    git("commit", "-q", "--allow-empty", "-F", str(message))
    assert cp.main(["--range", "base..HEAD"]) == 1


def test_bad_range_is_error(repo):
    assert cp.main(["--range", "no-such..HEAD"]) == 2
