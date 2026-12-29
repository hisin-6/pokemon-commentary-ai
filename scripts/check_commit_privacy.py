"""コミット・push の前に、個人情報や鍵・トークンが混ざっていないか調べる。

使い方（WSL のプロジェクト直下から）:
    python3 scripts/check_commit_privacy.py --staged                      # git add 済みの変更
    python3 scripts/check_commit_privacy.py --staged --message-file <path> # コミットメッセージも
    python3 scripts/check_commit_privacy.py --range origin/dev..HEAD      # push するコミット全部

- 追加された行・ファイル名・コミットメッセージを見る。--range は途中で消した行も調べる
  （後のコミットで消しても、push すれば履歴に残るため）
- 見つかった値は伏せて表示する（ログや会話に本物を残さない）
- 名前など機械で判別できない言葉は .claude/privacy-terms.txt（git管理外）に1行1語で書く
- 終了コード: 0=NGなし（「確認」は残ることがある）／1=NGあり／2=調べられなかった
"""

from __future__ import annotations

import argparse
import ipaddress
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TERMS_PATH = PROJECT_ROOT / ".claude" / "privacy-terms.txt"

NG, CHECK = "NG", "確認"

_SECRET_PATTERNS = [
    ("AWSアクセスキー", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Anthropicのキー", re.compile(r"\bsk-ant-[\w-]{10,}")),
    ("APIキー（sk-）", re.compile(r"\bsk-(?!ant-)[\w-]{20,}")),
    ("GitHubトークン", re.compile(r"\b(?:gh[pousr]_\w{20,}|github_pat_\w{20,})")),
    ("Google APIキー", re.compile(r"\bAIza[\w-]{30,}")),
    ("Slackトークン", re.compile(r"\bxox[abeoprs]-[\w-]{10,}")),
    ("Hugging Faceトークン", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("JWT", re.compile(r"\beyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]+")),
    ("秘密鍵", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY")),
    ("URL内のパスワード", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@<>{}]+:[^\s/@<>{}$]+@")),
]
# api_key = "..." のような直書き。os.environ[...] や <置き換え> は対象外
_ASSIGNED_SECRET = re.compile(
    r"(?i)(?:api[_-]?key|secret(?:[_-]?(?:access[_-]?)?key)?|access[_-]?token|auth[_-]?token"
    r"|oauth[_-]?token|password|passwd)[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9+/_=.-]{12,})")
_CODE_REFERENCE = re.compile(r"^(?:os\.|self\.|settings\.|config\.|args\.|[a-z_]+(?:\.[a-z_]+)*$)")
_EMAIL = re.compile(r"[\w.%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
_SAFE_EMAIL_DOMAINS = ("example.com", "example.org", "example.net", "users.noreply.github.com")
_SAFE_EMAILS = ("noreply@anthropic.com", "git@github.com")
_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_SAFE_IPS = ("1.2.3.4", "8.8.8.8", "1.1.1.1")
_PHONE = re.compile(r"(?<![\d-])0\d{1,3}-\d{2,4}-\d{4}(?![\d-])")
_HOME_PATH = re.compile(r"(?:[\\/]Users[\\/]+|/home/)(?!<|\{|\$|user\b|username\b)[\w.-]+")

_MONEY = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+ ?万) ?円|[¥￥] ?\d[\d,]*")

_NG_NAMES = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:\.(?!example$|sample$|template$)[^/]*)?|id_(?:rsa|ed25519|ecdsa)"
    r"|credentials(?:\.json)?|[^/]+\.(?:pem|key|ppk|p12|pfx))$")
_BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".wav", ".mp3", ".pdf",
                    ".sqlite", ".db", ".zip", ".pt", ".pth", ".vrm", ".xlsx", ".docx"}


@dataclass(frozen=True)
class Finding:
    level: str
    kind: str
    where: str
    sample: str


def mask(value: str) -> str:
    return value[:2] + "*" * min(max(len(value) - 2, 3), 10)


def load_terms(path: Path = TERMS_PATH) -> list[str]:
    if not path.exists():
        return []
    lines = (line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def scan_text(text: str, where: str, terms: list[str] = ()) -> list[Finding]:
    found = [Finding(NG, kind, where, mask(m.group()))
             for kind, pattern in _SECRET_PATTERNS for m in pattern.finditer(text)]
    for m in _ASSIGNED_SECRET.finditer(text):
        if not _CODE_REFERENCE.match(m.group(1)):
            found.append(Finding(NG, "鍵・パスワードの直書き", where, mask(m.group(1))))
    for m in _EMAIL.finditer(text):
        domain = m.group(1).lower()
        if m.group().lower() not in _SAFE_EMAILS and not domain.endswith(_SAFE_EMAIL_DOMAINS):
            found.append(Finding(NG, "メールアドレス", where, mask(m.group())))
    for m in _IP.finditer(text):
        try:
            is_global = ipaddress.ip_address(m.group()).is_global
        except ValueError:
            continue
        if is_global and m.group() not in _SAFE_IPS:
            found.append(Finding(NG, "公開IPアドレス", where, mask(m.group())))
    found += [Finding(NG, "電話番号らしき数字", where, mask(m.group())) for m in _PHONE.finditer(text)]
    lowered = text.lower()
    found += [Finding(NG, "登録した言葉", where, mask(t)) for t in terms if t.lower() in lowered]
    found += [Finding(CHECK, "ユーザー名入りのパス", where, mask(m.group().lstrip("\\/")))
              for m in _HOME_PATH.finditer(text)]
    found += [Finding(CHECK, "金額（契約・見積もりなら伏せる）", where, mask(m.group()))
              for m in _MONEY.finditer(text)]
    return found


def scan_path(path: str, terms: list[str] = ()) -> list[Finding]:
    found = [f for f in scan_text(path, "ファイル名", terms)]
    if _NG_NAMES.search(path):
        found.append(Finding(NG, "秘密情報用のファイル", path, PurePosixPath(path).name))
    if PurePosixPath(path).suffix.lower() in _BINARY_SUFFIXES:
        found.append(Finding(CHECK, "中身を機械で読めないファイル", path, "目で見て確認"))
    return found


def scan_patch(patch: str, terms: list[str] = ()) -> list[Finding]:
    """`-U0` の差分から、追加された行だけを調べる。"""
    found: list[Finding] = []
    path, line_no, in_hunk = "?", 0, False
    for line in patch.split("\n"):
        if line.startswith("diff --git "):
            in_hunk = False
        elif not in_hunk and line.startswith("+++ "):
            path = re.sub(r"^b/", "", line[4:].rstrip("\t\r"))
        elif line.startswith("@@ "):
            line_no, in_hunk = int(re.search(r"\+(\d+)", line).group(1)), True
        elif in_hunk and line.startswith("+"):
            found += scan_text(line[1:], f"{path}:{line_no}", terms)
            line_no += 1
    return found


def _git(*args: str) -> str:
    result = subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=PROJECT_ROOT,
                            capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", "replace").strip())
    return result.stdout.decode("utf-8", "replace")


_DIFF_OPTS = ("-U0", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames",
              "--src-prefix=a/", "--dst-prefix=b/")
_NAME_OPTS = ("--name-only", "--diff-filter=d", "--no-renames", "-z")


def collect(range_: str | None, terms: list[str]) -> tuple[int, list[Finding]]:
    """(調べたファイル数, 見つかったもの) を返す。"""
    if range_ is None:
        names = _git("diff", "--cached", *_NAME_OPTS)
        found = scan_patch(_git("diff", "--cached", *_DIFF_OPTS), terms)
    else:
        # -m: マージコミットの差分も対象にする
        names = _git("log", "-m", "--format=", *_NAME_OPTS, range_)
        found = scan_patch(_git("log", "-m", "-p", "--format=", *_DIFF_OPTS, range_), terms)
        found += scan_text(_git("log", "--format=%B", range_), "コミットメッセージ", terms)
    paths = {name.strip("\n") for name in names.split("\0")} - {""}
    for path in sorted(paths):
        found += scan_path(path, terms)
    return len(paths), found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="コミット・push 前の個人情報チェック")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--staged", action="store_true", help="git add 済みの変更を調べる")
    target.add_argument("--range", help="調べるコミットの範囲（例: origin/dev..HEAD）")
    parser.add_argument("--message-file", type=Path, help="これから使うコミットメッセージ")
    args = parser.parse_args(argv)
    try:
        terms = load_terms()
        count, found = collect(args.range, terms)
        if args.message_file:
            found += scan_text(args.message_file.read_text(encoding="utf-8"),
                               "コミットメッセージ", terms)
    except (OSError, RuntimeError, UnicodeError) as exc:
        print(f"調べられませんでした: {exc}", file=sys.stderr)
        return 2

    unique = list(dict.fromkeys(found))
    for level in (NG, CHECK):
        for f in (f for f in unique if f.level == level):
            print(f"[{f.level}] {f.kind}  {f.where}  {f.sample}")
    ng = sum(f.level == NG for f in unique)
    print(f"調べたファイル {count}件 / NG {ng}件 / 確認 {len(unique) - ng}件 / 登録した言葉 {len(terms)}語")
    if count == 0:
        print("対象の変更がありません（git add を忘れていないか確認）")
    return 1 if ng else 0


if __name__ == "__main__":
    sys.exit(main())
