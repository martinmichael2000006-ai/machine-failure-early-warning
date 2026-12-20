"""One-click publisher: uploads this project to YOUR GitHub, then opens the pre-filled Streamlit Cloud deploy page.
Put this file in the project folder (next to app.py) and double-click it (or run:  python publish.py).
Needs: Python, Git (https://git-scm.com/downloads) and a GitHub Personal Access Token (the script explains how)."""
import base64, getpass, json, os, re, shutil, subprocess, sys, urllib.error, urllib.request, webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
DRY = os.environ.get("PUBLISH_DRY_RUN") == "1"          # local test: no network, no push
DEFAULT_REPO = "machine-failure-early-warning"
MAIN_FILE = "app.py"
REQUIRED = ["app.py", "common.py", "requirements.txt", "artifacts/model.joblib", "artifacts/metadata.json",
            "artifacts/background.csv", "reports/figures/11_xai_global.png"]


def say(msg=""):
    print(msg, flush=True)


def finish(code=0):
    input("\nPress Enter to close...")
    sys.exit(code)


def run(args, auth_header=None, check=True):
    cmd = ["git"]
    if auth_header:
        cmd += ["-c", f"http.extraheader={auth_header}"]
    p = subprocess.run(cmd + args, capture_output=True, text=True)
    if check and p.returncode != 0:
        say(f"\nGit command failed: git {' '.join(args)}\n{(p.stderr or p.stdout).strip()}")
        finish(1)
    return p


def api(method, path, token, body=None):
    req = urllib.request.Request("https://api.github.com" + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                          "User-Agent": "publish-script", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:
            return e.code, {}


def main():
    say("=== Publish project to GitHub + Streamlit Cloud ===\n")
    if not shutil.which("git"):
        say("Git is not installed. Install it from https://git-scm.com/downloads , then run this file again.")
        finish(1)
    missing = [f for f in REQUIRED if not (ROOT / f).exists()]
    if missing:
        say("These files are missing, so the app would not work online:\n  " + "\n  ".join(missing))
        say("\nRun  python eda.py  and  python train.py  first (they create artifacts/ and reports/), then run this again.")
        finish(1)

    if DRY:
        login, uid, token, repo = "testuser", 1, "x", DEFAULT_REPO
    else:
        say("You need a GitHub token (one time, 1 minute):")
        say("  1) Open https://github.com/settings/tokens/new?scopes=repo&description=streamlit-deploy")
        say("  2) Scroll down, click 'Generate token', copy the token (starts with ghp_ or github_pat_)")
        say("  Paste it below. It is NOT saved anywhere (you can delete the token on GitHub afterwards).\n")
        token = getpass.getpass("GitHub token (typing is hidden): ").strip()
        code, me = api("GET", "/user", token)
        if code != 200:
            say("GitHub did not accept this token. Make sure you copied all of it and that 'repo' access is ticked.")
            finish(1)
        login, uid = me["login"], me["id"]
        say(f"Signed in to GitHub as: {login}")
        repo = input(f"Repository name [{DEFAULT_REPO}]: ").strip() or DEFAULT_REPO
        repo = re.sub(r"[^A-Za-z0-9._-]", "-", repo)

    # --- make the project ready for the cloud (small, safe edits) ---
    gi = ROOT / ".gitignore"
    wanted = [".venv/", "__pycache__/", "*.pyc", "*.zip", "*.docx", "data/*.csv", ".DS_Store"]
    have = gi.read_text(encoding="utf-8").splitlines() if gi.exists() else []
    gi.write_text("\n".join(have + [w for w in wanted if w not in have]) + "\n", encoding="utf-8")

    req = ROOT / "requirements.txt"
    lines = [l for l in req.read_text(encoding="utf-8").splitlines() if l.strip() and not l.lower().startswith("shap")]
    try:  # pin scikit-learn to the version that trained the saved model (it is a pickle)
        import sklearn
        lines = [f"scikit-learn=={sklearn.__version__}" if l.lower().startswith("scikit-learn") else l for l in lines]
        say(f"Pinned scikit-learn=={sklearn.__version__} (the version on this computer, which trained the model).")
    except Exception:
        say("Could not detect scikit-learn here; leaving requirements.txt as is.")
    req.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- GitHub repo ---
    existed = False
    if not DRY:
        code, data = api("POST", "/user/repos", token, {"name": repo, "private": False,
                         "description": "Machine Failure Early Warning - ML project (AI4I 2020, Streamlit)"})
        if code == 201:
            say(f"Created repository {login}/{repo}")
        elif code == 422:
            existed = True
            say(f"Repository {login}/{repo} already exists - will upload into it.")
        else:
            say(f"Could not create the repository (HTTP {code}): {data.get('message', '')}")
            finish(1)

    # --- git ---
    if not (ROOT / ".git").exists():
        run(["init"])
    run(["checkout", "-B", "main"])
    if not run(["config", "user.name"], check=False).stdout.strip():
        run(["config", "user.name", login])
        run(["config", "user.email", f"{uid}+{login}@users.noreply.github.com"])
    run(["add", "-A"])
    c = run(["commit", "-m", "Machine failure early warning: code, model, reports, Streamlit app"], check=False)
    if c.returncode != 0 and "nothing to commit" not in (c.stdout + c.stderr):
        say("Commit failed:\n" + (c.stderr or c.stdout)); finish(1)
    url = f"https://github.com/{login}/{repo}.git"
    if run(["remote", "get-url", "origin"], check=False).returncode == 0:
        run(["remote", "set-url", "origin", url])
    else:
        run(["remote", "add", "origin", url])

    if DRY:
        say("[dry run] stopping before push. Files that would be uploaded:")
        say(run(["ls-files"]).stdout)
        finish(0)

    header = "Authorization: Basic " + base64.b64encode(f"x-access-token:{token}".encode()).decode()
    say("Uploading to GitHub...")
    push = run(["push", "-u", "origin", "main"], auth_header=header, check=False)
    if push.returncode != 0:
        say("Normal upload was rejected:\n" + push.stderr.strip())
        if existed and input("\nOverwrite the repository content with this folder? (y/n): ").lower().startswith("y"):
            push = run(["push", "-u", "--force", "origin", "main"], auth_header=header, check=False)
        if push.returncode != 0:
            say("Upload failed."); finish(1)

    repo_url = f"https://github.com/{login}/{repo}"
    deploy_url = f"https://share.streamlit.io/deploy?repository={login}/{repo}&branch=main&mainModule={MAIN_FILE}"
    say("\nUploaded!  GitHub repository: " + repo_url)
    say("\nNow opening the Streamlit Cloud deploy page (already filled in).")
    say("  - Sign in with GitHub and allow access to the repository if it asks.")
    say("  - Click 'Deploy'. Wait a few minutes until the app opens.")
    say("  - Copy the app address from the browser (ends with .streamlit.app).")
    webbrowser.open(deploy_url)
    app_url = input("\nPaste the final app link here and press Enter (or just press Enter to skip): ").strip()

    out = [f"GitHub repository: {repo_url}", f"Streamlit deploy page: {deploy_url}",
           f"Streamlit app: {app_url or '(not entered yet)'}"]
    (ROOT / "LINKS.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    say("\n=== YOUR LINKS (also saved in LINKS.txt) ===\n" + "\n".join(out))
    finish(0)


if __name__ == "__main__":
    main()
