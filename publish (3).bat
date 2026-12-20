@echo off & chcp 65001 >nul & cd /d "%~dp0" & (py -3 -x "%~f0" || python -x "%~f0" || (echo Python is not installed. Get it from https://www.python.org/downloads & pause)) & exit /b
"""One-click publisher: uploads this project to YOUR GitHub, then opens the pre-filled Streamlit Cloud deploy page.
Double-click this file (publish.bat) while it sits in the project folder next to app.py.
If the repository already exists on your GitHub, its old content is REPLACED by this folder (the Streamlit app then redeploys by itself).
Needs: Python, Git (https://git-scm.com/downloads) and a GitHub Personal Access Token (the script explains how)."""
import base64, getpass, json, os, re, shutil, subprocess, sys, urllib.error, urllib.request, webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
DRY = os.environ.get("PUBLISH_DRY_RUN") == "1"          # local test: no network, no push
DEFAULT_REPO = "machine-failure-early-warning"
MAIN_FILE = "app.py"
DEFAULT_APP_URL = "https://martinmichael2000006-ai-machine-failure-early-warnin-app-55x9tp.streamlit.app/"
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
    p = subprocess.run(cmd + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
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


def stored_tokens():
    """Yield GitHub tokens that are ALREADY saved on this computer (GitHub CLI or Git Credential Manager)."""
    if shutil.which("gh"):
        try:
            p = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            if p.returncode == 0 and p.stdout.strip():
                yield p.stdout.strip()
        except Exception:
            pass
    try:  # Git Credential Manager: if nothing is saved, it opens its own GitHub sign-in window (one time)
        p = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        for line in p.stdout.splitlines():
            if line.startswith("password="):
                yield line[len("password="):]
    except Exception:
        pass


def find_login():
    for t in stored_tokens():
        code, me = api("GET", "/user", t)
        if code == 200:
            say("Using the GitHub sign-in already saved on this computer.")
            return t, me
    say("No saved GitHub sign-in was found. One-time setup (1 minute):")
    say("  1) Open https://github.com/settings/tokens/new?scopes=repo&description=streamlit-deploy")
    say("  2) Click 'Generate token' at the bottom and copy the token")
    token = getpass.getpass("Paste it here (typing is hidden): ").strip()
    code, me = api("GET", "/user", token)
    if code != 200:
        say("GitHub did not accept this token."); finish(1)
    return token, me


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

    venv_py = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if venv_py.exists() and not os.environ.get("PUBLISH_REEXEC") and Path(sys.executable).resolve() != venv_py.resolve():
        say("Using the project's own Python environment (.venv), the one that trained the model...\n")
        os.environ["PUBLISH_REEXEC"] = "1"
        sys.exit(subprocess.run([str(venv_py), "-x", str(Path(__file__).resolve())]).returncode)
    try:  # the saved model must load with the scikit-learn version we are about to pin for Streamlit Cloud
        import joblib
        joblib.load(ROOT / "artifacts" / "model.joblib")
    except Exception as e:
        say(f"The saved model cannot be loaded with the scikit-learn installed here ({e.__class__.__name__}).")
        say("Run run.bat once (it retrains the model for this computer), then run publish.bat again.")
        finish(1)

    if DRY:
        login, uid, token, repo = "testuser", 1, "x", DEFAULT_REPO
    else:
        token, me = find_login()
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
    lines = [l for l in req.read_text(encoding="utf-8").splitlines() if l.strip() and not l.lower().startswith(("shap", "ydata"))]   # heavy, only used by the optional scripts, not by app.py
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
        say("The repository already holds older content - replacing it with the new version of this folder...")
        push = run(["push", "-u", "--force", "origin", "main"], auth_header=header, check=False)
        if push.returncode != 0:
            say("Upload failed:\n" + push.stderr.strip()); finish(1)

    repo_url = f"https://github.com/{login}/{repo}"
    deploy_url = f"https://share.streamlit.io/deploy?repository={login}/{repo}&branch=main&mainModule={MAIN_FILE}"
    say("\nUploaded!  GitHub repository: " + repo_url)
    say("\nIf your Streamlit app already exists, it redeploys by itself within a few minutes - nothing else to do.")
    say("If this is the FIRST time, the Streamlit Cloud deploy page opens now (already filled in):")
    say("  - Sign in with GitHub and allow access to the repository if it asks.")
    say("  - Click 'Deploy'. Wait a few minutes until the app opens.")
    if not existed:
        webbrowser.open(deploy_url)
    app_url = input("\nApp link (press Enter to keep the saved one): ").strip() or DEFAULT_APP_URL

    out = [f"GitHub repository: {repo_url}", f"Streamlit deploy page: {deploy_url}",
           f"Streamlit app: {app_url}"]
    (ROOT / "LINKS.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    say("\n=== YOUR LINKS (also saved in LINKS.txt) ===\n" + "\n".join(out))
    finish(0)


if __name__ == "__main__":
    main()
