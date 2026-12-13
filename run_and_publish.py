import os
import shutil
import subprocess
import sys
import datetime as dt

WORK_DIR = r"C:\mbad"
SCRIPT_NAME = r"mbad_dashboard.py"
DEST_SUBFOLDER = r"mbad"
SITE_ROOT = r"C:\market-site"

os.chdir(WORK_DIR)

res = subprocess.run([sys.executable, SCRIPT_NAME])
if res.returncode != 0:
    sys.exit(res.returncode)

html_files = [f for f in os.listdir(WORK_DIR) if f.endswith(".html")]
if not html_files:
    print("No HTML file found after script execution.")
    sys.exit(1)

latest_html = max(html_files, key=lambda f: os.path.getmtime(f))
dest_path = os.path.join(SITE_ROOT, DEST_SUBFOLDER, "index.html")
shutil.copyfile(os.path.join(WORK_DIR, latest_html), dest_path)

os.chdir(SITE_ROOT)
subprocess.run(["git", "add", f"{DEST_SUBFOLDER}/index.html"], check=True)
diff = subprocess.run(["git", "diff", "--cached", "--quiet"])
if diff.returncode != 0:
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    subprocess.run(["git", "commit", "-m", f"Update {DEST_SUBFOLDER} ({ts})"], check=True)
    subprocess.run(["git", "pull", "--rebase", "origin", "main"], check=True)
    subprocess.run(["git", "push", "origin", "main"], check=True)
    print(f"[{ts}] Published {DEST_SUBFOLDER}/index.html to GitHub Pages.")
else:
    print(f"No HTML changes for {DEST_SUBFOLDER}; skipped push.")
