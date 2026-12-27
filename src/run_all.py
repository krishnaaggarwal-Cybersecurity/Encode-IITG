"""One command that reproduces the main results: data -> models -> tests -> app artifacts."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(script):
    print("\n== %s ==" % script, flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE)
    if r.returncode != 0:
        raise SystemExit("step failed: %s (exit %d)" % (script, r.returncode))
    print("-- %s done in %.1fs" % (script, time.time() - t), flush=True)


def main():
    for s in ("data_gen.py", "train.py", "evaluate.py"):
        run(s)
    print("\nAll results are in artifacts/results.json (also shown in the app's Test results tab).")
    print("Start the web app with:  python src/app.py")


if __name__ == "__main__":
    main()
