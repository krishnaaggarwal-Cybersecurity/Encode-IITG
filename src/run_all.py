"""One command that reproduces the selected dataset's models, tests and app artifacts."""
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
    source = os.environ.get("SIR_DATA_SOURCE", "auto").lower()
    real_dir = os.path.join(os.path.dirname(HERE), "data_real")
    use_real = source == "real" or (source == "auto" and os.path.isdir(real_dir))
    scripts = []
    if use_real:
        needed = ("creators.csv", "posts.csv", "topics.json", "dataset_meta.json")
        missing = [name for name in needed if not os.path.isfile(os.path.join(real_dir, name))]
        if missing:
            raise SystemExit("real dataset is incomplete; missing: %s" % ", ".join(missing))
        print("Using data_real/; synthetic generator is disabled.", flush=True)
    elif source == "synthetic" or source == "auto":
        scripts.append("data_gen.py")
    else:
        raise SystemExit("SIR_DATA_SOURCE must be auto, real or synthetic")
    for s in scripts + ["train.py", "evaluate.py"]:
        run(s)
    print("\nAll results are in artifacts/results.json (also shown in the app's Test results tab).")
    print("Start the web app with:  python src/app.py")


if __name__ == "__main__":
    main()
