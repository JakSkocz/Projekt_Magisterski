import subprocess

scripts = [
    "512->448->384->320->256->192->128->64-CV-N3.py",
    "512->448->384->320->256->192->128->64-CV-N5.py",
    "512->448->384->320->256->192->128->64-CV-N7.py",
    "512->448->384->320->256->192->128->64-CV-N9.py"
]

for script in scripts:
    print(f"Running {script}...")
    subprocess.run(["python3", script], check=True)
    print(f"Finished {script}\n")