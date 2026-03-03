# ---------------------------
# Imports
# ---------------------------
from pathlib import Path
import shutil

# ---------------------------
# Maps, templates, and data
# ---------------------------
SOURCE_DIR = Path.cwd() / "data_ranking" / "results"
TARGET_DIR = Path.cwd() / "data_false_mark" / "results"

STARTING_SNIPPET = "ResultsA"
C_SNIPPETS = ("_c3_", "_c6_", "_c9_")
NEW_STARTING_SNIPPET = "ResultsF"



# ---------------------------
# Main
# ---------------------------
for file in SOURCE_DIR.iterdir():
    if not file.is_file():
        continue
    filename = file.name
    if not filename.startswith(STARTING_SNIPPET):
        continue
    if not any(c in filename for c in C_SNIPPETS):
        continue
    print (f"Transferring {filename}")
    new_name = NEW_STARTING_SNIPPET + filename[len(STARTING_SNIPPET):]
    target_path = TARGET_DIR / new_name
    if target_path.exists():
        print(f"Skipping (already exists): {new_name}")
        continue
    shutil.copy(file, target_path)
    