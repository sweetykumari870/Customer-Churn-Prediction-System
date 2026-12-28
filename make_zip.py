
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
output = root.parent / "customer_churn_project_review.zip"

excluded = {
    ".venv", ".venv-1", ".git",
    "__pycache__", ".pytest_cache",
    ".ipynb_checkpoints", "node_modules"
}

with ZipFile(output, "w", ZIP_DEFLATED) as z:
    for file in root.rglob("*"):
        relative = file.relative_to(root)

        if not file.is_file():
            continue

        if any(part in excluded for part in relative.parts):
            continue

        if file.name == ".env" or file.suffix in {".pyc", ".log"}:
            continue

        z.write(file, Path(root.name) / relative)

print("ZIP created successfully:", output)
