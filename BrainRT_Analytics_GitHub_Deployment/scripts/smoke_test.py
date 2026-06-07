from pathlib import Path

app = Path("app.py")
assert app.exists(), "app.py not found"

code = app.read_text(encoding="utf-8")
compile(code, "app.py", "exec")

print("Smoke test passed: app.py compiles.")
