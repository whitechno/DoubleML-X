Experiments with DoubleML library
=================================

Setup Python environment with `uv`
----------------------------------

Assumes that you have some version of Python3 installed (the more recent the
better, but it doesn't matter much). We use Python 3.14 here.

**Install `uv`:**
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Create virtual environment:**
```
uv venv --python 3.14
```

**Activate it:**
```
source .venv/bin/activate
```

**Install DoubleML, Jupyter and other packages:**
```
uv pip install DoubleML # 0.11.2
uv pip install jupyter # 1.1.1
```

**Run Python:**
```
python 01-first-example/dml_ex_1.py
```

**Start Jupyter:**
```
jupyter lab
```
Open and run any notebook.

Optional: `Ruff` and `ty`
-------------------------

### `Ruff` is Python linter and formatter

**Install:**
```
# as a global standalone tool
uv tool install ruff@latest

# only in your virtual environment
uv pip install ruff
```

**Run linter:**
```
ruff check --verbose .
```

**Run formatter:**
```
ruff format --verbose .
```

**See `ruff.toml` for Ruff configuration.**

### `ty` is Python type checker

**Install:**
```
# as a global standalone tool
uv tool install ty@latest

# only in your virtual environment
uv pip install ty
```

**Run type checker:**
```
ty check -vv .
```

**See `ty.toml` for `ty` configuration.**

