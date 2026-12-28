#!/bin/bash
set -e
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
if ! .venv/bin/python -c "import tkinter" 2>/dev/null; then
    echo "请安装带 Tk 的 Python 3.11 或更高版本，详见 README.md。"
    exit 1
fi
if ! .venv/bin/python -c "import numpy, scipy.optimize, PIL.ImageCms" 2>/dev/null; then
    .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python app.py
