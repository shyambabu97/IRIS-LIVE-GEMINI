#!/usr/bin/env bash
# IRIS Gemini voice assistant - Linux launcher
set -e
cd "$(dirname "$0")"
if ! python3 -c "import ctypes.util,sys; sys.exit(0 if ctypes.util.find_library('portaudio') else 1)"; then
    echo "PortAudio is missing. Install it first, for example: sudo apt install libportaudio2"
    exit 1
fi
if [ ! -d .venv ]; then
    echo "Setting up for the first time..."
    python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env - add your GEMINI_API_KEY to it, then run this again."
    exit 1
fi
exec .venv/bin/python main.py "$@"
