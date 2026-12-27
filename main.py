"""IRIS Gemini voice assistant. Run: python main.py  (or run.bat on Windows, ./run.sh on Linux)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys

from dotenv import load_dotenv

from iris_gemini.config import PROJECT_ROOT, Settings


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="IRIS voice assistant powered by Gemini Live")
    p.add_argument("--list-devices", action="store_true", help="show microphones and speakers, then exit")
    p.add_argument("--no-echo-guard", action="store_true", help="keep the mic open while IRIS speaks (headset use)")
    p.add_argument("--verbose", action="store_true", help="show debug logs")
    return p.parse_args()


async def amain(settings: Settings) -> None:
    from iris_gemini.assistant import VoiceAssistant, start_keyboard_thread
    from iris_gemini.audio import Microphone, Speaker

    loop = asyncio.get_running_loop()
    speaker = Speaker(settings.output_device)
    mic = Microphone(loop, settings.input_device)
    assistant = VoiceAssistant(settings, speaker.buffer, mic.queue)

    # Ctrl+C: Windows has no add_signal_handler, so fall back to KeyboardInterrupt there.
    if sys.platform != "win32":
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, assistant.stop)

    start_keyboard_thread(loop, assistant.text_queue)
    speaker.start()
    mic.start()
    try:
        await assistant.run()
    finally:
        mic.close()
        speaker.close()


def main() -> int:
    # Malayalam, Hindi and other scripts must print on the Windows console too.
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("websockets", "httpx", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.list_devices:
        from iris_gemini.audio import list_devices

        print(list_devices())
        return 0

    settings = Settings.from_env()
    if args.no_echo_guard:
        settings.echo_guard = False
    if not settings.api_key:
        print("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.", file=sys.stderr)
        return 1
    if os.environ.get("GOOGLE_GEMINI_BASE_URL"):
        logging.info("Ignoring GOOGLE_GEMINI_BASE_URL; connecting to Gemini directly.")

    try:
        asyncio.run(amain(settings))
    except KeyboardInterrupt:
        pass
    print("Goodbye!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
