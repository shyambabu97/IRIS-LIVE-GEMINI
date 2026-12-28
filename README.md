# IRIS Live Gemini

A voice assistant that listens through the microphone and answers out loud using the Gemini Live API. It is tuned to answer naturally, accurately and in a friendly way, and runs on **Windows and Linux**.

## What it does

- Streams your voice to Gemini Live and plays the spoken answer as it is generated (first audio in well under a second on `gemini-3.1-flash-live-preview`).
- Answers in the language you speak (Malayalam, Hindi, Tamil, Kannada, English and 70+ more) and switches when you switch.
- Sounds like an enthusiastic, friendly person: short, lively, conversational answers, no robotic lists.
- Uses Google Search for anything current (news, dates, prices, sports) so answers stay accurate, and says so when it is not sure.
- Stops talking when you interrupt (headset mode), or ignores its own voice on robot speakers (echo guard, on by default).
- Keeps the conversation going across dropped connections and long sessions (session resumption and context compression).
- Saves money: a local speech detector sends the mic to Gemini only while someone is talking, because Gemini bills every second of audio it receives, even silence.
- Prints and logs the conversation to `logs/conversation-YYYYMMDD.log`.
- You can also type a question in the console and press Enter.

## Setup

You need Python 3.11 or newer and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

### Windows

1. Double-click `run.bat`. The first run creates a virtual environment, installs everything, and opens `.env` in Notepad.
2. Paste your key after `GEMINI_API_KEY=`, save, and run `run.bat` again.

### Linux

```bash
sudo apt install libportaudio2        # audio library (Fedora: sudo dnf install portaudio)
./run.sh                              # first run creates .env
nano .env                             # add GEMINI_API_KEY
./run.sh
```

### Manual (either OS)

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
cp .env.example .env                          # then add your key
python main.py
```

## Options

All settings live in `.env` (see `.env.example`):

| Setting | Default | What it does |
| --- | --- | --- |
| `GEMINI_MODEL` | `gemini-3.1-flash-live-preview` | Live model to use |
| `GEMINI_VOICE` | `Zephyr` | One of the Gemini preset voices (Puck, Laomedeia, Fenrir, Achird, Sulafat, Kore...) |
| `GEMINI_LANGUAGE` | empty (auto) | Empty: reply in the language you speak. Set `ml-IN`, `hi-IN`, `kn-IN`... to force one language |
| `GEMINI_THINKING_LEVEL` | `minimal` | `minimal` is fastest; `low`, `medium`, `high` think longer |
| `GEMINI_GOOGLE_SEARCH` | `true` | Look up current facts on Google |
| `ECHO_GUARD` | `true` | Mute the mic while IRIS speaks (robot speakers). Set `false` with a headset to allow interrupting |
| `MIC_GATE` | `true` | Only send the mic while someone speaks, so you don't pay for silence |
| `MIC_GATE_LEVEL` | `0.02` | How loud speech must be to open the mic. Tune with `--mic-test` |
| `INPUT_DEVICE` / `OUTPUT_DEVICE` | system default | Mic and speaker by name or number |
| `SYSTEM_PROMPT_FILE` | `prompts/system_prompt.txt` | The assistant's personality and rules |

Command line:

```bash
python main.py --list-devices     # show mic and speaker numbers
python main.py --mic-test         # live loudness bar, to set MIC_GATE_LEVEL
python main.py --no-mic-gate      # stream the mic all the time (costs more)
python main.py --no-echo-guard    # headset mode, allows barge-in
python main.py --verbose          # debug logs
```

To change how IRIS talks, edit `prompts/system_prompt.txt`.

**Note:** if `GOOGLE_GEMINI_BASE_URL` is set on the PC for other IRIS apps, this app ignores it and connects to Gemini directly, because Live connections do not work through that proxy.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests use a fake Live session, so they need no API key or sound card.
