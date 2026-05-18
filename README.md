# Whisper Voice Dictation

Whisper Voice Dictation is a small desktop dictation app that records speech from your microphone, transcribes it with OpenAI Whisper, and places the resulting text in an editable on-screen workspace.

The app is designed for hands-free use. After the Whisper model loads, say `start whisper` to begin dictation. Spoken control phrases let you pause, resume, clear, replace the last entry, copy the text, or shut the app down.

## Features

- Desktop GUI built with CustomTkinter
- Local speech transcription with the Whisper `small.en` model
- Microphone recording that stops automatically after silence
- Voice command support for common editing actions
- Clipboard copy support
- Ready beep between dictation messages
- GPU acceleration when PyTorch detects CUDA

## Voice Commands

Say these phrases clearly as standalone commands.

| Command | What it does |
| --- | --- |
| `start whisper` | Starts dictation after the model has loaded. Until this is heard, other speech is ignored. |
| `pause whisper` | Pauses dictation. Commands are still recognized while paused. |
| `unpause whisper` | Resumes dictation after pausing. |
| `clear whisper` | Clears all text from the workspace. |
| `replace whisper` | Removes the most recent dictated entry. |
| `copy whisper` | Copies the current workspace text to the clipboard. |
| `stop whisper` | Unloads the Whisper model and closes the app. |
| `unload whisper` | Same as `stop whisper`; unloads the model and closes the app. |

Dictated messages are separated by blank lines. The app briefly pauses after each message, waits for a quiet room, then plays a short beep when it is ready to listen again.

## Requirements

This project currently targets Windows. The code uses `winsound` for the ready beep, which is part of the Python standard library on Windows only.

You need:

- Windows 10 or newer
- Python 3.10 or newer
- A working microphone
- Whisper's system dependencies, as documented in the [Whisper GitHub repository](https://github.com/openai/whisper)
- Internet access the first time Whisper downloads the `small.en` model

Python libraries are listed in [requirements.txt](requirements.txt):

- `customtkinter`
- `numpy`
- `openai-whisper`
- `pyperclip`
- `scipy`
- `sounddevice`
- `torch`

## Installation

1. Clone or download this repository.

2. Open PowerShell in the project folder.

   ```powershell
   cd C:\path\to\chatgptCodex_whisperTool
   ```

3. Create and activate a virtual environment.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation scripts, run:

   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```

   Then activate the virtual environment again.

4. Upgrade `pip`.

   ```powershell
   python -m pip install --upgrade pip
   ```

5. Install the Python dependencies.

   ```powershell
   pip install -r requirements.txt
   ```

6. Follow the official [Whisper installation guide](https://github.com/openai/whisper) for Whisper-specific dependencies, including FFmpeg setup.

## Running the App

From the project folder with the virtual environment activated:

```powershell
python whisper_gui.py
```

The first launch may take longer because Whisper downloads the `small.en` model. After the status line says the model is ready, say:

```text
start whisper
```

Then speak normally. Stop speaking for a moment to let the app finish the current recording and transcribe it.

## Notes and Troubleshooting

- If transcription fails with a Whisper dependency error, check the official [Whisper GitHub repository](https://github.com/openai/whisper) and confirm those dependencies are installed in the same environment where you run the app.
- If no audio is captured, check your Windows microphone permissions and default input device.
- If the app is slow, it is probably running Whisper on CPU. Installing a CUDA-enabled PyTorch build can improve performance on supported NVIDIA GPUs.
- If clipboard copy does not work, confirm `pyperclip` installed successfully in the active virtual environment.
- Background noise can cause recording to continue longer than expected. Move closer to the microphone or use a quieter room.

## Project Files

- [whisper_gui.py](whisper_gui.py): Main GUI, recording, transcription, and voice command logic.
- [requirements.txt](requirements.txt): Python package dependencies.
