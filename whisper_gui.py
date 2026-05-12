import gc
import os
import tempfile
import threading
import time
import tkinter as tk
from tkinter import scrolledtext

import numpy as np
import pyperclip
import sounddevice as sd
import torch
import whisper
from scipy.io.wavfile import write


SAMPLE_RATE = 16000
CHANNELS = 1
MODEL_NAME = "base"

START_PHRASE = "start whisper"
STOP_PHRASES = ["stop whisper", "unload whisper"]

SILENCE_THRESHOLD = 0.01
SILENCE_SECONDS = 1.25
MAX_RECORD_SECONDS = 30
MESSAGE_COOLDOWN_SECONDS = 1.5
READY_QUIET_SECONDS = 0.75
BEEP_FREQUENCY = 880
BEEP_DURATION_MS = 150
BEEP_VOLUME = 0.35


class WhisperGui:
    def __init__(self, root):
        self.root = root
        self.root.title("Whisper Voice Dictation")

        self.model = None
        self.started = False
        self.running = True

        self.status = tk.Label(root, text="Loading Whisper base model...")
        self.status.pack(padx=10, pady=5)

        self.textbox = scrolledtext.ScrolledText(root, width=90, height=20, wrap=tk.WORD)
        self.textbox.pack(padx=10, pady=10)

        self.copy_button = tk.Button(root, text="Copy to Clipboard", command=self.copy_to_clipboard)
        self.copy_button.pack(padx=10, pady=5)

        self.clear_button = tk.Button(root, text="Clear Text", command=self.clear_text)
        self.clear_button.pack(padx=10, pady=5)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        threading.Thread(target=self.load_and_listen, daemon=True).start()

    def set_status(self, message):
        self.root.after(0, lambda: self.status.config(text=message))

    def append_textbox_text(self, text):
        updated = threading.Event()

        def update():
            existing_text = self.textbox.get("1.0", tk.END).strip()
            separator = "\n\n" if existing_text else ""

            self.textbox.insert(tk.END, f"{separator}{text}")
            self.textbox.see(tk.END)
            updated.set()

        self.root.after(0, update)
        updated.wait(timeout=2)

    def load_and_listen(self):
        self.model = whisper.load_model(MODEL_NAME)

        self.set_status('Say "start whisper" to begin dictation.')

        while self.running:
            audio = self.record_until_silence()

            if audio is None:
                continue

            self.set_status("Transcribing...")
            text = self.transcribe_audio(audio)
            normalized = text.lower()

            print(f"You said: {text}")

            if not self.started:
                if START_PHRASE in normalized:
                    self.started = True
                    self.set_status('Dictation started. Say "stop whisper" or "unload whisper" to exit.')
                else:
                    self.set_status('Waiting for "start whisper"...')
                continue

            if any(phrase in normalized for phrase in STOP_PHRASES):
                self.set_status("Stop phrase detected. Unloading model and closing...")
                self.running = False
                self.cleanup_model()
                self.root.after(500, self.root.destroy)
                break

            self.append_textbox_text(text)
            self.wait_between_messages()
            self.set_status("Ready. Listening for the next message.")

    def wait_between_messages(self):
        self.set_status("Text added. Pausing briefly before the next message...")

        cooldown_ends_at = time.monotonic() + MESSAGE_COOLDOWN_SECONDS
        while self.running and time.monotonic() < cooldown_ends_at:
            time.sleep(0.1)

        if self.running:
            self.play_ready_beep()
            self.wait_for_quiet()

    def play_ready_beep(self):
        try:
            duration_seconds = BEEP_DURATION_MS / 1000
            sample_count = int(SAMPLE_RATE * duration_seconds)
            timeline = np.linspace(0, duration_seconds, sample_count, False)
            tone = np.sin(BEEP_FREQUENCY * timeline * 2 * np.pi)
            fade_samples = min(int(SAMPLE_RATE * 0.01), sample_count // 2)

            if fade_samples:
                fade = np.linspace(0, 1, fade_samples)
                tone[:fade_samples] *= fade
                tone[-fade_samples:] *= fade[::-1]

            sd.play((tone * BEEP_VOLUME).astype(np.float32), SAMPLE_RATE)
            sd.wait()
        except sd.PortAudioError as error:
            print(f"Could not play ready beep: {error}")

    def wait_for_quiet(self):
        self.set_status("Waiting for quiet before listening again...")

        chunk_duration = 0.25
        chunk_samples = int(SAMPLE_RATE * chunk_duration)
        quiet_chunks_needed = int(READY_QUIET_SECONDS / chunk_duration)
        quiet_chunks = 0

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32"
        ) as stream:
            while self.running and quiet_chunks < quiet_chunks_needed:
                chunk, _ = stream.read(chunk_samples)
                volume = np.sqrt(np.mean(chunk ** 2))

                if volume <= SILENCE_THRESHOLD:
                    quiet_chunks += 1
                else:
                    quiet_chunks = 0

    def record_until_silence(self):
        self.set_status("Listening...")

        audio_chunks = []
        silent_chunks = 0

        chunk_duration = 0.25
        chunk_samples = int(SAMPLE_RATE * chunk_duration)

        silence_chunks_needed = int(SILENCE_SECONDS / chunk_duration)
        max_chunks = int(MAX_RECORD_SECONDS / chunk_duration)

        speech_started = False

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32"
        ) as stream:
            for _ in range(max_chunks):
                if not self.running:
                    return None

                chunk, _ = stream.read(chunk_samples)
                volume = np.sqrt(np.mean(chunk ** 2))

                if volume > SILENCE_THRESHOLD:
                    speech_started = True
                    silent_chunks = 0
                    audio_chunks.append(chunk.copy())

                elif speech_started:
                    silent_chunks += 1
                    audio_chunks.append(chunk.copy())

                    if silent_chunks >= silence_chunks_needed:
                        break

        if not audio_chunks:
            return None

        return np.concatenate(audio_chunks, axis=0)

    def transcribe_audio(self, audio):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            write(temp_file.name, SAMPLE_RATE, audio)
            temp_file_path = temp_file.name

            result = self.model.transcribe(
                temp_file_path,
                fp16=torch.cuda.is_available()
            )

        os.remove(temp_file_path)

        return result["text"].strip()

    def copy_to_clipboard(self):
        text = self.textbox.get("1.0", tk.END).strip()
        pyperclip.copy(text)
        self.set_status("Copied to clipboard.")

    def clear_text(self):
        self.textbox.delete("1.0", tk.END)
        self.set_status("Text cleared.")

    def cleanup_model(self):
        if self.model is not None:
            del self.model
            self.model = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def on_close(self):
        self.running = False
        self.cleanup_model()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = WhisperGui(root)
    root.mainloop()
