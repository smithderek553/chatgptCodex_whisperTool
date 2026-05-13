import gc
import os
import re
import tempfile
import threading
import time
import winsound

import customtkinter as ctk
import numpy as np
import pyperclip
import sounddevice as sd
import torch
import whisper
from scipy.io.wavfile import write


SAMPLE_RATE = 16000
CHANNELS = 1
MODEL_NAME = "small.en"

START_PHRASE = "start whisper"
STOP_PHRASES = ["stop whisper", "unload whisper"]
PAUSE_PHRASE = "pause whisper"
UNPAUSE_PHRASE = "unpause whisper"
CLEAR_PHRASE = "clear whisper"
REPLACE_PHRASE = "replace whisper"
COPY_PHRASE = "copy whisper"

SILENCE_THRESHOLD = 0.01
SILENCE_SECONDS = 1.25
MAX_RECORD_SECONDS = 30
MESSAGE_COOLDOWN_SECONDS = 1.5
READY_QUIET_SECONDS = 1.5
BEEP_FREQUENCY = 880
BEEP_DURATION_MS = 150


class WhisperGui:
    def __init__(self, root):
        self.root = root
        self.root.title("Whisper Voice Dictation")
        self.root.geometry("920x620")
        self.root.minsize(760, 500)
        self.root.configure(fg_color="#111827")

        self.model = None
        self.started = False
        self.paused = False
        self.running = True

        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(root, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(24, 12))
        header.grid_columnconfigure(0, weight=1)

        title = ctk.CTkLabel(
            header,
            text="Whisper Dictation",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color="#F9FAFB",
        )
        title.grid(row=0, column=0, sticky="w")

        subtitle = ctk.CTkLabel(
            header,
            text="Voice capture workspace",
            font=ctk.CTkFont(size=14),
            text_color="#9CA3AF",
        )
        subtitle.grid(row=1, column=0, sticky="w", pady=(4, 0))

        controls = ctk.CTkFrame(header, fg_color="transparent")
        controls.grid(row=0, column=1, rowspan=2, sticky="e")

        self.copy_button = ctk.CTkButton(
            controls,
            text="Copy",
            width=112,
            height=38,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self.copy_to_clipboard,
        )
        self.copy_button.grid(row=0, column=0, padx=(0, 10))

        self.clear_button = ctk.CTkButton(
            controls,
            text="Clear",
            width=112,
            height=38,
            fg_color="#374151",
            hover_color="#4B5563",
            command=self.clear_text,
        )
        self.clear_button.grid(row=0, column=1)

        content = ctk.CTkFrame(root, fg_color="#0B1220", corner_radius=8)
        content.grid(row=1, column=0, sticky="nsew", padx=24, pady=(0, 18))
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(0, weight=1)

        self.textbox = ctk.CTkTextbox(
            content,
            wrap="word",
            border_width=1,
            border_color="#1F2937",
            fg_color="#111827",
            text_color="#E5E7EB",
            scrollbar_button_color="#374151",
            scrollbar_button_hover_color="#4B5563",
            font=ctk.CTkFont(size=16),
            corner_radius=8,
        )
        self.textbox.grid(row=0, column=0, sticky="nsew", padx=14, pady=14)

        footer = ctk.CTkFrame(root, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=24, pady=(0, 20))
        footer.grid_columnconfigure(0, weight=1)

        self.status = ctk.CTkLabel(
            footer,
            text=f"Loading Whisper {MODEL_NAME} model...",
            height=32,
            corner_radius=16,
            fg_color="#172033",
            text_color="#D1D5DB",
            font=ctk.CTkFont(size=13),
        )
        self.status.grid(row=0, column=0, sticky="w")

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        threading.Thread(target=self.load_and_listen, daemon=True).start()

    def set_status(self, message):
        self.root.after(0, lambda: self.status.configure(text=message))

    def append_textbox_text(self, text):
        updated = threading.Event()

        def update():
            existing_text = self.textbox.get("1.0", "end").strip()
            separator = "\n\n" if existing_text else ""

            self.textbox.insert("end", f"{separator}{text}")
            self.textbox.see("end")
            updated.set()

        self.root.after(0, update)
        updated.wait(timeout=2)

    def load_and_listen(self):
        self.model = whisper.load_model(MODEL_NAME)

        self.set_status(f'Whisper {MODEL_NAME} ready. Say "start whisper" to begin dictation.')

        while self.running:
            audio = self.record_until_silence()

            if audio is None:
                continue

            self.set_status("Transcribing...")
            text = self.transcribe_audio(audio)
            normalized = self.normalize_command_text(text)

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

            if self.handle_voice_command(normalized):
                self.wait_between_messages("Command handled. Pausing briefly...")
                continue

            if self.paused:
                self.set_status('Whisper paused. Say "unpause whisper" or "stop whisper".')
                continue

            self.append_textbox_text(text)
            self.wait_between_messages()
            self.set_status("Ready. Listening for the next message.")

    def handle_voice_command(self, normalized):
        if UNPAUSE_PHRASE in normalized:
            self.paused = False
            self.set_status("Whisper unpaused. Listening for dictation.")
            return True

        if PAUSE_PHRASE in normalized:
            self.paused = True
            self.set_status('Whisper paused. Say "unpause whisper" to resume.')
            return True

        if CLEAR_PHRASE in normalized:
            self.clear_text()
            return True

        if REPLACE_PHRASE in normalized:
            self.remove_last_textbox_entry()
            return True

        if COPY_PHRASE in normalized:
            self.copy_to_clipboard()
            return True

        return False

    def normalize_command_text(self, text):
        return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()

    def wait_between_messages(self, message="Text added. Pausing briefly before the next message..."):
        self.set_status(message)

        cooldown_ends_at = time.monotonic() + MESSAGE_COOLDOWN_SECONDS
        while self.running and time.monotonic() < cooldown_ends_at:
            time.sleep(0.1)

        if self.running:
            self.wait_for_quiet()
            self.play_ready_beep()

    def play_ready_beep(self):
        try:
            winsound.Beep(BEEP_FREQUENCY, BEEP_DURATION_MS)
        except RuntimeError as error:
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
        if threading.current_thread() is threading.main_thread():
            text = self.textbox.get("1.0", "end").strip()
            pyperclip.copy(text)
            self.set_status("Copied to clipboard.")
            return

        copied = threading.Event()

        def update():
            text = self.textbox.get("1.0", "end").strip()
            pyperclip.copy(text)
            copied.set()

        self.root.after(0, update)
        copied.wait(timeout=2)
        self.set_status("Copied to clipboard.")

    def clear_text(self):
        if threading.current_thread() is threading.main_thread():
            self.textbox.delete("1.0", "end")
            self.set_status("Text cleared.")
            return

        cleared = threading.Event()

        def update():
            self.textbox.delete("1.0", "end")
            cleared.set()

        self.root.after(0, update)
        cleared.wait(timeout=2)
        self.set_status("Text cleared.")

    def remove_last_textbox_entry(self):
        if threading.current_thread() is threading.main_thread():
            self.delete_last_textbox_entry()
            self.set_status("Last entry cleared.")
            return

        removed = threading.Event()

        def update():
            self.delete_last_textbox_entry()
            removed.set()

        self.root.after(0, update)
        removed.wait(timeout=2)
        self.set_status("Last entry cleared.")

    def delete_last_textbox_entry(self):
        text = self.textbox.get("1.0", "end").rstrip()
        last_newline_index = text.rfind("\n")
        remaining_text = text[:last_newline_index].rstrip() if last_newline_index != -1 else ""

        self.textbox.delete("1.0", "end")

        if remaining_text:
            self.textbox.insert("end", remaining_text)
            self.textbox.see("end")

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
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    root = ctk.CTk()
    app = WhisperGui(root)
    root.mainloop()
