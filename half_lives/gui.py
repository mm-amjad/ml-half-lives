"""Desktop app: enter Z, N and Q, get a predicted half-life.

    python -m half_lives.gui
"""

import math
import tkinter as tk
from pathlib import Path

from .predictor import format_half_life, outside_training_range, predict

ASSETS = Path(__file__).resolve().parent / "assets"


class MessageWindow(tk.Toplevel):

    def __init__(self, master, title, message):
        super().__init__(master)
        self.title(title)
        self.minsize(300, 50)
        tk.Label(self, text=message, padx=16, pady=10).pack()


class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("α-Predictor")
        self.geometry("502x526")
        self.resizable(False, False)

        # keep references to the images, or tkinter drops them
        self.background = tk.PhotoImage(master=self, file=ASSETS / "background.png")
        self.text_box = tk.PhotoImage(master=self, file=ASSETS / "text_box.png")
        self.button_image = tk.PhotoImage(master=self, file=ASSETS / "predict_button.png")

        self.canvas = tk.Canvas(self, width=502, height=526, bd=0, highlightthickness=0)
        self.canvas.place(x=0, y=0)
        self.canvas.create_image(251, 268, image=self.background)
        self.canvas.create_text(226, 331, text="in MeV", anchor="w", font=("Helvetica", -14))

        self.entry_Z = self.add_entry(124)
        self.entry_N = self.add_entry(234)
        self.entry_Q = self.add_entry(346)

        self.button = tk.Button(self, image=self.button_image, borderwidth=0,
                                highlightthickness=0, relief="flat", command=self.on_predict)
        self.button.place(x=199, y=426, width=106, height=34)
        self.bind("<Return>", lambda event: self.on_predict())

    def add_entry(self, y):
        self.canvas.create_image(247, y + 29.5, image=self.text_box)
        entry = tk.Entry(self, bd=0, bg="#c4c4c4", fg="#000000", highlightthickness=0)
        entry.place(x=94, y=y, width=306, height=57)
        return entry

    def read(self, entry, convert, message):
        """Return the positive number in an entry box, or show an error."""
        try:
            value = convert(entry.get())
            if not (math.isfinite(value) and value > 0):
                raise ValueError
            return value
        except ValueError:
            entry.delete(0, tk.END)
            MessageWindow(self, "Error", message)
            return None

    def on_predict(self):
        Z = self.read(self.entry_Z, int, "Please enter a whole number of protons")
        if Z is None:
            return
        N = self.read(self.entry_N, int, "Please enter a whole number of neutrons")
        if N is None:
            return
        Q = self.read(self.entry_Q, float, "Please enter the release energy in MeV")
        if Q is None:
            return

        log_half_life = predict(Z, N, Q)
        lines = [f"Half-life: {format_half_life(log_half_life)}",
                 f"Base 10 logarithm: {log_half_life:.2f}"]
        warnings = outside_training_range(Z, N, Q)
        if warnings:
            lines += ["", "Unreliable: outside the training data", *warnings]
        MessageWindow(self, "Prediction", "\n".join(lines))


if __name__ == "__main__":
    App().mainloop()
