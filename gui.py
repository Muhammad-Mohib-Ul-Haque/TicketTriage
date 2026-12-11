"""TicketTriage — optional graphical interface (Tkinter). Run it with:  python gui.py

This is an OPTIONAL extra beyond the project proposal, which specifies a console
application (main.py). The GUI adds no new logic: it calls exactly the same
functions and classes as main.py (load_dataset, train_and_compare, TicketManager,
ProductAPIClient, make_charts). Only the way results are shown is different.

Tkinter is part of the Python standard library, so no extra package is needed.
"""

import io
import contextlib
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from analytics import load_dataset, make_charts, show_analysis
from api_client import ProductAPIClient
from exceptions import TicketTriageError
from manager import TicketManager
from models import RANDOM_SEED, train_and_compare

PROJECT_DIR = Path(__file__).parent
DEFAULT_BATCH_FILE = PROJECT_DIR / "data" / "sample_batch.csv"

# Colours used across the window (dark blue header, light page).
HEADER_BG = "#1F3A68"
PAGE_BG = "#F4F6FA"
REVIEW_COLOUR = "#B54708"   # orange-brown for "needs human review"
OK_COLOUR = "#1E7B3A"       # green for "routed to a team"

# A few ready-made messages so a demo can start with one click.
EXAMPLES = [
    "I forgot my password and cannot log in",
    "Where is my parcel? It was due on Monday",
    "I want a refund for the damaged shoes I returned",
    "Can I pay using PayPal?",
    "What is the weather like in Karachi today?",
]


class TicketTriageApp:
    """The main window: a header, six tabs (one per menu option) and a status bar."""

    def __init__(self, root):
        self.root = root
        self.root.title("TicketTriage — AI Customer Support Ticket Classifier")
        self.root.geometry("1060x760")
        self.root.minsize(900, 640)
        self.root.configure(bg=PAGE_BG)

        # These are filled in by load_and_train() once the models are ready.
        self.df = None
        self.info = None
        self.best_model = None
        self.results = None
        self.split_info = None
        self.manager = None
        self.api_client = ProductAPIClient()
        self.last_prediction = None
        self.batch_predictions = []
        self.chart_images = []   # Tkinter forgets images that no variable keeps, so we keep them here

        self.action_buttons = []  # buttons that stay disabled until training is finished

        self.setup_styles()
        self.build_header()
        self.build_tabs()
        self.build_status_bar()

        # Show the window first, then train (training takes a few seconds on the full dataset).
        self.set_status("Loading data and training both models... please wait.")
        self.root.after(200, lambda: self.run_safely(self.load_and_train))

    # ------------------------------------------------------------------ setup

    def setup_styles(self):
        """Colours and fonts for the ttk widgets."""
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=PAGE_BG)
        style.configure("TNotebook.Tab", padding=(14, 6), font=("Segoe UI", 10))
        style.configure("TFrame", background=PAGE_BG)
        style.configure("TLabel", background=PAGE_BG, font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 12, "bold"))
        style.configure("Big.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 5))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=24)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))
        # Confidence bar: green when the ticket is routed, orange when it needs review.
        style.configure("Ok.Horizontal.TProgressbar", background=OK_COLOUR, troughcolor="#E6E9EF")
        style.configure("Review.Horizontal.TProgressbar", background=REVIEW_COLOUR, troughcolor="#E6E9EF")

    def build_header(self):
        """Dark bar at the top with the app name and the data/model in use."""
        header = tk.Frame(self.root, bg=HEADER_BG, padx=16, pady=10)
        header.pack(fill="x")
        tk.Label(header, text="TicketTriage", bg=HEADER_BG, fg="white",
                 font=("Segoe UI", 18, "bold")).pack(side="left")
        tk.Label(header, text="  AI Customer Support Ticket Classifier", bg=HEADER_BG,
                 fg="#C9D4EA", font=("Segoe UI", 11)).pack(side="left", pady=(6, 0))
        self.header_info = tk.Label(header, text="", bg=HEADER_BG, fg="white", font=("Segoe UI", 9))
        self.header_info.pack(side="right")

    def build_tabs(self):
        """One tab for each option of the console menu."""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)
        self.build_classify_tab()
        self.build_batch_tab()
        self.build_history_tab()
        self.build_analytics_tab()
        self.build_product_tab()
        self.build_models_tab()

    def build_status_bar(self):
        self.status = tk.Label(self.root, text="", anchor="w", bg="#E3E8F2", fg="#333333",
                               padx=10, pady=4, font=("Segoe UI", 9))
        self.status.pack(fill="x", side="bottom")
        tk.Label(self.root, text="Suggestions only: a human agent makes the final decision.",
                 bg=PAGE_BG, fg="#666666", font=("Segoe UI", 8)).pack(side="bottom")

    def add_action_button(self, parent, text, command, style="TButton"):
        """Create a button that is disabled until the models are trained."""
        button = ttk.Button(parent, text=text, style=style,
                            command=lambda: self.run_safely(command), state="disabled")
        self.action_buttons.append(button)
        return button

    def make_table(self, parent, columns, widths, height=12, stretch=True):
        """A Treeview table with a vertical scrollbar. Returns the table.

        stretch=True lets the table grow with the window; False keeps it at `height` rows.
        """
        frame = ttk.Frame(parent)
        if stretch:
            frame.pack(fill="both", expand=True, pady=(8, 0))
        else:
            frame.pack(fill="x", pady=(8, 0))
        table = ttk.Treeview(frame, columns=columns, show="headings", height=height)
        for column, width in zip(columns, widths):
            table.heading(column, text=column)
            table.column(column, width=width, anchor="w")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scrollbar.set)
        table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        # Highlight rows that need a human, like the "!" warning in the console.
        table.tag_configure("review", foreground=REVIEW_COLOUR)
        return table

    # ------------------------------------------------------------------ tabs

    def build_classify_tab(self):
        """Tab 1: type a message and classify it."""
        tab = ttk.Frame(self.notebook, padding=16)
        self.notebook.add(tab, text="  Classify ticket  ")

        ttk.Label(tab, text="Customer message", style="Title.TLabel").pack(anchor="w")
        self.message_box = tk.Text(tab, height=5, wrap="word", font=("Segoe UI", 11),
                                   relief="solid", borderwidth=1, padx=8, pady=6)
        self.message_box.pack(fill="x", pady=(4, 8))
        # Ctrl+Enter classifies, as a keyboard shortcut.
        self.message_box.bind("<Control-Return>",
                              lambda event: self.run_safely(self.classify_message) or "break")

        row = ttk.Frame(tab)
        row.pack(fill="x")
        self.add_action_button(row, "Classify", self.classify_message, "Accent.TButton").pack(side="left")
        ttk.Button(row, text="Clear", command=lambda: self.message_box.delete("1.0", "end")).pack(side="left", padx=6)
        ttk.Label(row, text="   Try an example:").pack(side="left")
        self.example_choice = ttk.Combobox(row, values=EXAMPLES, width=48, state="readonly")
        self.example_choice.pack(side="left", padx=6)
        self.example_choice.bind("<<ComboboxSelected>>", self.use_example)

        # Result card.
        card = tk.Frame(tab, bg="white", highlightbackground="#C6CFE2", highlightthickness=1,
                        padx=18, pady=14)
        card.pack(fill="x", pady=16)
        tk.Label(card, text="Predicted category", bg="white", fg="#666666",
                 font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w")
        self.result_category = tk.Label(card, text="—", bg="white", font=("Segoe UI", 22, "bold"))
        self.result_category.grid(row=1, column=0, sticky="w")

        tk.Label(card, text="Confidence", bg="white", fg="#666666",
                 font=("Segoe UI", 9)).grid(row=0, column=1, sticky="w", padx=(40, 0))
        self.confidence_bar = ttk.Progressbar(card, length=260, maximum=100,
                                              style="Ok.Horizontal.TProgressbar")
        self.confidence_bar.grid(row=1, column=1, sticky="w", padx=(40, 0))
        self.confidence_text = tk.Label(card, text="", bg="white", font=("Segoe UI", 11))
        self.confidence_text.grid(row=1, column=2, sticky="w", padx=8)

        tk.Label(card, text="Route to", bg="white", fg="#666666",
                 font=("Segoe UI", 9)).grid(row=2, column=0, sticky="w", pady=(14, 0))
        self.result_team = tk.Label(card, text="—", bg="white", font=("Segoe UI", 13, "bold"))
        self.result_team.grid(row=3, column=0, columnspan=3, sticky="w")
        self.result_note = tk.Label(card, text="", bg="white", fg=REVIEW_COLOUR,
                                    font=("Segoe UI", 10), justify="left")
        self.result_note.grid(row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))

        self.save_button = ttk.Button(tab, text="Save to history", state="disabled",
                                      command=lambda: self.run_safely(self.save_prediction))
        self.save_button.pack(anchor="w")

    def build_batch_tab(self):
        """Tab 2: classify every row of a CSV file."""
        tab = ttk.Frame(self.notebook, padding=16)
        self.notebook.add(tab, text="  Batch CSV  ")

        ttk.Label(tab, text="CSV file (needs a 'message' column)", style="Title.TLabel").pack(anchor="w")
        row = ttk.Frame(tab)
        row.pack(fill="x", pady=(4, 0))
        self.csv_path = tk.StringVar(value=str(DEFAULT_BATCH_FILE))
        # Buttons are packed on the right first, so the entry takes whatever width is left.
        self.add_action_button(row, "Classify file", self.run_batch, "Accent.TButton").pack(side="right")
        ttk.Button(row, text="Browse...", command=self.choose_csv).pack(side="right", padx=6)
        ttk.Entry(row, textvariable=self.csv_path).pack(side="left", fill="x", expand=True)

        self.batch_summary = ttk.Label(tab, text="", justify="left")
        self.batch_summary.pack(anchor="w", pady=(10, 0))
        self.batch_table = self.make_table(tab, ("#", "Message", "Category", "Confidence", "Team"),
                                           (40, 430, 90, 90, 220))
        self.batch_history_button = ttk.Button(tab, text="Add these to history", state="disabled",
                                               command=lambda: self.run_safely(self.save_batch_to_history))
        self.batch_history_button.pack(anchor="w", pady=(8, 0))

    def build_history_tab(self):
        """Tab 3: saved predictions from outputs/history.json."""
        tab = ttk.Frame(self.notebook, padding=16)
        self.notebook.add(tab, text="  History  ")
        row = ttk.Frame(tab)
        row.pack(fill="x")
        self.add_action_button(row, "Refresh", self.refresh_history).pack(side="left")
        self.history_summary = ttk.Label(row, text="")
        self.history_summary.pack(side="left", padx=12)
        self.history_table = self.make_table(tab, ("Time", "Message", "Category", "Confidence", "Team"),
                                             (140, 400, 90, 90, 200), height=18)

    def build_analytics_tab(self):
        """Tab 4: Pandas/NumPy summary text and the three charts."""
        tab = ttk.Frame(self.notebook, padding=16)
        self.notebook.add(tab, text="  Analytics & charts  ")
        self.add_action_button(tab, "Run analysis and create charts", self.run_analytics,
                               "Accent.TButton").pack(anchor="w")

        # A second, smaller notebook inside this tab: summary + one tab per chart.
        self.analytics_notebook = ttk.Notebook(tab)
        self.analytics_notebook.pack(fill="both", expand=True, pady=(10, 0))
        self.analysis_text = ScrolledText(self.analytics_notebook, font=("Consolas", 9), wrap="none")
        self.analytics_notebook.add(self.analysis_text, text="Summary")
        self.chart_labels = []
        for name in ["Tickets per category", "Ticket length", "Model scores"]:
            label = ttk.Label(self.analytics_notebook, anchor="center", background="white")
            self.analytics_notebook.add(label, text=name)
            self.chart_labels.append(label)

    def build_product_tab(self):
        """Tab 5: DummyJSON product lookup with offline fallback."""
        tab = ttk.Frame(self.notebook, padding=16)
        self.notebook.add(tab, text="  Product lookup  ")
        self.add_action_button(tab, "Look up product 1 (DummyJSON)", self.lookup_product,
                               "Accent.TButton").pack(anchor="w")
        self.product_source = ttk.Label(tab, text="", style="Title.TLabel")
        self.product_source.pack(anchor="w", pady=(12, 4))
        self.product_table = self.make_table(tab, ("Field", "Value"), (200, 600), height=10, stretch=False)

    def build_models_tab(self):
        """Tab 6: test scores of both models and which one was selected."""
        tab = ttk.Frame(self.notebook, padding=16)
        self.notebook.add(tab, text="  Model comparison  ")
        self.split_label = ttk.Label(tab, text="")
        self.split_label.pack(anchor="w")
        self.models_table = self.make_table(tab, ("Model", "Accuracy", "Macro-F1", "Selected"),
                                            (260, 120, 120, 120), height=2, stretch=False)
        self.models_reason = ttk.Label(tab, text="", wraplength=900, justify="left")
        self.models_reason.pack(anchor="w", pady=(12, 0))

    # ------------------------------------------------------------------ actions

    def run_safely(self, action):
        """Run a button action and show errors in a pop-up instead of crashing."""
        try:
            action()
        except TicketTriageError as error:
            self.set_status(f"Error: {error}")
            messagebox.showerror("TicketTriage", str(error))
        except Exception as error:   # anything unexpected: report it, keep the window open
            self.set_status(f"Unexpected error: {error}")
            messagebox.showerror("Unexpected error", f"{type(error).__name__}: {error}")

    def set_status(self, text):
        self.status.config(text=text)
        self.root.update_idletasks()   # redraw now, so the text shows before long tasks

    def load_and_train(self):
        """Load the dataset and train both models (same steps as main.py)."""
        self.root.config(cursor="watch")
        try:
            self.df, self.info = load_dataset()
            self.best_model, self.results, self.split_info = train_and_compare(self.df)
        finally:
            self.root.config(cursor="")
        self.manager = TicketManager(self.best_model)

        label = "synthetic sample" if self.info["is_sample"] else "Bitext dataset"
        self.header_info.config(text=f"Data: {label} ({self.info['rows_clean']:,} tickets)   |   "
                                     f"Model: {self.best_model.name}")
        for button in self.action_buttons:
            button.config(state="normal")
        self.show_model_results()
        self.refresh_history()
        self.set_status(f"Ready. Trained on {self.info['file']}; selected {self.best_model.name}.")

    def use_example(self, event=None):
        self.message_box.delete("1.0", "end")
        self.message_box.insert("1.0", self.example_choice.get())

    def classify_message(self):
        """Tab 1: classify the typed message and show the result card."""
        message = self.message_box.get("1.0", "end")
        prediction = self.manager.classify(message)   # raises InvalidMessageError if the message is bad
        self.last_prediction = prediction

        confidence = prediction["confidence"] * 100
        self.result_category.config(text=prediction["category"])
        self.confidence_bar["value"] = confidence
        self.confidence_text.config(text=f"{confidence:.1f}%")
        if prediction["needs_review"]:
            self.result_team.config(text=prediction["team"], fg=REVIEW_COLOUR)
            self.confidence_bar.config(style="Review.Horizontal.TProgressbar")
            suggested = self.manager.route(prediction["category"])
            self.result_note.config(text=f"Low confidence: a human should check this ticket.\n"
                                         f"Suggested after the check: {suggested}")
        else:
            self.result_team.config(text=prediction["team"], fg=OK_COLOUR)
            self.confidence_bar.config(style="Ok.Horizontal.TProgressbar")
            self.result_note.config(text="")
        self.save_button.config(state="normal")
        self.set_status(f"Classified as {prediction['category']} ({confidence:.1f}%).")

    def save_prediction(self):
        total = self.manager.save_to_history([self.last_prediction])
        self.save_button.config(state="disabled")   # avoid saving the same prediction twice
        self.refresh_history()
        self.set_status(f"Saved. History now has {total} prediction(s).")

    def choose_csv(self):
        path = filedialog.askopenfilename(title="Choose a CSV file",
                                          filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.csv_path.set(path)

    def run_batch(self):
        """Tab 2: classify a CSV file, fill the table and save the results file."""
        predictions, skipped = self.manager.classify_csv(Path(self.csv_path.get().strip().strip('"')))
        self.batch_predictions = predictions

        self.batch_table.delete(*self.batch_table.get_children())   # clear old rows
        for number, p in enumerate(predictions, start=1):
            tag = "review" if p["needs_review"] else ""
            self.batch_table.insert("", "end", tags=(tag,), values=(
                number, p["message"], p["category"], f"{p['confidence']:.1%}", p["team"]))

        lines = [f"Classified {len(predictions)} row(s), skipped {len(skipped)} invalid row(s)."]
        for row_number, reason in skipped:
            lines.append(f"   Row {row_number}: {reason}")
        if predictions:
            flagged = sum(1 for p in predictions if p["needs_review"])
            saved_path = self.manager.save_batch_csv(predictions)
            lines.append(f"Flagged for human review: {flagged}  (shown in orange).   "
                         f"Saved to outputs/{saved_path.name}")
            self.batch_history_button.config(state="normal")
        self.batch_summary.config(text="\n".join(lines))
        self.set_status(lines[0])

    def save_batch_to_history(self):
        total = self.manager.save_to_history(self.batch_predictions)
        self.batch_history_button.config(state="disabled")
        self.refresh_history()
        self.set_status(f"History now has {total} prediction(s).")

    def refresh_history(self):
        """Tab 3: reload history.json into the table (newest first)."""
        history = self.manager.load_history()
        self.history_table.delete(*self.history_table.get_children())
        for item in reversed(history):
            tag = "review" if item["needs_review"] else ""
            self.history_table.insert("", "end", tags=(tag,), values=(
                item["timestamp"].replace("T", " "), item["message"], item["category"],
                f"{item['confidence']:.1%}", item["team"]))
        self.history_summary.config(text=f"{len(history)} saved prediction(s)")

    def run_analytics(self):
        """Tab 4: capture the printed analysis as text, then show the three charts."""
        self.set_status("Running analysis and drawing charts...")
        # show_analysis() prints to the console; redirect_stdout catches that text instead.
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            show_analysis(self.df)
        self.analysis_text.delete("1.0", "end")
        self.analysis_text.insert("1.0", captured.getvalue())

        paths = make_charts(self.df, self.results)
        self.chart_images = []
        for label, path in zip(self.chart_labels, paths):
            image = tk.PhotoImage(file=str(path))
            # Shrink large charts by half so they fit inside the window.
            if image.width() > 1000:
                image = image.subsample(2)
            self.chart_images.append(image)
            label.config(image=image)
        self.set_status(f"Analysis done. {len(paths)} charts saved to outputs/charts/.")

    def lookup_product(self):
        """Tab 5: fetch product 1 (live, cache or bundled sample)."""
        self.set_status("Contacting DummyJSON...")
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):   # get_product() prints why the live call failed
            product, source = self.api_client.get_product()
        notes = {
            "live": "Source: live API (a copy was saved to the cache)",
            "cache": "Source: saved cache (live API unavailable)",
            "bundled sample": "Source: bundled offline sample (may differ from the live API)",
        }
        self.product_source.config(text=notes[source])
        self.product_table.delete(*self.product_table.get_children())
        for field in ["title", "brand", "category", "price", "stock", "availabilityStatus",
                      "shippingInformation", "warrantyInformation", "returnPolicy"]:
            if field in product:
                self.product_table.insert("", "end", values=(field, product[field]))
        reason = captured.getvalue().strip()
        self.set_status(reason if reason else "Product loaded.")

    def show_model_results(self):
        """Tab 6: fill the comparison table (done once, after training)."""
        self.split_label.config(text=f"Stratified split: {self.split_info['train']:,} training rows, "
                                     f"{self.split_info['test']:,} test rows (random seed {RANDOM_SEED})")
        self.models_table.delete(*self.models_table.get_children())
        for r in self.results:
            selected = "Yes" if r["name"] == self.best_model.name else ""
            self.models_table.insert("", "end", values=(
                r["name"], f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}", selected))
        text = (f"{self.best_model.name} was selected because it has the higher macro-F1. "
                "Macro-F1 gives every category equal weight, so a model cannot win just by being "
                "good at the biggest category.")
        if self.info["is_sample"]:
            text += ("\n\nNote: these scores come from the small SYNTHETIC sample. "
                     "Add data/bitext_customer_support.csv for real numbers.")
        self.models_reason.config(text=text)


def main():
    root = tk.Tk()
    TicketTriageApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
