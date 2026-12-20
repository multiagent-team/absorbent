# /// script
# requires-python = ">=3.10"
# dependencies = ["reportlab==5.1.3"]
# ///
"""Сборка слайдов: uv run --script build.py. Нужны шрифты Noto Sans и fontconfig."""

import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
LOGO = ROOT.parents[1] / "project-proposal/slides/assets/hse-logo.png"
REPO = "https://github.com/multiagent-team/absorbent"
W, H = 960, 540
NAVY, TEAL, MINT = "#122C38", "#087F8C", "#99E3CC"
PAPER, WHITE, PALE = "#F6F7F3", "#FFFFFF", "#E0EFEB"
SLATE, MUTED, LINE, PANEL = "#50636B", "#BED1D5", "#CEDBD8", "#214451"
RUST, GOLD = "#A44926", "#F6BB7A"
AUTHORS = "Ivan Mikhnovich   ·   Egor Zybchenko   ·   Georgy Makarov   ·   Sergey Vazhenin"


class Deck:
    def __init__(self):
        for face in ("Regular", "Bold"):
            path = check_output(["fc-match", "-f", "%{file}", f"Noto Sans:style={face}"], text=True)
            if Path(path).name != f"NotoSans-{face}.ttf":
                raise RuntimeError(f"Install Noto Sans {face} (static TTF)")
            pdfmetrics.registerFont(TTFont(face, path))
        self.c = Canvas(
            str(ROOT / "slides.pdf"), pagesize=(W, H), invariant=True, initialFontName="Regular"
        )
        self.c.setTitle("Absorbent | Illustrated lecture notes")
        self.c.setAuthor(AUTHORS)
        self.c.setSubject("Multi-Agent Systems | Final defense, HSE University")
        self.n = 0

    def box(self, x, y, w, h, color, radius=0):
        self.c.setFillColor(HexColor(color))
        self.c.roundRect(x, H - y - h, w, h, radius, stroke=0, fill=1)

    def text(
        self, x, y, s, size=18, color=None, bold=False, *, width=None, leading=None, right=False
    ):
        """Координата y задаёт базовую линию первой строки от верхнего края."""
        font = "Bold" if bold else "Regular"
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color or self.ink))
        for line in s.split("\n"):
            length = pdfmetrics.stringWidth(line, font, size)
            if length > (width or (x if right else W - x)) + 0.1 or not size <= y <= H - 4:
                raise ValueError(f"Page {self.n}: {length:.1f} pt at ({x}, {y}): {line}")
            draw = self.c.drawRightString if right else self.c.drawString
            draw(x, H - y, line)
            y += leading or size * 1.36

    def tag(self, x, y, s):
        self.text(x, y, s.upper(), 13, self.accent, True)

    def image(self, name, x, y, w):
        src = ImageReader(str(ROOT / "assets" / name))
        iw, ih = src.getSize()
        h = w * ih / iw
        self.c.drawImage(src, x, H - y - h, w, h, mask="auto")

    def highlight(self, x, y, w, h):
        """Выделить ячейки поверх снимка, не перекрывая цифры."""
        self.c.saveState()
        self.c.setBlendMode("Multiply")
        self.box(x, y, w, h, MINT, 2)
        self.c.restoreState()

    def link(self, x, y, label, url, size=15):
        color = "#85DEFF" if self.ink == WHITE else "#005CB8"
        self.text(x, y, label, size, color, True)
        w = pdfmetrics.stringWidth(label, "Bold", size)
        self.box(x, y + 3, w, 0.75, color)
        self.c.linkURL(url, (x, H - y - 4, x + w, H - y + size))

    def qr(self, x, y, size, url):
        qr = QrCodeWidget(url).qr
        qr.make()
        unit = size / (qr.getModuleCount() + 8)
        # Общая заливка без обводки исключает швы при масштабировании PDF.
        path = self.c.beginPath()
        for row, cells in enumerate(qr.modules, start=4):
            for col, filled in enumerate(cells, start=4):
                if filled:
                    path.rect(x + col * unit, H - y - (row + 1) * unit, unit, unit)
        self.c.setFillColor(HexColor(self.accent if self.ink == WHITE else self.ink))
        self.c.drawPath(path, stroke=0, fill=1, fillMode=1)
        self.c.linkURL(url, (x, H - y - size, x + size, H - y))

    def arrow(self, x, y, end):
        self.box(x, y - 1, end - x - 6, 2, self.accent)
        p = self.c.beginPath()
        p.moveTo(end - 8, H - y + 5)
        p.lineTo(end, H - y)
        p.lineTo(end - 8, H - y - 5)
        p.close()
        self.c.drawPath(p, fill=1, stroke=0)

    def page(self, topic, title, source, dark=False):
        if self.n:
            self.c.showPage()
        self.n += 1
        self.ink, self.accent, self.quiet, self.line = (
            (WHITE, MINT, MUTED, PANEL) if dark else (NAVY, TEAL, SLATE, LINE)
        )
        label = (
            f"{self.n:02} / {len(MAIN):02}"
            if self.n <= len(MAIN)
            else f"Q&A   {self.n - len(MAIN):02}"
        )
        self.c.bookmarkPage(label)
        self.c.addOutlineEntry(title or "Absorbent", label)
        self.box(0, 0, W, H, NAVY if dark else PAPER)
        self.tag(44, 42, topic)
        if dark:
            self.c.setFillColor(HexColor(WHITE))
            self.c.circle(897.5, H - 38.5, 19, stroke=0, fill=1)
        self.c.drawImage(str(LOGO), 880, H - 56, 35, 35, mask="auto")
        if title:
            self.text(44, 101, title, 35, bold=True, width=875)
        self.text(44, 507, source, 12, self.quiet, width=765)
        self.text(916, 507, label, 12, self.quiet, True, right=True)
        self.box(44, 520, 872, 2, self.line)
        if self.n <= len(MAIN):
            self.box(44, 520, 872 * self.n / len(MAIN), 3, self.accent)


def cover(d):
    d.page(
        "HSE University    /    Multi-Agent Systems    /    Final defense", "", AUTHORS, dark=True
    )
    d.text(42, 170, "Absorbent", 74, bold=True)
    d.text(46, 232, "Illustrated notes from\nlecture recordings", 34, MINT, leading=46)
    d.text(
        46,
        366,
        "Can you find a number in your notes\nif the lecturer showed it but never said it?",
        19,
        WHITE,
    )
    d.box(622, 76, 286, 382, TEAL, 4)
    d.box(611, 87, 286, 382, MINT, 4)
    d.box(600, 98, 286, 382, WHITE, 4)
    d.image("page.png", 611, 106, 264)


def problem(d):
    d.page(
        "Introduction to Agents    /    Lecture 04, part 2    /    22 September 2026",
        "Which scores did the lecturer leave on screen?",
        "A. Algazinov, M. Laing & P. Laban (2025)   ·   Quote translated from Russian",
    )
    d.text(
        44,
        134,
        "Our lecturer Aleksandr Algazinov presented MATE, his team’s multi-agent system for accessibility.\nIt classifies requests to decide what to do, such as describing an image aloud.",
        17,
        SLATE,
        width=872,
    )
    d.tag(44, 202, "01:07:40   /   Algazinov speaking")
    d.text(
        44,
        254,
        "“The transformer\nwe fine-tuned on\nour own data\nperformed best.”",
        25,
        bold=True,
        leading=34,
    )
    d.tag(340, 202, "01:07:42   /   Table 3 from the MATE paper on screen")
    d.box(340, 214, 576, 219, WHITE, 5)
    d.image("mate.png", 350, 224, 556)
    for x in (650, 845):
        d.highlight(x, 387, 39, 23)
    d.text(
        44,
        467,
        "Can the notes recover both models’ accuracy and F1 from the table?",
        19,
        bold=True,
    )
    d.link(
        532,
        507,
        "MATE: Multi-Agent Translation Environment",
        "https://arxiv.org/abs/2506.19502",
        12,
    )


def architecture(d):
    d.page(
        "Architecture    /    Inputs and outputs",
        "How speech and images become notes",
        "Default configuration  ·  Whisper Turbo runs locally. DeepSeek Flash describes images and writes the notes.",
    )
    d.text(
        44,
        140,
        "Speech tells us which topics to cover. Slides can supply missing numbers and formulas.",
        19,
        SLATE,
    )
    for y, source, action, result, detail in [
        (179, "Audio", "Whisper Turbo", "Full transcript", "Speech with timestamps"),
        (267, "Video", "Select keyframes", "Frame descriptions", "Image + summary + nearby speech"),
        (355, "PDF", "Page to image", "Page descriptions", "Image only, no timestamp"),
    ]:
        d.text(44, y + 41, source, 19, bold=True)
        d.arrow(112, y + 34, 145)
        d.box(154, y, 184, 68, WHITE, 6)
        d.text(167, y + 40, action, 17, width=164)
        d.arrow(346, y + 34, 377)
        d.box(386, y, 297, 68, PALE, 6)
        d.text(401, y + 28, result, 18, TEAL, True)
        d.text(401, y + 51, detail, 15, width=276)
        d.arrow(691, y + 34, 724)
    d.box(733, 179, 183, 244, NAVY, 8)
    d.text(750, 236, "Write notes", 21, MINT, True)
    d.text(750, 272, "Markdown", 18, WHITE)
    d.box(750, 300, 149, 1, SLATE)
    d.text(750, 341, "Export", 21, MINT, True)
    d.text(750, 377, "PDF and HTML", 18, WHITE)
    d.text(
        44,
        463,
        "For a frame at 12:00, the model gets the lecture summary and speech from 11:00 to 13:00.",
        16,
        SLATE,
    )


def schedule(d):
    trace = json.loads((ROOT / "assets/mas-08-3.json").read_text())
    start = datetime.fromisoformat(trace["start_utc"])
    elapsed = trace["elapsed_seconds"]
    calls = sorted(trace["intervals"], key=lambda row: row["elapsed_seconds"])
    total = sum(row["elapsed_seconds"] for row in calls)
    d.page(
        "Parallel requests    /    Multi-Agent Systems lecture    /    Recording 08, part 3",
        f"Describing {len(calls)} PDF pages took {elapsed:.1f} seconds",
        "Absorbent 0.5.0  ·  DeepSeek Flash  ·  Timed from the start of page description, after converting the PDF to images",
        True,
    )
    d.text(
        44,
        142,
        "Whisper was still transcribing the lecture when all the page descriptions came back.",
        18,
        MUTED,
    )

    d.tag(44, 193, "One line per API request, shortest first")
    scale = 520 / elapsed
    for t in range(int(elapsed) + 1):
        x = 44 + t * scale
        d.box(x, 208, 1, 190, PANEL)
        d.text(x, 418, f"{t} s", 13, MUTED)
    pitch = 190 / len(calls)
    for i, row in enumerate(calls):
        # Таймер запускается до записи события старта, которая может ждать блокировку журнала.
        duration = row["elapsed_seconds"]
        offset = (datetime.fromisoformat(row["end_utc"]) - start).total_seconds() - duration
        d.box(44 + offset * scale, 208 + i * pitch, duration * scale, pitch * 0.67, MINT)

    d.text(621, 239, f"{total:.0f} s", 44, GOLD, True)
    d.text(621, 270, "Sum of request durations", 18)
    d.text(621, 345, f"{elapsed:.1f} s", 44, MINT, True)
    d.text(621, 376, "Time we actually waited", 18)
    d.text(621, 411, f"{total / elapsed:.0f} requests in flight on average", 16, MUTED)

    d.text(
        44,
        466,
        "Pages are independent. We can send them in parallel without an AI planner.",
        19,
        WHITE,
        True,
    )


def inputs(d):
    d.page(
        "Input quality    /    Speech recognition and frame selection",
        "What gets lost before we write the notes?",
        "FLEURS ru dev  ·  356 utterances, RTX 3090  ·  Frame test: five PDFs, 1 fps, pHash threshold 10 bits",
    )
    d.box(474, 141, 1, 316, LINE)
    d.tag(44, 161, "Word error rate    /    Lower is better")
    d.tag(507, 161, "Slides kept from simulated video")
    d.text(44, 202, "Two models, 64.7 min of Russian speech.", 17)
    d.text(507, 202, "Every third slide lasted 3 s, the rest 8 s.", 17)
    for x, name, val, y, frac, color in [
        (44, "Whisper Turbo", "4.32%", 250, 4.32 / 6, TEAL),
        (44, "Voxtral Realtime", "5.06%", 317, 5.06 / 6, SLATE),
        (507, "Drop scenes under 5 s (default)", "158 / 235", 250, 158 / 235, SLATE),
        (507, "Drop scenes under 2 s", "234 / 235", 317, 234 / 235, TEAL),
    ]:
        d.text(x, y, name, 17, bold=True)
        d.text(x + 390, y, val, 19, color, True, right=True)
        d.box(x, y + 12, 390, 11, LINE, 3)
        d.box(x, y + 12, frac * 390, 11, color, 3)
    d.text(44, 397, "9.4× faster", 27, TEAL, True)
    d.text(44, 431, "Whisper took 151 s versus 1,421 s.\nWe kept Whisper as the default.", 17)
    d.text(507, 397, "76 more pages", 27, TEAL, True)
    d.text(
        507,
        431,
        "The shorter cutoff kept brief slides but\nmay also keep unwanted transitions.",
        17,
    )


def paired(d):
    d.page(
        "Back to MATE    /    Lecture 04, part 2    /    01:04:42–01:09:42",
        "Could we recover the four MATE scores?",
        "Excerpts from the two sets of notes  ·  Neither run used video  ·  Both identified the winning classifier",
    )
    d.text(
        44,
        140,
        "Same five minutes of audio. The second run also had a one-page PDF of the table.",
        18,
        SLATE,
    )
    for y, title, count, filename, height in [
        (168, "Audio only", "0 / 4", "speech-only.png", 94),
        (277, "Audio + PDF", "4 / 4", "with-table.png", 148),
    ]:
        d.tag(44, y + 20, title)
        d.text(42, y + 65, count, 35, NAVY if y == 168 else TEAL, True)
        d.text(44, y + 88, "scores in the text", 15, SLATE)
        d.box(217, y, 699, height, WHITE, 5)
        d.image(filename, 230, y + (18 if y == 168 else 9), 673)
    for x in (570, 822):
        d.highlight(x, 370, 48, 34)
    d.text(
        44,
        464,
        "The notes kept 4 of 12 rows. All 16 values in those rows matched the original.",
        19,
        TEAL,
        True,
    )


def completeness(d):
    d.page(
        "Completeness    /    From 19 recordings to the notes",
        "Could a reader recover each fact?",
        "We selected facts before reading the notes  ·  An image alone did not count  ·  A human checked all 56 model verdicts",
    )
    d.text(
        44,
        142,
        "We checked the text for 29 facts from transcripts and 27 from video frames.",
        18,
        SLATE,
    )
    d.tag(44, 203, "Each square represents one fact")
    for i in range(56):
        d.box(
            44 + (i % 14) * 28,
            222 + (i // 14) * 28,
            21,
            21,
            TEAL if i < 44 else "#E9A64C" if i < 53 else RUST,
            4,
        )
    for i, (color, count, label) in enumerate(
        [(TEAL, "44", "complete"), ("#E9A64C", "9", "partial"), (RUST, "3", "missing")]
    ):
        x = (44, 205, 327)[i]
        d.box(x, 355, 12, 12, color, 2)
        d.text(x + 19, 367, f"{count} {label}", 15, bold=True)
    d.box(462, 164, 454, 258, WHITE, 8)
    d.tag(480, 190, "MATE, Table 3   /   First row in the TF-IDF group")
    d.image("mate-first-row.png", 480, 200, 418)
    d.highlight(815, 232, 46, 17)
    d.box(480, 261, 418, 1, LINE)
    d.tag(480, 286, "Full lecture notes   /   Separate run, page 40")
    d.text(
        480,
        314,
        "«TF-IDF-группа (Logistic Regression, Random Forest,\nSVM, KNN, CatBoost) — примерно 0.51–0.65»",
        15,
        width=418,
    )
    d.text(480, 379, "Five models, one range: 51–65%.", 19, RUST, True)
    d.text(480, 404, "Which one scored 61.7%? The text doesn’t say.", 16)
    d.text(
        44,
        455,
        "The text preserved 44 of 56 facts in full (78.6%). All nine partial matches came from video.",
        17,
        bold=True,
    )


def faithfulness(d):
    d.page(
        "Faithfulness    /    From the notes back to the lecture",
        "Can we trace each claim to its source?",
        "Separate sample  ·  We checked what the lecturer said or showed, not whether the lecturer was right.",
    )
    d.text(
        44,
        142,
        "For each of three lectures, we checked ten claims from the notes against the slides and recording.",
        17,
        SLATE,
    )
    d.text(40, 247, "30 / 30", 62, TEAL, True)
    d.text(44, 280, "sampled claims supported", 19, bold=True)
    d.box(44, 319, 245, 20, TEAL, 3)
    d.box(292, 319, 105, 20, NAVY, 3)
    d.text(44, 369, "21   Slides were enough", 17, TEAL, True)
    d.text(44, 397, "  9   Needed the recording", 17, NAVY, True)
    d.box(442, 183, 474, 231, NAVY, 8)
    d.text(464, 215, "HOW MANY TEXTS TO CALIBRATE THE MODEL?", 13, MINT, True)
    for j, (source, value) in enumerate(
        [
            ("Slide", "A few hundred samples"),
            ("Notes", "1,000–10,000 texts"),
            ("Recording", "“A thousand or ten thousand”"),
        ]
    ):
        y = 255 + 42 * j
        d.text(464, y, source, 16, MUTED)
        d.text(581, y, value, 18, WHITE, True)
    d.text(464, 389, "Lecture 03, part 2  ·  01:00:03–01:00:25  ·  Example, not a rule", 13, MINT)
    d.text(
        44,
        459,
        "We found no unsupported claims in this sample. We cannot rule them out elsewhere.",
        17,
        bold=True,
    )


def conclusion(d):
    d.page(
        "From our project proposal    /    A personal AI tutor",
        "A tool for a “digital Aristotle”",
        "AgentOps  ·  Recording 11.2 at 00:32:00  ·  Generated notes, page 11  ·  Source slide by Aleksandr Algazinov",
        True,
    )
    d.tag(44, 147, "What we used to study this course")
    d.text(44, 184, "20 recordings  ·  24 hours", 29, WHITE, True)
    d.text(
        44,
        215,
        "Absorbent turned the lectures and labs into\nsearchable notes with the original slides.",
        18,
    )
    d.tag(44, 278, "Proposed integration with LearnHarness")
    d.text(44, 307, "A tutor could call Absorbent, then quiz you on the notes.", 17)
    d.qr(24, 312, 185, REPO)
    d.link(218, 368, "github.com/multiagent-team/absorbent", REPO)
    d.text(218, 392, "Scan for the Absorbent source code.", 14, MUTED)
    d.link(218, 437, "LearnHarness", "https://github.com/amosblomqvist/learnharness")
    d.text(218, 461, "Open-source AI tutoring harness  ·  18.5k stars", 14, MUTED)
    d.image("agentops.png", 557, 124, 345)


def sampling(d):
    d.page(
        "Appendix    /    Sampling",
        "How we selected the facts and claims",
        "EXPERIMENTS.md  ·  Sections 5 and 6",
    )
    for x, label, subtitle, passages in [
        (
            44,
            "Completeness",
            "Lecture to notes",
            [
                "10 transcripts and 10 videos from 19\nrecordings. One recording appears in both.",
                "Sample at 25%, 50% and 75% of the words\nor video duration. Pick one fact per sample.",
                "Exclude a poll, a syllabus and two unanswered\nquestions. List 56 facts before reading notes.",
            ],
        ),
        (
            501,
            "Faithfulness",
            "Notes to lecture",
            [
                "Use prose from the notes for lectures 02–04.\nSkip headings, code, tables and figures.",
                "Split eligible lines into groups. Take the first\nclaim from the middle line of each group.",
                "Select 10 claims per lecture before checking\nany of them against slides, frames or speech.",
            ],
        ),
    ]:
        d.tag(x, 159, subtitle)
        d.text(x, 200, label, 26, bold=True)
        for i, passage in enumerate(passages):
            y = 249 + i * 77
            d.text(x, y, f"{i + 1}.", 17, TEAL, True)
            d.text(x + 28, y, passage, 16, width=397)


def judge(d):
    d.page(
        "Appendix    /    Experiments 03 and 05",
        "Did the human and the model agree?",
        "EXPERIMENTS.md  ·  One reviewer  ·  The reviewer saw each model verdict only after choosing a label",
    )
    d.text(
        44,
        145,
        "If both graders label a fact as missing, they agree even though the notes left it out.",
        18,
        SLATE,
    )
    d.tag(44, 203, "Sample")
    d.tag(553, 203, "Fully preserved")
    d.tag(754, 203, "Same verdict")
    for i, (name, score, agreement) in enumerate(
        [
            ("Facts from transcripts and video", "44 / 56", "56 / 56"),
            ("Claims from three slide decks", "22 / 24", "4 / 5"),
        ]
    ):
        y = 223 + i * 64
        d.box(44, y, 872, 58, WHITE, 4)
        d.text(60, y + 36, name, 18)
        d.text(553, y + 36, score, 19, bold=True)
        d.text(754, y + 36, agreement, 19, TEAL, True)
    d.text(44, 398, "60 of 61 labels matched (98.4%).", 23, TEAL, True)
    d.text(
        44,
        436,
        "The reviewer checked all 56 facts scored by GPT-6.3 Astra Max and 5 of the 24 slide claims.\nFor some older notes, we do not know which model wrote them.",
        17,
        SLATE,
    )


def frames(d):
    d.page(
        "Appendix    /    Frame selection",
        "How do we avoid sending duplicate frames?",
        "EXPERIMENTS.md  ·  Section 2    /    BACKLOG.md  ·  Why we rejected DBSCAN",
    )
    for i, (s, body) in enumerate(
        [
            (
                "Split",
                "Compare each frame’s 64-bit visual fingerprint with the first\none in the current scene. Over 10 bits differ? Start a new scene.",
            ),
            (
                "Filter",
                "At one frame per second, discard scenes shorter than five frames.\nIf none survive, keep the longest scene.",
            ),
            (
                "Select",
                "Keep the frame with the fewest differing bits summed over all\nother frames in the scene. Skip repeats of the last kept frame.",
            ),
        ]
    ):
        y = 163 + 89 * i
        d.text(44, y, s, 21, TEAL, True)
        d.text(209, y, body, 18)
    d.box(44, 401, 872, 68, PALE, 6)
    d.text(
        60,
        428,
        "In a separate simulation, the 2 s cutoff removed all 230 one-second black transitions.\nAt a threshold of 8 bits, it also kept all 235 pages across the three scenarios.",
        16,
        NAVY,
    )


def trace(d):
    d.page(
        "API cost estimate    /    MATE experiment, slide 06",
        "Five minutes of audio: what did the API cost?",
        "Absorbent 0.5.0  ·  18 Dec 2026  ·  DeepSeek Flash off-peak rates  ·  Bank of Russia: 83.2852 RUB per USD",
    )
    d.text(
        44,
        144,
        "Same audio in both runs. Each row covers all DeepSeek calls for one set of notes.",
        18,
        SLATE,
    )
    for x, label in [
        (60, "Input"),
        (352, "Input tokens"),
        (521, "Output tokens"),
        (717, "Est. API cost"),
    ]:
        d.tag(x, 202, label)
    for i, (name, hit, miss, output) in enumerate(
        [
            ("Audio only", 640, 4044, 3386),
            ("Audio + one PDF page", 4352, 1903, 5272),
        ]
    ):
        cost = (hit * 0.003 + miss * 0.15 + output * 0.60) / 1_000_000
        y = 221 + i * 70
        d.box(44, y, 872, 62, WHITE, 4)
        d.text(60, y + 38, name, 18, bold=True)
        d.text(352, y + 38, f"{hit + miss:,}", 18)
        d.text(521, y + 38, f"{output:,}", 18)
        d.text(717, y + 38, f"${cost:.5f} / {cost * 83.2852:.2f} RUB", 16, TEAL, True, width=195)
    d.text(
        44, 403, "Adding the table cost about 7 kopecks more in this comparison.", 22, TEAL, True
    )
    d.text(
        44,
        441,
        "The estimate includes cached input at a lower rate. It excludes local transcription and hosting.\nOne pair of runs does not establish a typical price per page.",
        16,
        SLATE,
    )


def deployment(d):
    d.page(
        "Appendix    /    Service access",
        "How to try the deployed service",
        "",
    )
    d.link(44, 507, "Deployment: README.md", REPO + "/blob/main/README.md", 12)
    d.link(225, 507, "Local usage: USAGE.md", REPO + "/blob/main/USAGE.md", 12)
    d.text(44, 157, "Telegram access by invitation", 23, bold=True)
    d.text(492, 157, "What runs on our Linux server", 23, bold=True)
    d.box(464, 136, 1, 338, LINE)
    bot = "https://t.me/absorbobot"
    d.text(44, 198, "Request an invitation from", 17)
    d.link(268, 198, "@Murtaught", "https://t.me/Murtaught", 17)
    d.text(44, 222, "Include your Telegram username.", 17)
    d.text(44, 264, "Send /start and /new to", 17)
    d.link(245, 264, "@absorbobot", bot, 17)
    d.text(44, 288, "Send a recording or a supported link.", 17)
    d.text(
        44, 330, "Choose video for illustrations, attach\noptional slides and start processing.", 17
    )
    d.qr(26, 355, 149, bot)
    d.link(184, 435, "t.me/absorbobot", bot)
    d.text(
        492,
        198,
        "A systemd user service runs Absorbobot.\nIt launches the Absorbent CLI per recording.",
        17,
    )
    d.text(
        492,
        264,
        "Whisper runs locally. The cloud API receives\ntext and selected images. Avoid private data.",
        17,
    )
    d.text(
        492,
        330,
        "The bot returns PDF, HTML and Markdown.\nThe ZIP includes the transcript and images.",
        17,
    )
    d.qr(476, 355, 149, REPO)
    d.link(636, 435, "Absorbent on GitHub", REPO)


MAIN = (
    cover,
    problem,
    architecture,
    schedule,
    inputs,
    paired,
    completeness,
    faithfulness,
    conclusion,
)
APPENDIX = (sampling, judge, frames, trace, deployment)

if __name__ == "__main__":
    deck = Deck()
    for slide in MAIN + APPENDIX:
        slide(deck)
    deck.c.save()
