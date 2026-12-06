"""Console formatting: headings, aligned tables, sparklines, bars, progress."""
import math
import os
import re
import sys
import time

ANSI = re.compile(r"\033\[[0-9;]*m")
CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33",
         "blue": "34", "magenta": "35", "cyan": "36"}
SPARK = "▁▂▃▄▅▆▇█"
WIDTH = 78


class Style:
    enabled = False


def set_color(mode="auto"):
    if mode == "always":
        Style.enabled = True
    elif mode == "never":
        Style.enabled = False
    else:
        Style.enabled = (sys.stdout.isatty() and "NO_COLOR" not in os.environ
                         and os.environ.get("TERM") != "dumb")


def st(text, *styles):
    if not Style.enabled or not styles:
        return str(text)
    return "\033[" + ";".join(CODES[s] for s in styles) + "m" + str(text) + "\033[0m"


def vlen(text):
    return len(ANSI.sub("", str(text)))


def pad(text, width, align="<"):
    gap = width - vlen(text)
    if gap <= 0:
        return str(text)
    if align == ">":
        return " " * gap + str(text)
    if align == "^":
        return " " * (gap // 2) + str(text) + " " * (gap - gap // 2)
    return str(text) + " " * gap


def isnan(x):
    return isinstance(x, float) and math.isnan(x)


def num(x, nd=2, pct=False, sign=False):
    if x is None or isnan(x):
        return st("—", "dim")
    if pct:
        return f"{100 * x:.0f}%"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def mean(xs):
    xs = [x for x in xs if x is not None and not isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    xs = [x for x in xs if x is not None and not isnan(x)]
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def mean_sd(xs, nd=2, pct=False):
    m, s = mean(xs), sd(xs)
    if isnan(m):
        return st("—", "dim")
    if pct:
        return f"{100 * m:.0f}% ± {100 * s:.0f}"
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def title(text, sub=None):
    print()
    print(st("━" * WIDTH, "cyan"))
    print(st("  " + text, "bold"))
    if sub:
        print(st("  " + sub, "dim"))
    print(st("━" * WIDTH, "cyan"))


def section(text):
    print()
    line = "── " + text + " "
    print(st(line + "─" * max(3, WIDTH - vlen(line)), "bold"))


def note(text, indent=2):
    for line in wrap(text, WIDTH - indent - 2):
        print(" " * indent + st(line, "dim"))


def say(text, indent=2, bullet=None):
    lead = (bullet + " ") if bullet else ""
    lines = wrap(text, WIDTH - indent - len(lead))
    for i, line in enumerate(lines):
        print(" " * indent + (lead if i == 0 else " " * len(lead)) + line)


def wrap(text, width):
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if cur and vlen(cur) + 1 + vlen(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w) if cur else w
    if cur:
        lines.append(cur)
    return lines or [""]


def table(headers, rows, align=None, indent=2):
    cols = len(headers)
    align = align or ["<"] + [">"] * (cols - 1)
    widths = [max(vlen(headers[i]), *(vlen(r[i]) for r in rows)) if rows else vlen(headers[i])
              for i in range(cols)]
    sep = "  "
    print(" " * indent + sep.join(st(pad(h, widths[i], align[i]), "bold") for i, h in enumerate(headers)))
    print(" " * indent + st(sep.join("─" * w for w in widths), "dim"))
    for r in rows:
        print(" " * indent + sep.join(pad(r[i], widths[i], align[i]) for i in range(cols)))


def spark(values, width=32, lo=None, hi=None):
    vals = [v for v in values]
    if not vals:
        return ""
    if len(vals) > width:
        out = []
        for i in range(width):
            a, b = i * len(vals) // width, (i + 1) * len(vals) // width
            out.append(mean(vals[a:max(b, a + 1)]))
        vals = out
    clean = [v for v in vals if not isnan(v)]
    if not clean:
        return " " * len(vals)
    lo = min(clean) if lo is None else lo
    hi = max(clean) if hi is None else hi
    span = hi - lo
    chars = []
    for v in vals:
        if isnan(v):
            chars.append(" ")
        elif span <= 1e-12:
            chars.append(SPARK[3])
        else:
            k = int((v - lo) / span * (len(SPARK) - 1) + 0.5)
            chars.append(SPARK[max(0, min(len(SPARK) - 1, k))])
    return "".join(chars)


def bar(frac, width=24, color=None):
    if frac is None or isnan(frac):
        return " " * width
    n = max(0, min(width, int(round(frac * width))))
    filled = st("█" * n, color) if color else "█" * n
    return filled + st("░" * (width - n), "dim")


def verdict_mark(ok):
    return st("✓ PASS", "green", "bold") if ok else st("✗ FAIL", "red", "bold")


class Progress:
    """A one-line progress bar on stderr, only when stderr is a terminal."""

    def __init__(self, total, label):
        self.total, self.label, self.done = max(1, total), label, 0
        self.live = sys.stderr.isatty()
        self.t0 = time.time()
        if self.live:
            self._draw()

    def _draw(self):
        frac = self.done / self.total
        n = int(frac * 30)
        elapsed = time.time() - self.t0
        eta = (elapsed / self.done * (self.total - self.done)) if self.done else 0
        msg = (f"\r  {self.label}  [{'#' * n}{'.' * (30 - n)}] {self.done}/{self.total}"
               f"  {elapsed:4.0f}s" + (f"  ~{eta:.0f}s left" if self.done and self.done < self.total else ""))
        sys.stderr.write(msg + "   ")
        sys.stderr.flush()

    def tick(self, k=1):
        self.done += k
        if self.live:
            self._draw()

    def close(self):
        if self.live:
            sys.stderr.write("\r" + " " * (WIDTH + 10) + "\r")
            sys.stderr.flush()
        return time.time() - self.t0
