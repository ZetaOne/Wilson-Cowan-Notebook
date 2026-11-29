"""One-off renumbering of the Wilson–Cowan book for its 2026 revision (run once, 2026-11-28).

New layout: ch00 primer; ch01 Why Populations; ch02 NEW single-neuron dynamics; old ch02-ch15 -> ch03-ch16;
new ch17-ch21 (stochastic Wilson–Cowan, after Cowan, Neuman & van Drongelen 2016); old ch16 -> ch22.
Renames chapter ids, figure/data/deck file names and Deck classes everywhere, and in the chapter text and decks
the displayed numbers: 'Chapter N', 'Ch. N', 'Figure N.k', '\\tag{N.k}', and equation references '(N.k)' (text only).
Usage: python renumber_2026.py [--apply]     (without --apply: dry run listing the changes)"""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WC = HERE.parent
ROOT = WC.parents[1]
OUT = ROOT / "rendered-anims" / "wilson-cowan"
MAP = {1: 1, **{k: k + 1 for k in range(2, 16)}, 16: 22}
APPLY = "--apply" in sys.argv


def nid(m):
    return f"ch{MAP[int(m.group(1))]:02d}"


ID = re.compile(r"(?<![A-Za-z0-9])ch(0[1-9]|1[0-6])(?![0-9])")
DECK = re.compile(r"(?<![A-Za-z0-9])Deck(0[1-9]|1[0-6])(?![0-9])")


def renum_num(n):
    n = int(n)
    return str(MAP.get(n, n))


def chapters_phrase(m):
    # 'Chapter 5', 'Chapters 5–7', 'Chapters 5, 6 and 9', 'Ch. 5'
    head, nums = m.group(1), m.group(2)
    return head + re.sub(r"\d+", lambda k: renum_num(k.group(0)), nums)


CHAP = re.compile(r"(Chapters? |Ch\. ?)(\d+(?:\s*(?:–|-|,|and|&)\s*\d+)*)")
FIG = re.compile(r"(Figures? )(\d+)(\.\d+)")
TAG = re.compile(r"(\\tag\{)(\d+)(\.\d+\})")
EQ = re.compile(r"(?<![\d.$\w])\((\d+)(\.\d+[a-z]?)\)")


def text_numbers(s, md):
    s = CHAP.sub(chapters_phrase, s)
    s = FIG.sub(lambda m: m.group(1) + renum_num(m.group(2)) + m.group(3), s)
    s = TAG.sub(lambda m: m.group(1) + renum_num(m.group(2)) + m.group(3), s)
    if md:
        s = EQ.sub(lambda m: "(" + renum_num(m.group(1)) + m.group(2) + ")" if 1 <= int(m.group(1)) <= 16 else m.group(0), s)
    return s


changed = []
for p in sorted(WC.rglob("*")):
    if p.is_dir() or "__pycache__" in p.parts or p.name == "renumber_2026.py" or p.suffix not in (".py", ".md", ".json", ".mjs", ".sh", ".js", ".ode", ".txt"):
        continue
    s0 = p.read_text()
    s = ID.sub(nid, s0)
    s = DECK.sub(lambda m: f"Deck{MAP[int(m.group(1))]:02d}", s)
    if p.suffix == ".md" or (p.parent.name == "decks" and p.name.startswith("ch")):
        s = text_numbers(s, p.suffix == ".md")
    if s != s0:
        changed.append(p)
        if APPLY:
            p.write_text(s)
        else:
            for a, b in zip(s0.splitlines(), s.splitlines()):
                if a != b:
                    print(f"{p.relative_to(WC)}: {b.strip()[:150]}")


def rename_files(folder, pattern="ch[0-9][0-9]*"):
    if not folder.exists():
        return
    files = sorted(folder.glob(pattern))
    tmp = []
    for f in files:
        new = ID.sub(nid, f.name)
        new = DECK.sub(lambda m: f"Deck{MAP[int(m.group(1))]:02d}", new)
        if new != f.name:
            t = f.with_name("__tmp__" + new)
            print(f"rename {f.relative_to(ROOT)} -> {new}")
            if APPLY:
                f.rename(t); tmp.append(t)
    for t in tmp:
        t.rename(t.with_name(t.name[len("__tmp__"):]))


for d in (WC / "book" / "chapters", WC / "figs", WC / "decks", OUT / "book" / "figs", OUT / "data"):
    rename_files(d)
# rendered decks and render folders carry the old numbers in their title cards: remove (they are re-rendered)
for d in sorted((OUT / "book" / "decks").glob("ch*")) + sorted(ROOT.glob("rendered-anims/wc-ch*")):
    print("remove", d.relative_to(ROOT))
    if APPLY:
        shutil.rmtree(d)
print(f"{len(changed)} text files {'changed' if APPLY else 'would change'}")
