"""book_theme.py -- a book reader in its cover's colours.

The readers of the books (Wilson-Cowan-Notebook, Isochrons-Notebook, and every new one) use pyauto-xpp's
themes through the Display panel. This redefines the Light and Dark themes (and System, which follows
the device) in the cover's colours: the sidebar in the book's cloth with light text, headings and
numbers in the cloth colour (Light) or the foil colour (Dark), kickers and links in the foil. The other
themes are left alone.

    import book_theme
    css = book_theme.css({"cloth": "#33402a", "ink": "#e2a75f"})   # cloth and foil of the cover

Put the result after the theme CSS and the book's own CSS (it must come last).
The colours are the same as in books.py of the NLD-Computational-Neuroscience site.
"""

COVERS = {   # cloth, foil -- keep in step with NLD-Computational-Neuroscience/books.py
    "wilson-cowan": {"cloth": "#33402a", "ink": "#e2a75f"},
    "isochrons": {"cloth": "#1e2c3e", "ink": "#dcbc6c"},
    "statmech": {"cloth": "#2b2338", "ink": "#e6bd8e"},
}


def css(c):
    cl, fo = c["cloth"], c["ink"]
    light = f"""
    color-scheme: light;
    --bg: color-mix(in srgb, {cl} 5%, #fbf9f3);
    --fg: color-mix(in srgb, {cl} 55%, #0b0c0a);
    --muted: color-mix(in srgb, {cl} 55%, #6a6a62);
    --bar: color-mix(in srgb, {cl} 6%, #ffffff);
    --line: color-mix(in srgb, {cl} 20%, #e9e6dc);
    --panel-bar: color-mix(in srgb, {cl} 10%, #f1efe7);
    --panel-bar-active: color-mix(in srgb, {cl} 22%, #ebe8de);
    --accent: {cl};
    --accent-fg: #ffffff;
    --book-kicker: color-mix(in srgb, {fo} 58%, #000000);
    --book-link: color-mix(in srgb, {cl} 80%, {fo} 20%);
    --book-side: {cl};
    --book-side-fg: color-mix(in srgb, {fo} 18%, #f4efe2);
    --book-side-muted: color-mix(in srgb, {fo} 35%, #c9c4b4);
    --book-side-hi: {fo};"""
    dark = f"""
    color-scheme: dark;
    --bg: color-mix(in srgb, {cl} 38%, #0b0c0a);
    --fg: color-mix(in srgb, {fo} 10%, #ece7da);
    --muted: color-mix(in srgb, {fo} 25%, #a39e92);
    --bar: color-mix(in srgb, {cl} 55%, #0b0c0a);
    --line: color-mix(in srgb, {cl} 55%, #4a4a44);
    --panel-bar: color-mix(in srgb, {cl} 60%, #2a2a26);
    --panel-bar-active: color-mix(in srgb, {cl} 50%, #4a4a42);
    --accent: {fo};
    --accent-fg: #15140f;
    --book-kicker: color-mix(in srgb, {fo} 75%, #ffffff);
    --book-link: color-mix(in srgb, {fo} 85%, #ffffff);
    --book-side: color-mix(in srgb, {cl} 78%, #000000);
    --book-side-fg: color-mix(in srgb, {fo} 12%, #ece7da);
    --book-side-muted: color-mix(in srgb, {fo} 30%, #a8a397);
    --book-side-hi: {fo};"""
    return f"""
/* ---- the book in its cover's colours (book_theme.py): Light, Dark and System ---- */
:root[data-theme='light'] {{{light}
}}
:root[data-theme='dark'] {{{dark}
}}
@media (prefers-color-scheme: light) {{ :root:not([data-theme]) {{{light}
}} }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme]) {{{dark}
}} }}
:root[data-theme='light'], :root[data-theme='dark'], :root:not([data-theme]) {{
  --paper: var(--bg); --ink: var(--fg); --rule: var(--line); --link: var(--book-link); --accent2: var(--book-kicker) }}
:root[data-theme='light'] #side, :root[data-theme='dark'] #side, :root:not([data-theme]) #side {{
  background: var(--book-side); color: var(--book-side-fg); border-right-color: transparent;
  --ink: var(--book-side-fg); --muted: var(--book-side-muted); --accent: var(--book-side-hi); --link: var(--book-side-hi) }}
:root[data-theme='light'] #side a:hover, :root[data-theme='dark'] #side a:hover, :root:not([data-theme]) #side a:hover {{ color: var(--book-side-hi) }}
:root[data-theme='light'] .deckicon, :root[data-theme='dark'] .deckicon, :root:not([data-theme]) .deckicon,
:root[data-theme='light'] .decklink a, :root[data-theme='dark'] .decklink a, :root:not([data-theme]) .decklink a {{ color: var(--accent-fg) }}
:root[data-theme='light'] .part, :root[data-theme='dark'] .part, :root:not([data-theme]) .part {{ border-top-color: var(--book-kicker) }}
:root[data-theme='light'] main a:not([class]), :root[data-theme='dark'] main a:not([class]), :root:not([data-theme]) main a:not([class]) {{ color: var(--link) }}
:root[data-theme='light'] .chap-head h1 a.decklink-h, :root[data-theme='dark'] .chap-head h1 a.decklink-h,
:root:not([data-theme]) .chap-head h1 a.decklink-h {{ color: var(--accent) }}
:root[data-theme='light'] .cover-title, :root[data-theme='dark'] .cover-title, :root:not([data-theme]) .cover-title {{ color: var(--accent) }}
"""


if __name__ == "__main__":
    print(css(COVERS["wilson-cowan"]))


def fig_swap(figs_dir):
    """<script> for the reader: figures that have a dark version (figs/dark/<name>) are shown in it under
    dark themes (any theme whose color-scheme is dark, and System on a dark device)."""
    import json
    from pathlib import Path
    d = Path(figs_dir) / "dark"
    names = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    return """<script>
document.addEventListener('DOMContentLoaded', () => {
  const D = new Set(%s);
  const imgs = [...document.querySelectorAll('img[src^="figs/"]')].filter(i => D.has(i.getAttribute('src').slice(5)));
  imgs.forEach(i => i.dataset.light = i.getAttribute('src'));
  const apply = () => {
    const dark = getComputedStyle(document.documentElement).colorScheme.split(' ')[0] === 'dark';
    for (const i of imgs) {
      const s = dark ? 'figs/dark/' + i.dataset.light.slice(5) : i.dataset.light;
      if (i.getAttribute('src') !== s) i.setAttribute('src', s);
    }
  };
  apply();
  new MutationObserver(apply).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', apply);
});
</script>""" % json.dumps(names)
