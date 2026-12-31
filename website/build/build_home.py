"""build_home.py - the IAM-Validation landing page (SITE/index.html): it sends researchers to IAMCell and keeps the book's links.
Every word on the page is read from website/build/landing.json, generated from IAM-Web (private/board/iamv_front.py); nothing is typed here
except the page frame. CH is the chapter table chapter_pages.py checks against the compiled book.
Usage: python3 website/build/build_home.py SITE_DIR [--pages FILE.json] | --check"""
import os, sys, json, html
HERE = os.path.dirname(os.path.abspath(__file__))
CH = {"astro": (48, 438, 'AstroGenetics and the Cosmic Methylome: the cell read as a thermometer'), "landauer": (49, 450, "Landauer's cost at body temperature"),
      "gauge": (53, 469, 'One gauge for a cell'), "meta": (55, 483, "Met-A: the cell's own reference on arrays"),
      "iama": (56, 488, 'IAM-A: held error on single molecules'), "cscore": (57, 493, 'The C-score: where the departures sit'),
      "translation": (60, 501, 'The translation principle'), "separation": (62, 509, 'Component separation: finding the cells'),
      "reference": (63, 513, 'The reference: purified healthy cells'), "identity": (65, 530, 'Identity sites: where a cell is read'),
      "skytools": (66, 533, 'Tools from the sky'), "sky": (67, 545, 'The sky: what the reference cannot explain'),
      "discipline": (71, 557, 'Discipline: nulls, simulations, pre-registration'), "established": (78, 591, 'What is established, and what is not')}
if "--pages" in sys.argv:
    del sys.argv[sys.argv.index("--pages"):sys.argv.index("--pages") + 2]   # the landing page links no chapter page; the table stays for chapter_pages.py
E = html.escape
def page():
    T = json.load(open(os.path.join(HERE, "landing.json"), encoding="utf-8")); K = T["links"]
    css = ("body{margin:0;background:#0d1117;color:#e6edf3;font:17px/1.6 Georgia,serif}main{max-width:760px;margin:0 auto;padding:48px 24px}"
           "h1{font-size:2.4em;margin:.2em 0}h2{margin-top:1.8em;border-bottom:1px solid #30363d;padding-bottom:.2em}a{color:#58a6ff}"
           ".go{display:inline-block;margin:12px 0;padding:14px 26px;background:#2ea043;color:#fff;border-radius:8px;font:600 19px sans-serif;text-decoration:none}"
           ".sub{color:#9da7b3;font-style:italic}table{border-collapse:collapse}td{padding:4px 14px 4px 0}.banner{width:100%;border-radius:8px}")
    doi = "".join(f'<tr><td>{E(n)}</td><td><a href="https://doi.org/{E(d)}">{E(d)}</a></td></tr>' for n, d in T["doi"])
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{E(T["iamv_title"])}</title><style>{css}</style></head><body><main>'
            f'<img class="banner" src="art/out/web_banner.jpg" alt="IAM">'
            f'<h1>{E(T["iamv_title"])}</h1><p class="sub">{E(T["iamv_subtitle"])}</p><p>{E(T["iamv_lead"])}</p>'
            f'<h2>IAMCell: reading cells with the law</h2><p>{E(T["iamv_cell"])}</p>'
            f'<p><a class="go" href="{E(T["cell_url"])}">{E(T["iamv_cell_button"])}</a></p>'
            f'<h2>The book</h2><p><a href="read/">Read it online</a> · <a href="pdf/IAMs_Law_and_Order.pdf">PDF</a> · '
            f'<a href="epub/IAMs_Law_and_Order.epub">EPUB for Apple Books</a> · <a href="{E(K["latex"])}">LaTeX source</a></p>'
            f'<h2>Records on Zenodo</h2><table>{doi}</table>'
            f'<h2>Support this work</h2><p>{E(T["iamv_support"])}</p>'
            f'<p><a class="go" style="background:#1f6feb" href="{E(T["iamv_support_url"])}">{E(T["iamv_support_title"])}</a> (GoFundMe)</p>'
            f'<h2>Contact</h2><p>{E(T["iamv_contact"])} <a href="mailto:{E(T["iamv_email"])}">{E(T["iamv_email"])}</a></p>'
            f'<h2>This repository</h2><p>{E(T["iamv_repo"])}</p>'
            f'<p><a href="https://github.com/hmahaffeyges/IAM-Validation">IAM-Validation on GitHub</a></p>'
            f'<p class="sub">{E(T["iamv_author"])}</p></main></body></html>\n')
if __name__ == "__main__":
    if sys.argv[1] == "--check":
        s = page(); assert "IAMCell" in s and 'href="read/"' in s; print("build_home: landing page checks pass"); sys.exit(0)
    open(os.path.join(sys.argv[1], "index.html"), "w", encoding="utf-8").write(page()); print("build_home: landing page written")
