#!/usr/bin/env python3
"""Read-only hygiene scanner for the public source tree paper/latex/ + references.bib.

Reads ONLY via `git show` from origin/claude/2026-12-22-paper and never modifies paper/.
Checks:
  - `%` comments in .tex/.bib with internal paths or working notes (TODO/FIXME/Ge1/D-A);
  - nonexistent \\includegraphics targets across all .tex files in paper/latex/;
  - files in paper/latex/ not referenced from main_8.tex (and also reports references from main.tex);
  - potential leaks: emails, absolute local paths, non-anonymous \\author / identifying LaTeX commands,
    repository/owner name mentions.
Writes results/2026-12-25_ds/repro/PAPER_HYGIENE.md by default. Exit 0 if no critical leak/missing include,
1 otherwise (comment/unused-file findings are warnings).
"""
from __future__ import annotations

import argparse
import datetime
import pathlib
import posixpath
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = pathlib.Path(__file__).resolve().parent / "PAPER_HYGIENE.md"
PAPER_REF = "origin/claude/2026-12-22-paper"
LATEX_DIR = "paper/latex"
ENTRY_MAIN = "paper/latex/main_8.tex"
ENTRY_SHORT = "paper/latex/main.tex"

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
ABS_PATH_RE = re.compile(
    r"(?<![\w.])(?:/(?:home|Users|mnt|media|tmp|var|opt|private|root|srv)/[^\s{}\"'`]+"
    r"|[A-Za-z]:\\(?:Users|Documents|Desktop|Projects|home)\\[^\s{}\"'`]+"
    r"|file://[^\s{}\"'`]+)"
)
INTERNAL_PATH_RE = re.compile(
    r"(?<![\w/.-])(?:paper|scripts|results|release|notebooks|python|data|figures|tests)/[A-Za-z0-9_./*-]+"
)
TODO_RE = re.compile(r"\b(?:TODO|FIXME)\b", re.I)
GE_RE = re.compile(r"\bGe\d+[a-z]?\b")
_DA_ = re.compile(r"\bD-A\d+\b")
OWNER_RE = re.compile(r"\b(?:catdlia|illia|tenzo)\b", re.I)
GRAPHICS_RE = re.compile(r"\\includegraphics\*?(?:\[[^\]]*\])?\{([^{}]+)\}")
INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^{}]+)\}")
BIB_RE = re.compile(r"\\bibliography\s*\{([^{}]+)\}")
BST_RE = re.compile(r"\\bibliographystyle\s*\{([^{}]+)\}")
PKG_RE = re.compile(r"\\usepackage(?:\[[^\]]*\])?\s*\{([^{}]+)\}")
CLS_RE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\s*\{([^{}]+)\}")
ANON_AUTHOR_RE = re.compile(r"\\author\s*\{(.*?)\}\s*(?=\n|$)", re.S)
IDENT_CMD_RE = re.compile(r"\\(email|affiliation|institute|address|orcid|thanks)\b")


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def split_comment(line: str) -> tuple[str, str | None]:
    for i, ch in enumerate(line):
        if ch == "%":
            bs = 0
            k = i - 1
            while k >= 0 and line[k] == "\\":
                bs += 1
                k -= 1
            if bs % 2 == 0:
                return line[:i], line[i + 1:]
    return line, None


def unescape_tex(s: str) -> str:
    return s.replace("\\_", "_").replace("\\%", "%").replace("\\&", "&").replace("\\#", "#")


def list_tree(ref: str, prefix: str = "paper") -> list[dict]:
    out = git("ls-tree", "-r", "-z", ref, prefix)
    items = []
    for rec in out.split("\0"):
        if not rec.strip():
            continue
        meta, path = rec.split("\t", 1)
        mode, typ, sha = meta.split()
        items.append(dict(mode=mode, type=typ, sha=sha, path=path))
    return items


def load_files(ref: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return (texts {path: content}, notes {path: link target note}); skips binary figures."""
    items = list_tree(ref, "paper")
    paths_all = {it["path"] for it in items}
    texts, notes = {}, {}
    for it in items:
        p = it["path"]
        if not p.startswith(LATEX_DIR + "/") and p != "paper/references.bib":
            continue
        if p.endswith((".pdf", ".png", ".jpg", ".jpeg")):
            continue
        try:
            content = git("show", f"{ref}:{p}")
        except Exception:
            continue
        if it["mode"] == "120000":
            target = posixpath.normpath(posixpath.join(posixpath.dirname(p), content.strip()))
            notes[p] = target
            try:
                content = git("show", f"{ref}:{target}")
            except Exception:
                content = ""
            texts[p] = content
            if target in paths_all:
                texts[target] = content
        elif "\x00" not in content[:4096]:
            texts[p] = content
    return texts, notes


def resolve_target(target: str, paths_all: set[str]) -> str | None:
    t = unescape_tex(target).strip().strip('"')
    if t.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", t):
        return None
    rel = posixpath.normpath(posixpath.join(LATEX_DIR, t))
    cands = [rel]
    if not posixpath.splitext(t)[1]:
        cands += [rel + ext for ext in (".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg")]
    else:
        cands += [rel + ext for ext in (".pdf", ".png")]
    for c in cands:
        if c in paths_all:
            return c
    return None


def collect_used(entry: str, texts: dict[str, str], paths_all: set[str]) -> set[str]:
    used = set()
    seen = set()
    queue = [entry]
    while queue:
        p = queue.pop(0)
        if p in seen or p not in texts:
            continue
        seen.add(p)
        used.add(p)
        text = texts[p]
        for m in INPUT_RE.finditer(text):
            for raw in m.group(1).split(","):
                raw = raw.strip()
                if not raw:
                    continue
                rel = posixpath.normpath(posixpath.join(posixpath.dirname(p), raw))
                cands = [rel, rel + ".tex"] if not posixpath.splitext(raw)[1] else [rel]
                for c in cands:
                    if c in paths_all:
                        used.add(c)
                        queue.append(c)
                        break
        for m in GRAPHICS_RE.finditer(text):
            r = resolve_target(m.group(1), paths_all)
            if r:
                used.add(r)
        for m in BIB_RE.finditer(text):
            for name in [x.strip() for x in m.group(1).split(",") if x.strip()]:
                rel = posixpath.normpath(posixpath.join(posixpath.dirname(p), name + ".bib"))
                if rel in paths_all:
                    used.add(rel)
                elif rel in texts:
                    used.add(rel)
        for m in BST_RE.finditer(text):
            rel = posixpath.normpath(posixpath.join(posixpath.dirname(p), m.group(1).strip() + ".bst"))
            if rel in paths_all:
                used.add(rel)
        for m in PKG_RE.finditer(text):
            for pkg in [x.strip() for x in m.group(1).split(",") if x.strip()]:
                rel = posixpath.normpath(posixpath.join(posixpath.dirname(p), pkg + ".sty"))
                if rel in paths_all:
                    used.add(rel)
        for m in CLS_RE.finditer(text):
            rel = posixpath.normpath(posixpath.join(posixpath.dirname(p), m.group(1).strip() + ".cls"))
            if rel in paths_all:
                used.add(rel)
    return used


def scan() -> dict:
    ref_sha = git("rev-parse", PAPER_REF).strip()
    items = list_tree(PAPER_REF, "paper")
    paths_all = {it["path"] for it in items}
    latex_items = [it for it in items if it["path"].startswith(LATEX_DIR + "/")]
    texts, notes = load_files(PAPER_REF)

    # 1. comments with paths or notes (only .tex and .bib under paper/latex, plus references.bib)
    comment_findings = []
    total_comment_lines = 0
    for p in sorted(texts):
        if not (p.startswith(LATEX_DIR + "/") or p == "paper/references.bib"):
            continue
        if not (p.endswith((".tex", ".bib"))):
            continue
        for lineno, line in enumerate(texts[p].splitlines(), 1):
            _code, comment = split_comment(line)
            if comment is None:
                continue
            total_comment_lines += 1
            cats = []
            if INTERNAL_PATH_RE.search(comment) or ABS_PATH_RE.search(comment):
                cats.append("шлях")
            if TODO_RE.search(comment):
                cats.append("TODO/FIXME")
            if GE_RE.search(comment):
                cats.append("Ge")
            if _DA_.search(comment):
                cats.append("D-A")
            if cats:
                comment_findings.append(dict(file=p, line=lineno, cats=cats,
                                             comment=comment.strip()[:220]))

    # 2. includegraphics existence across all .tex files
    graphics = []
    missing_graphics = []
    for p in sorted(texts):
        if not p.endswith(".tex"):
            continue
        for lineno, line in enumerate(texts[p].splitlines(), 1):
            for m in GRAPHICS_RE.finditer(line):
                target = unescape_tex(m.group(1)).strip()
                resolved = resolve_target(m.group(1), paths_all)
                rec = dict(file=p, line=lineno, target=target, resolved=resolved)
                graphics.append(rec)
                if resolved is None:
                    missing_graphics.append(rec)

    # 3. files in paper/latex not referenced by main_8.tex (and compare with main.tex)
    used_main = collect_used(ENTRY_MAIN, texts, paths_all)
    used_short = collect_used(ENTRY_SHORT, texts, paths_all)
    latex_paths = sorted(it["path"] for it in latex_items)
    unused = [p for p in latex_paths if p not in used_main]
    unused_notes = {}
    for p in unused:
        if p == ENTRY_SHORT:
            unused_notes[p] = "альтернативна коротка версія (4 сторінки), не входить у main_8.tex"
        elif p in used_short:
            unused_notes[p] = "використовується лише main.tex"
        elif p.endswith((".png",)) and (p[:-4] + ".pdf") in used_main:
            unused_notes[p] = "компаньйон PNG до використаного PDF; \\includegraphics без розширення бере .pdf"
        elif p.endswith(".bst"):
            unused_notes[p] = "стиль bst; у main_8.tex \\bibliographystyle не задано явно (acl.sty/шаблон)"
        elif p.endswith(".md"):
            unused_notes[p] = "документація/шаблон, не входить у збірку"
        elif p.startswith("paper/latex/generated/"):
            unused_notes[p] = "згенерований файл для інших розділів/версій, не підключений у main_8.tex"
        elif p.startswith("paper/latex/figures/"):
            unused_notes[p] = "рисунок не використовується в main_8.tex (можливо, для іншої версії)"
        else:
            unused_notes[p] = "не знайдено посилання з main_8.tex"
    used_notes = {}
    for p in sorted(used_main):
        if p == "paper/latex/references.bib" and p in notes:
            used_notes[p] = f"симлінк -> {notes[p]}"
        elif p.endswith(".sty"):
            used_notes[p] = "через \\usepackage"

    # 4. potential leaks in all text files under paper/latex + references.bib
    emails, abs_paths, owner_hits, authors, ident_hits = [], [], [], [], []
    for p in sorted(texts):
        if not (p.startswith(LATEX_DIR + "/") or p == "paper/references.bib"):
            continue
        for lineno, line in enumerate(texts[p].splitlines(), 1):
            for m in EMAIL_RE.finditer(line):
                emails.append(dict(file=p, line=lineno, text=m.group(0), snippet=line.strip()[:180]))
            for m in ABS_PATH_RE.finditer(line):
                abs_paths.append(dict(file=p, line=lineno, text=m.group(0), snippet=line.strip()[:180]))
            for m in OWNER_RE.finditer(line):
                owner_hits.append(dict(file=p, line=lineno, text=m.group(0), snippet=line.strip()[:180]))
    if ENTRY_MAIN in texts:
        for m in ANON_AUTHOR_RE.finditer(texts[ENTRY_MAIN]):
            val = " ".join(m.group(1).split())
            authors.append(dict(file=ENTRY_MAIN, line=texts[ENTRY_MAIN].count("\n", 0, m.start()) + 1,
                                value=val, anonymous=("anonymous" in val.lower())))
        for m in IDENT_CMD_RE.finditer(texts[ENTRY_MAIN]):
            rest = texts[ENTRY_MAIN][m.end():m.end() + 240]
            mm = re.match(r"\s*\{([^{}]*)\}", rest)
            if mm and mm.group(1).strip():
                ident_hits.append(dict(file=ENTRY_MAIN,
                                       line=texts[ENTRY_MAIN].count("\n", 0, m.start()) + 1,
                                       cmd="\\" + m.group(1), value=mm.group(1).strip()[:120]))

    non_anon = [a for a in authors if not a["anonymous"]]
    critical = []
    if missing_graphics:
        critical.append(f"відсутні \\includegraphics: {len(missing_graphics)}")
    if abs_paths:
        critical.append(f"абсолютні локальні шляхи: {len(abs_paths)}")
    if non_anon:
        critical.append(f"неанонімні \\author: {len(non_anon)}")
    if ident_hits:
        critical.append(f"ідентифікуючі команди: {len(ident_hits)}")
    manuscript_emails = [e for e in emails if not e["file"].endswith("UPSTREAM_ACL_README.md")]
    if manuscript_emails:
        critical.append(f"email у файлах рукопису: {len(manuscript_emails)}")
    critical += []
    warnings = []
    if comment_findings:
        warnings.append(f"коментарі з внутрішніми шляхами/примітками: {len(comment_findings)}")
    if unused:
        warnings.append(f"файли paper/latex/, не задіяні з main_8.tex: {len(unused)}")
    if owner_hits:
        warnings.append(f"згадки назви власника/репозиторію: {len(owner_hits)}")
    if emails and not manuscript_emails:
        warnings.append(f"email лише в UPSTREAM_ACL_README.md: {len(emails)}")
    return dict(ref_sha=ref_sha, n_latex_files=len(latex_paths), texts_files=sorted(texts),
                total_comment_lines=total_comment_lines, comment_findings=comment_findings,
                graphics=graphics, missing_graphics=missing_graphics,
                used_main=sorted(used_main), used_short=sorted(used_short), unused=unused,
                unused_notes=unused_notes, used_notes=used_notes, notes=notes,
                emails=emails, abs_paths=abs_paths, owner_hits=owner_hits,
                authors=authors, non_anon=non_anon, ident_hits=ident_hits,
                critical=critical, warnings=warnings)


def render(r: dict) -> str:
    L = []
    L.append("# Гігієна публічного source `paper/latex/` (read-only сканер)\n")
    L.append(f"Дата: {datetime.date.today().isoformat()}. Гілка: `agent2/2026-12-25-ds`. "
             "Скрипт: `results/2026-12-25_ds/repro/scan_paper_release_hygiene.py`.\n")
    L.append(f"Джерело (лише `git show`, read-only): `{PAPER_REF}` @ `{r['ref_sha']}`. "
             "`paper/` не редагувався.\n")
    L.append(f"Файлів у `paper/latex/`: {r['n_latex_files']}; проскановано текстових файлів (включно з "
             f"`references.bib` -> `paper/references.bib`): {len(r['texts_files'])}.\n")
    L.append("## Підсумок\n")
    L.append(f"- **Критичних проблем: {len(r['critical'])}**"
             + ("" if not r["critical"] else ": " + "; ".join(r["critical"])) + ".")
    L.append(f"- **Попереджень: {len(r['warnings'])}**"
             + ("" if not r["warnings"] else ": " + "; ".join(r["warnings"])) + ".")
    L.append(f"- Коментарів `%` усього в `.tex`/`.bib`: {r['total_comment_lines']}; "
             f"з внутрішніми шляхами/примітками: {len(r['comment_findings'])}.")
    L.append(f"- `\\includegraphics`: {len(r['graphics'])} посилань; неіснуючих: {len(r['missing_graphics'])}.")
    L.append(f"- Файлів `paper/latex/`, не задіяних із `main_8.tex`: **{len(r['unused'])}** "
             f"із {r['n_latex_files']}.")
    L.append(f"- Email: {len(r['emails'])} (у рукописі: {len([e for e in r['emails'] if not e['file'].endswith('UPSTREAM_ACL_README.md')])}); "
             f"абсолютних шляхів: {len(r['abs_paths'])}; неанонімних `\\author`: {len(r['non_anon'])}; "
             f"ідентифікуючих команд: {len(r['ident_hits'])}; згадок власника/репо: {len(r['owner_hits'])}.\n")

    L.append("## 1. Коментарі `%` із внутрішніми шляхами/примітками\n")
    L.append("Категорії: `шлях` — внутрішній/абсолютний шлях у коментарі; `TODO/FIXME`; `Ge` — посилання "
             "на рядки `numbers_short.md` (`Ge1`, `Ge15v`, ...); `D-A` — номер досліду. Коментарі не "
             "рендеряться в PDF, але лишаються в публічному `.tex` source; перед публікацією source їх варто "
             "прибрати або винести в окремий робочий файл.\n")
    if r["comment_findings"]:
        L.append("| Файл | Рядок | Категорії | Коментар |")
        L.append("|---|---|---|---|")
        for x in r["comment_findings"]:
            cmt = x["comment"].replace("|", "\\|")
            L.append(f"| `{x['file']}` | {x['line']} | {', '.join(x['cats'])} | `{cmt}` |")
    else:
        L.append("- немає")
    L.append("")

    L.append("## 2. Неіснуючі `\\includegraphics`\n")
    L.append(f"Перевірено {len(r['graphics'])} посилань у всіх `.tex` файлах `paper/latex/` "
             "(відносно `paper/latex/`, з добором розширень `.pdf/.png/.jpg/.jpeg/.eps/.svg`).\n")
    if r["missing_graphics"]:
        L.append("**Відсутні цілі:**\n")
        for x in r["missing_graphics"]:
            L.append(f"- `{x['file']}:{x['line']}`: `{x['target']}`")
    else:
        L.append("**Неіснуючих цілей немає** (0): усі рисунки, які згадує `.tex`, присутні в дереві.")
    L.append("")
    if r["graphics"]:
        L.append("Перевірені включення:\n")
        for x in r["graphics"]:
            L.append(f"- `{x['file']}:{x['line']}`: `{x['target']}` -> `{x['resolved']}`")
        L.append("")

    L.append("## 3. Невикористані файли в `paper/latex/` (відносно `main_8.tex`)\n")
    L.append("Використані з `main_8.tex` (рекурсивно `\\input`, `\\includegraphics`, `\\bibliography`, "
             "`\\bibliographystyle`, локальні `\\usepackage`):\n")
    for p in r["used_main"]:
        note = r["used_notes"].get(p, "")
        L.append(f"- `{p}`" + (f" — {note}" if note else ""))
    L.append(f"\nНе задіяні з `main_8.tex` ({len(r['unused'])}):\n")
    if r["unused"]:
        L.append("| Файл | Примітка | Задіяно в `main.tex`? |")
        L.append("|---|---|---|")
        for p in r["unused"]:
            short = "так" if p in r["used_short"] else "ні"
            L.append(f"| `{p}` | {r['unused_notes'].get(p, '')} | {short} |")
    else:
        L.append("- немає")
    L.append("")
    if r["notes"]:
        L.append("Симлінки в `paper/latex/`: " + "; ".join(f"`{k}` -> `{v}`" for k, v in r["notes"].items()) + ".\n")

    L.append("## 4. Потенційні витоки імен / email / шляхів\n")
    L.append(f"- Email-подібні рядки: **{len(r['emails'])}**.")
    for x in r["emails"]:
        L.append(f"  - `{x['file']}:{x['line']}`: `{x['text']}` — _{x['snippet']}_")
    L.append(f"- Абсолютні домашні/локальні шляхи (`/home/...`, `/Users/...`, `C:\\...`, `file://...`): "
             f"**{len(r['abs_paths'])}**.")
    for x in r["abs_paths"]:
        L.append(f"  - `{x['file']}:{x['line']}`: `{x['text']}`")
    L.append(f"- Згадки `catdlia` / `illia` / `tenzo`: **{len(r['owner_hits'])}**.")
    for x in r["owner_hits"]:
        L.append(f"  - `{x['file']}:{x['line']}`: `{x['text']}` — _{x['snippet']}_")
    if r["authors"]:
        auth_txt = "; ".join(f"`{a['value']}` (рядок {a['line']}, анонімно: {'так' if a['anonymous'] else 'НІ'})"
                             for a in r["authors"])
    else:
        auth_txt = "поля \\author не знайдено"
    L.append(f"- Поле `\\author` у `main_8.tex`: {auth_txt}.")
    L.append(f"- Ідентифікуючі команди (`\\email`, `\\affiliation`, `\\institute`, `\\address`, `\\orcid`, "
             f"`\\thanks` з непорожнім аргументом): **{len(r['ident_hits'])}**.")
    for x in r["ident_hits"]:
        L.append(f"  - `{x['file']}:{x['line']}`: `{x['cmd']}{{{x['value']}}}`")
    L.append("- Автори в `references.bib` — метадані цитованих робіт, не автори рукопису.\n")

    L.append("## Висновок\n")
    if r["critical"]:
        L.append("Є критичні проблеми гігієни публічного source — див. підсумок і розділи вище.")
    else:
        L.append("Критичних проблем немає: усі `\\includegraphics` існують, абсолютних локальних шляхів, "
                 "email у рукописі, неанонімних імен авторів чи ідентифікуючих команд немає. "
                 "Попередження стосуються коментарів `%` із робочими нотатками/внутрішніми шляхами, "
                 "невикористаних із `main_8.tex` файлів (альтернативна версія/майбутні рисунки/документація) "
                 "та стандартного email `support@softconf.com` у `UPSTREAM_ACL_README.md`; у PDF коментарі "
                 "не рендеряться, але перед публікацією source їх варто прибрати.")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    r = scan()
    report = render(r)
    pathlib.Path(a.out).write_text(report, encoding="utf-8")
    print(f"files={r['n_latex_files']} comments_with_notes={len(r['comment_findings'])} "
          f"graphics={len(r['graphics'])} missing_graphics={len(r['missing_graphics'])} "
          f"unused={len(r['unused'])} emails={len(r['emails'])} abs_paths={len(r['abs_paths'])} "
          f"non_anon_authors={len(r['non_anon'])} ident_cmds={len(r['ident_hits'])} owner_hits={len(r['owner_hits'])}")
    print(f"critical={len(r['critical'])} warnings={len(r['warnings'])}")
    print("wrote", a.out)
    return 0 if not r["critical"] else 1


if __name__ == "__main__":
    sys.exit(main())
