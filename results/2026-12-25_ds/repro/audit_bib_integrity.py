#!/usr/bin/env python3
"""Read-only integrity audit of paper/latex/main_8.tex bibliography.

Reads ONLY via `git show` from origin/claude/2026-12-22-paper:
  - paper/latex/main_8.tex
  - paper/latex/references.bib (symlink -> resolved relative target, here paper/references.bib)
Never modifies paper/ and never reads data branches.

Checks: all citation keys exist in .bib; no duplicate keys; unused entries listed; valid year/URL/DOI formats;
no raw local paths or potential de-anonymisation strings (emails, home paths, non-anonymous manuscript author
fields). Writes results/2026-12-25_ds/repro/BIB_INTEGRITY.md by default. Exit 0 iff no critical issues
(warnings are reported separately).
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
OUT = pathlib.Path(__file__).resolve().parent / "BIB_INTEGRITY.md"
PAPER_REF = "origin/claude/2026-12-22-paper"
TEX_PATH = "paper/latex/main_8.tex"
BIB_LINK = "paper/latex/references.bib"
MAX_YEAR = 2026

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
ABS_PATH_RE = re.compile(
    r"(?<![\w.])(?:/(?:home|Users|mnt|media|tmp|var|opt|private|root|srv)/[^\s{}\"'`]+"
    r"|[A-Za-z]:\\(?:Users|Documents|Desktop|Projects|home)\\[^\s{}\"'`]+"
    r"|file://[^\s{}\"'`]+)"
)
REL_PATH_RE = re.compile(
    r"(?<![\w/.-])(?:paper|scripts|results|release|notebooks|python|data|figures|tests)/[A-Za-z0-9_./*-]+"
)
CITE_RE = re.compile(r"\\(cite[a-zA-Z]*)\*?\s*(?:\[[^\]]*\]\s*){0,2}\{([^{}]*)\}")
URGENT_ANON_RE = re.compile(r"\\(email|affiliation|institute|address|orcid|thanks)\b")
YEAR_RE = re.compile(r"^\d{4}$")
URL_RE = re.compile(r"^https?://[^\s{}]+$")
DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s{}]+$")


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def strip_tex_comments(text: str) -> str:
    out = []
    for line in text.splitlines(keepends=True):
        cut = len(line)
        i = 0
        while i < len(line):
            if line[i] == "%":
                bs = 0
                k = i - 1
                while k >= 0 and line[k] == "\\":
                    bs += 1
                    k -= 1
                if bs % 2 == 0:
                    cut = i
                    break
            i += 1
        nl = "\n" if line.endswith("\n") else ""
        out.append(line[:cut] + nl)
    return "".join(out)


def parse_bib(text: str) -> tuple[list[dict], list[str], list[str]]:
    entries = []
    dup = []
    skipped = []
    seen = {}
    pos = 0
    n = len(text)
    while pos < n:
        m = re.search(r"@([A-Za-z]+)\s*\{", text[pos:])
        if not m:
            break
        typ = m.group(1).lower()
        start = pos + m.end() - 1  # at '{'
        depth = 0
        i = start
        while i < n:
            ch = text[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i >= n:
            break
        body = text[start + 1:i]
        pos = i + 1
        if typ in ("comment", "string", "preamble"):
            skipped.append(typ)
            continue
        comma = body.find(",")
        if comma < 0:
            continue
        key = body[:comma].strip()
        fields_src = body[comma + 1:]
        fields = parse_fields(fields_src)
        if key in seen:
            dup.append(key)
        seen[key] = True
        entries.append(dict(key=key, type=typ, fields=fields))
    return entries, dup, skipped


def parse_fields(s: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    i, n = 0, len(s)
    while i < n:
        while i < n and s[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        if s[i] == "%":
            nl = s.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        m = re.match(r"[A-Za-z][A-Za-z0-9_-]*", s[i:])
        if not m:
            i += 1
            continue
        name = m.group(0).lower()
        i += m.end()
        while i < n and s[i] in " \t\r\n":
            i += 1
        if i >= n or s[i] != "=":
            continue
        i += 1
        while i < n and s[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        if s[i] == "{":
            depth = 0
            j = i
            while j < n:
                if s[j] == "\\":
                    j += 2
                    continue
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            val = s[i + 1:j]
            i = min(n, j + 1)
        elif s[i] == '"':
            j = i + 1
            depth = 0
            buf = []
            while j < n:
                if s[j] == "{" and depth >= 0:
                    depth += 1
                elif s[j] == "}" and depth > 0:
                    depth -= 1
                elif s[j] == '"' and depth == 0:
                    break
                buf.append(s[j])
                j += 1
            val = "".join(buf)
            i = min(n, j + 1)
        else:
            j = i
            while j < n and s[j] not in ",\r\n":
                j += 1
            val = s[i:j].strip()
            i = j
        fields[name] = val.strip()
    return fields


def resolve_bib(link_content: str) -> tuple[str, str]:
    if "@" in link_content or "\n" in link_content.strip() and len(link_content) > 200:
        return BIB_LINK, link_content
    target = posixpath.normpath(posixpath.join(posixpath.dirname(BIB_LINK), link_content.strip()))
    return target, git("show", f"{PAPER_REF}:{target}")


def _comment_pos(line: str) -> int:
    for i, ch in enumerate(line):
        if ch == "%":
            bs = 0
            k = i - 1
            while k >= 0 and line[k] == "\\":
                bs += 1
                k -= 1
            if bs % 2 == 0:
                return i
    return -1


def line_hits(text: str, regex: re.Pattern, comments_only: bool = False) -> list[dict]:
    hits = []
    for lineno, line in enumerate(text.splitlines(), 1):
        cp = _comment_pos(line) if comments_only else -1
        for m in regex.finditer(line):
            if comments_only and not (cp >= 0 and m.start() > cp):
                continue
            hits.append(dict(line=lineno, text=m.group(0), snippet=line.strip()[:180]))
    return hits


def audit() -> dict:
    paper_sha = git("rev-parse", PAPER_REF).strip()
    tex = git("show", f"{PAPER_REF}:{TEX_PATH}")
    link_content = git("show", f"{PAPER_REF}:{BIB_LINK}")
    bib_path, bib = resolve_bib(link_content)
    entries, dups, skipped = parse_bib(bib)
    bib_keys = [e["key"] for e in entries]
    key_set = set(bib_keys)

    # citations (strip comments, preserve line numbers)
    active_tex = strip_tex_comments(tex)
    cite_occurrences: dict[str, int] = {}
    cite_commands: dict[str, int] = {}
    malformed = []
    for m in CITE_RE.finditer(active_tex):
        cmd = "\\" + m.group(1)
        cite_commands[cmd] = cite_commands.get(cmd, 0) + 1
        raw = m.group(2)
        keys = [k.strip() for k in raw.split(",") if k.strip()]
        if not keys:
            malformed.append(dict(line=active_tex.count("\n", 0, m.start()) + 1, text=m.group(0)))
        for k in keys:
            cite_occurrences[k] = cite_occurrences.get(k, 0) + 1
    missing = sorted(k for k in cite_occurrences if k not in key_set)
    unused = sorted(k for k in key_set if k not in cite_occurrences)

    # years
    year_bad = []
    year_warn = []
    all_years = []
    for e in entries:
        y = e["fields"].get("year", "").strip().strip("{}\"").strip()
        all_years.append(y)
        if not YEAR_RE.match(y):
            year_bad.append(dict(key=e["key"], value=y, why="not a 4-digit year"))
        elif not (1900 <= int(y) <= MAX_YEAR):
            year_bad.append(dict(key=e["key"], value=y, why=f"outside 1900..{MAX_YEAR}"))
        m = re.search(r"-(19\d\d|20\d\d)(?:-|$)", e["key"])
        if m and YEAR_RE.match(y) and m.group(1) != y:
            year_warn.append(dict(key=e["key"], value=y, key_year=m.group(1),
                                  why="year in key suffix differs from year field"))

    # URLs / DOIs
    url_bad, doi_bad, no_url_doi = [], [], []
    n_url = n_doi = 0
    for e in entries:
        f = e["fields"]
        if "url" in f:
            n_url += 1
            v = f["url"].strip()
            if not URL_RE.match(v):
                url_bad.append(dict(key=e["key"], value=v))
        if "doi" in f:
            n_doi += 1
            v = f["doi"].strip()
            if not DOI_RE.match(v):
                doi_bad.append(dict(key=e["key"], value=v))
        if "url" not in f and "doi" not in f:
            no_url_doi.append(e["key"])

    # anonymity / raw paths / emails
    email_raw = line_hits(tex, EMAIL_RE) + line_hits(bib, EMAIL_RE)
    abs_paths = ([dict(src="main_8.tex", **h) for h in line_hits(tex, ABS_PATH_RE)]
                 + [dict(src=bib_path, **h) for h in line_hits(bib, ABS_PATH_RE)])
    rel_paths = ([dict(src="main_8.tex", **h) for h in line_hits(tex, REL_PATH_RE, comments_only=True)]
                 + [dict(src=bib_path, **h) for h in line_hits(bib, REL_PATH_RE, comments_only=True)])
    # dedupe identical (src, line, text)
    seen = set()
    rel_unique = []
    for h in rel_paths:
        k = (h["src"], h["line"], h["text"])
        if k not in seen:
            seen.add(k)
            rel_unique.append(h)
    author_fields = []
    for m in re.finditer(r"\\author\s*\{(.*?)\}\s*(?=\n|$)", active_tex, re.S):
        val = " ".join(m.group(1).split())
        author_fields.append(dict(line=active_tex.count("\n", 0, m.start()) + 1, value=val,
                                  anonymous=("anonymous" in val.lower())))
    anon_cmds = []
    for m in URGENT_ANON_RE.finditer(active_tex):
        # find optional brace argument
        rest = active_tex[m.end():m.end() + 240]
        mm = re.match(r"\s*\{([^{}]*)\}", rest)
        if mm and mm.group(1).strip():
            anon_cmds.append(dict(line=active_tex.count("\n", 0, m.start()) + 1,
                                  cmd="\\" + m.group(1), value=mm.group(1).strip()[:120]))
    non_anon_authors = [a for a in author_fields if not a["anonymous"]]
    has_anon_author = bool(author_fields) and not non_anon_authors
    critical = []
    if missing:
        critical.append(f"missing citation keys in bib: {len(missing)}")
    if dups:
        critical.append(f"duplicate bib keys: {len(dups)}")
    if year_bad:
        critical.append(f"invalid years: {len(year_bad)}")
    if url_bad:
        critical.append(f"invalid URLs: {len(url_bad)}")
    if doi_bad:
        critical.append(f"invalid DOIs: {len(doi_bad)}")
    if email_raw:
        critical.append(f"email-like strings: {len(email_raw)}")
    if abs_paths:
        critical.append(f"absolute local paths: {len(abs_paths)}")
    if non_anon_authors:
        critical.append(f"non-anonymous \\author fields: {len(non_anon_authors)}")
    if not has_anon_author:
        critical.append("manuscript author field is not Anonymous")
    if anon_cmds:
        critical.append(f"author-identifying LaTeX commands: {len(anon_cmds)}")
    warnings = []
    if rel_unique:
        rel_lines = len({(h["src"], h["line"]) for h in rel_unique})
        warnings.append(f"відносні внутрішні шляхи в коментарях: {len(rel_unique)} згадок у {rel_lines} рядках")
    if year_warn:
        warnings.append(f"рік у суфіксі ключа != year: {len(year_warn)}")
    if skipped:
        warnings.append(f"пропущено службових @-блоків: {len(skipped)}")
    if no_url_doi:
        warnings.append(f"записи без URL/DOI: {len(no_url_doi)}")
    return dict(paper_sha=paper_sha, tex_path=TEX_PATH, bib_link=BIB_LINK, bib_path=bib_path,
                n_entries=len(entries), n_unique=len(set(bib_keys)), n_dup=len(dups), dups=dups,
                n_cite_unique=len(cite_occurrences), n_cite_occ=sum(cite_occurrences.values()),
                cite_commands=cite_commands, missing=missing, malformed=malformed, unused=unused,
                years=dict(min=min(all_years) if all_years else None, max=max(all_years) if all_years else None,
                           bad=year_bad, warn=year_warn),
                urls=dict(count=n_url, bad=url_bad), dois=dict(count=n_doi, bad=doi_bad),
                no_url_doi=no_url_doi, emails=email_raw, abs_paths=abs_paths, rel_paths=rel_unique,
                author_fields=author_fields, non_anon_authors=non_anon_authors, anon_cmds=anon_cmds,
                skipped=skipped, critical=critical, warnings=warnings)


def render(r: dict) -> str:
    L = []
    L.append("# Цілісність бібліографії `main_8.tex` (read-only аудит)\n")
    L.append(f"Дата: {datetime.date.today().isoformat()}. Гілка: `agent2/2026-12-25-ds`. "
             f"Скрипт: `results/2026-12-25_ds/repro/audit_bib_integrity.py`.\n")
    L.append(f"Джерело (лише `git show`, read-only): `{PAPER_REF}` @ `{r['paper_sha']}`.\n")
    L.append(f"- `{r['tex_path']}`;\n"
             f"- `{r['bib_link']}` — символічне посилання; реальний файл `{r['bib_path']}`.\n")
    L.append("Команда: `python3 results/2026-12-25_ds/repro/audit_bib_integrity.py`.\n")
    L.append("## Підсумок\n")
    L.append(f"- **Критичних розбіжностей: {len(r['critical'])}**"
             + ("" if not r["critical"] else ": " + "; ".join(r["critical"])) + ".")
    L.append(f"- **Попереджень: {len(r['warnings'])}**"
             + ("" if not r["warnings"] else ": " + "; ".join(r["warnings"])) + ".")
    L.append(f"- Записів `.bib`: **{r['n_entries']}** (унікальних {r['n_unique']}, дублікатів {r['n_dup']}).")
    L.append(f"- Ключів цитування: **{r['n_cite_unique']}** унікальних, **{r['n_cite_occ']}** входжень "
             f"({', '.join(f'`{k}` {v}' for k, v in sorted(r['cite_commands'].items()))}).")
    L.append(f"- Відсутніх у `.bib` ключів: **{len(r['missing'])}**; невикористаних записів: **{len(r['unused'])}**.")
    L.append(f"- Роки: {r['years']['min']}–{r['years']['max']}, невалідних {len(r['years']['bad'])}.")
    L.append(f"- URL: {r['urls']['count']} (невалідних {len(r['urls']['bad'])}); "
             f"DOI: {r['dois']['count']} (невалідних {len(r['dois']['bad'])}).")
    L.append(f"- Анонімність: email-рядків {len(r['emails'])}, абсолютних шляхів {len(r['abs_paths'])}, "
             f"\\author не-анонімних {len(r['non_anon_authors'])}, "
             f"ідентифікуючих команд {len(r['anon_cmds'])}.\n")

    L.append("## 1. Цитування ↔ `.bib`\n")
    L.append(f"Відсутні ключі: {('`' + '`, `'.join(r['missing']) + '`') if r['missing'] else '**немає**'}.")
    L.append("Порожні/неналежні команди цитування: "
             + ("**немає**" if not r["malformed"] else str(r["malformed"])) + ".\n")
    L.append("## 2. Дублікати ключів\n")
    L.append("**Немає**." if not r["dups"] else "Дублікати: " + ", ".join(r["dups"]) + ".")
    L.append("")
    L.append("## 3. Невикористані записи `.bib`\n")
    L.append(f"Усього **{len(r['unused'])}** записів не цитуються в `main_8.tex` (це нормально для спільної "
             "бібліотеки; список для рішення збирача/автора):\n")
    if r["unused"]:
        for k in r["unused"]:
            L.append(f"- `{k}`")
    else:
        L.append("- немає")
    L.append("")
    L.append("## 4. Формати років, URL, DOI\n")
    L.append(f"- Роки: усі {r['n_entries']} записів мають 4-цифровий рік у діапазоні 1900–{MAX_YEAR}; "
             f"невалідних: {len(r['years']['bad'])}.")
    if r["years"]["bad"]:
        for x in r["years"]["bad"]:
            L.append(f"  - `{x['key']}`: `{x['value']}` — {x['why']}")
    if r["years"]["warn"]:
        L.append("- Попередження (не помилка): рік у суфіксі ключа не збігається з полем `year`:")
        for x in r["years"]["warn"]:
            L.append(f"  - `{x['key']}`: `year={x['value']}`, суфікс ключа `{x['key_year']}`.")
    else:
        L.append("- Рік у суфіксі ключа не збігається з полем `year`: **0** "
                 "(у paper@6116f648 ключ перейменовано `li-etal-2026-kvmix` → `li-etal-2025-kvmix`).")
    L.append(f"- URL: перевірено {r['urls']['count']} за шаблоном `https?://…` без пробілів/дужок; "
             f"невалідних: {len(r['urls']['bad'])}.")
    for x in r["urls"]["bad"]:
        L.append(f"  - `{x['key']}`: `{x['value']}`")
    L.append(f"- DOI: перевірено {r['dois']['count']} за шаблоном `10.xxxx/…`; "
             f"невалідних: {len(r['dois']['bad'])}.")
    for x in r["dois"]["bad"]:
        L.append(f"  - `{x['key']}`: `{x['value']}`")
    L.append(f"- Записи без URL або DOI: {len(r['no_url_doi'])}"
             + ("" if not r["no_url_doi"] else " (" + ", ".join(f"`{k}`" for k in r["no_url_doi"]) + ")") + ".\n")
    L.append("## 5. Анонімність і сирі локальні шляхи\n")
    L.append(f"- Email-подібні рядки в `main_8.tex` і `.bib`: **{len(r['emails'])}**.")
    for x in r["emails"]:
        L.append(f"  - {x['src']}:{x['line']}: `{x['text']}`")
    L.append(f"- Абсолютні домашні/локальні шляхи (`/home/…`, `/Users/…`, `C:\\…`, `file://…`): "
             f"**{len(r['abs_paths'])}**.")
    for x in r["abs_paths"]:
        L.append(f"  - {x['src']}:{x['line']}: `{x['text']}`")
    auth_txt = "; ".join(f"`{a['value']}` (рядок {a['line']}, анонімно: {'так' if a['anonymous'] else 'НІ'})"
                         for a in r["author_fields"]) or "поле \\author не знайдено"
    L.append(f"- Поле `\\author` рукопису: {auth_txt}.")
    if r["non_anon_authors"]:
        for a in r["non_anon_authors"]:
            L.append(f"  - НЕАНОНІМНЕ ім'я автора (рядок {a['line']}): `{a['value']}`")
    L.append(f"- Ідентифікуючі команди (`\\email`, `\\affiliation`, `\\institute`, `\\address`, `\\orcid`, "
             f"`\\thanks` з непорожнім аргументом): **{len(r['anon_cmds'])}**.")
    for x in r["anon_cmds"]:
        L.append(f"  - рядок {x['line']}: `{x['cmd']}{{{x['value']}}}`")
    L.append("- Автори в записах `.bib` — це метадані цитованих робіт (не автори рукопису); їх не анонімізують.\n")
    if r["rel_paths"]:
        rel_lines = len({(h["src"], h["line"]) for h in r["rel_paths"]})
        L.append("### Попередження: відносні внутрішні шляхи в тек/коментарях\n")
        L.append(f"Згадок: {len(r['rel_paths'])} у {rel_lines} рядках джерел.\n")
        L.append("Це не абсолютні домашні шляхи й не рендериться в PDF (лише рядки коментарів `%`), "
                 "але в review-версії джерела лишаються посилання на внутрішню структуру проєкту; "
                 "варто прибрати перед публікацією source. Звичайні `\\includegraphics{figures/...}` "
                 "у тексті не входять до цього списку.\n")
        for x in r["rel_paths"]:
            L.append(f"- `{x['src']}:{x['line']}`: `{x['text']}` — _{x['snippet']}_")
    else:
        L.append("- Відносних внутрішніх шляхів у джерелах немає.\n")
    L.append("")
    L.append("## Висновок\n")
    if r["critical"]:
        L.append("Є критичні проблеми цілісності бібліографії/анонімності — див. підсумок і розділи вище.")
    else:
        L.append("Критичних проблем немає: усі ключі цитування є в `.bib`, дублікатів немає, роки/URL/DOI "
                 "валідні, email/абсолютних шляхів/незведених імен авторів рукопису немає. "
                 + (("Попередження: " + "; ".join(r["warnings"]) + " — не впливають на рендер PDF, "
                     "але їх варто врахувати перед публікацією джерел.")
                    if r["warnings"] else "Попереджень немає."))
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    r = audit()
    report = render(r)
    pathlib.Path(a.out).write_text(report, encoding="utf-8")
    print(f"bib entries={r['n_entries']} duplicates={r['n_dup']} cite_keys={r['n_cite_unique']} "
          f"missing={len(r['missing'])} unused={len(r['unused'])} year_bad={len(r['years']['bad'])} "
          f"url_bad={len(r['urls']['bad'])} doi_bad={len(r['dois']['bad'])} "
          f"email={len(r['emails'])} abs_paths={len(r['abs_paths'])} rel_path_lines={len(r['rel_paths'])} "
          f"non_anon_authors={len(r['non_anon_authors'])}")
    print(f"critical={len(r['critical'])} warnings={len(r['warnings'])}")
    print("wrote", a.out)
    return 0 if not r["critical"] else 1


if __name__ == "__main__":
    sys.exit(main())
