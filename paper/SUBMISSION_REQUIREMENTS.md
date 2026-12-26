# Submission Requirements: SlavicNLP 2027 @ EACL 2027

- **Verification date:** `2026-12-18`
- **Event:** The 11th Workshop on Slavic Natural Language Processing (**SlavicNLP 2027**), sponsored by SIGSLAV, co-located with **EACL 2027** (Athens, Greece, March 9–14, 2027; EACL Workshops page schedules SlavicNLP on **Sunday, March 14, 2027**). Hybrid presentation (remote/online presentation permitted per workshop site).

---

## 1. Official Primary Sources Checked

| Source | URL | Status |
|---|---|---|
| SlavicNLP 2027 Home & Call for Papers | `https://bsnlp.cs.helsinki.fi/call-for-papers.html` | Verified `2026-12-18` |
| SlavicNLP 2027 Important Dates | `https://bsnlp.cs.helsinki.fi/dates.html` | Verified `2026-12-18` |
| SlavicNLP 2027 OpenReview Direct Venue | `https://openreview.net/group?id=eacl.org/EACL/2027/Workshop/SlavicNLP` (API `api2.openreview.net/invitations`) | Verified `2026-12-18` |
| SlavicNLP 2027 OpenReview ARR Commitment | `https://openreview.net/group?id=eacl.org/EACL/2027/Workshop/SlavicNLP_ARR_Commitment` (API `api2.openreview.net/invitations`) | Verified `2026-12-18` |
| EACL 2027 Workshops Schedule | `https://2027.eacl.org/program/workshops/` | Verified `2026-12-18` |
| EACL 2027 Call for Papers | `https://2027.eacl.org/calls/papers/` | Verified `2026-12-18` |
| EACL 2027 Paper Integrity Policy | `https://2027.eacl.org/calls/paper-integrity-policy/` | Verified `2026-12-18` |
| ACLPUB Author Formatting Guidelines | `https://acl-org.github.io/ACLPUB/formatting.html` | Verified `2026-12-18` |
| ACL Rolling Review CFP & Author Checklist | `https://aclrollingreview.org/cfp`, `https://aclrollingreview.org/authorchecklist` | Verified `2026-12-18` |
| ACL Anonymity Policy Report (2024 update) | `https://www.aclweb.org/portal/content/report-acl-committee-anonymity-policy` | Verified `2026-12-18` |
| ACL Responsible NLP Checklist | `https://aclrollingreview.org/responsibleNLPresearch` | Verified `2026-12-18` |

---

## 2. Deadlines & Submission Platform

- **Submission Platform:** **OpenReview** (NOT Softconf START — the Softconf link in the HTML comments on the workshop homepage was from 2025; active 2027 links point to OpenReview):
  - Direct submission: `https://openreview.net/group?id=eacl.org/EACL/2027/Workshop/SlavicNLP`
  - Pre-reviewed ARR commitment: `https://openreview.net/group?id=eacl.org/EACL/2027/Workshop/SlavicNLP_ARR_Commitment`
- **All authors MUST have complete OpenReview profiles** prior to submission (validated via API `authors` parameter description).
- **OpenReview submission form fields (`SlavicNLP/-/Submission`):** `title`, `authors` (OpenReview profile IDs), `keywords`, `paper_type` (`Long`, `Short`, or `System Description`), `abstract` (max 5000 chars), `pdf`, `email_sharing`, `data_release`, `venue`, `venueid`.

| Milestone | Official CFP Website (`dates.html`) | OpenReview API `duedate` | Actionable Rule |
|---|---|---|---|
| **Direct paper submission** | **9 January 2027** | `2027-01-13T23:59:00 AoE` (`2027-01-14T11:59 UTC`) | **Treat 9 January 2027 (AoE) as hard deadline** — OpenReview shares one invitation `duedate` (`Jan 13 AoE`) with Shared Task papers unless organizers confirm an extension. |
| **Shared Task system papers** | **13 January 2027** | `2027-01-13T23:59:00 AoE` | Matches CFP. |
| **ARR commitment (Oct 2026 cycle or earlier)** | **16 January 2027** | `2027-01-16T11:59:00 AoE` (`2027-01-16T23:59 UTC`) | Note `11:59 AoE` (`23:59 UTC`) on OpenReview — earlier in the day than AoE midnight! |
| **Notification of acceptance** | **23 January 2027** | — | — |
| **Camera-ready papers due** | **30 January 2027** | — | Must submit **both LaTeX source and PDF**. |
| **Workshop date** | Week of 9–14 March 2027 (TBD on CFP) | EACL 2027 Workshops page lists **Sunday, 14 March 2027** | Check closer to camera-ready. |

---

## 3. Page Limits, Formatting & Mandatory Sections

- **Format & Templates:** Two-column **ACL Proceedings** format on **A4 paper** (`21 cm × 29.7 cm`, `aclpub` style files at `https://github.com/acl-org/acl-style-files` / Overleaf ACL template with `[review]` option for submission). Review submission is **PDF only** (centered page numbers + line-number ruler in `[review]`); camera-ready requires **both LaTeX and PDF** (no page numbers, no ruler, embedded fonts, hyperlinks `#000099`). Recommended pre-check tool: `aclpubcheck` (`https://github.com/acl-org/aclpubcheck`).
- **Page Limits:**
  - **Long papers** (original, unpublished, completed work): up to **8 pages** of main content at review (`9 pages` for camera-ready).
  - **Short papers** (focused contributions, WIP, resource/system demos, shared task papers): up to **4 pages** of main content at review (`5 pages` for camera-ready).
  - **References (SlavicNLP CFP nuance):** Workshop CFP specifies **maximum 2 pages for references** ("unless absolutely necessary") — stricter than ARR/ACLPUB's "unlimited references", so keep bibliography `<= 2 pages`!
  - **Appendices:** Allowed, **unlimited pages**, double-column format (except math-heavy proofs where single-column aids readability), placed after References in the same PDF. Reviewers are **not obliged** to read appendices; the main paper must be self-contained.
- **Limitations & Ethics Sections (note exact placement discrepancy!):**
  - **Limitations section:** **Required** under ACL/EACL/ARR guidelines (missing Limitations risks desk rejection); **must not** contain new experiments, figures, or analysis; **does not count** toward the 8/4-page content limit.
  - **Ethical Considerations section:** Optional (recommended heading `Ethical considerations` / `Ethics`); **does not count** toward page limit.
  - **Placement discrepancy to flag for final formatting:**
    - `bsnlp.cs.helsinki.fi/call-for-papers.html` writes: *"In addition, Limitations and Ethics sections can be added **after the references**."*
    - `ACLPUB` (`acl-org.github.io/ACLPUB/formatting.html`) and `ARR` specify: *"placed **after the conclusion section and before references**, without page breaks."*
    - *Practical guidance:* Confirm via `bsnlp@cs.helsinki.fi` or keep ACLPUB standard placement (`Conclusion -> Limitations -> Ethics -> References -> Appendices`) unless explicitly instructed otherwise; either way, clearly title the sections so chairs can verify content-page limits.

---

## 4. Anonymity, Preprints (arXiv), and Integrity Policies

- **Anonymity for Review:**
  - **Long papers:** **Double-blind (anonymous)** — omit author names/affiliations, avoid identifying self-citations ("We showed..." → third person), anonymize linked code/data repositories (e.g., Anonymous GitHub; no Dropbox/Google Drive tracking links), and omit Acknowledgements of people/grants during review (only AI-use disclosures if applicable).
  - **Short papers:** Workshop CFP explicitly states *"Short papers may be anonymous, but this is not required."* (Wait: if submitting via ARR commitment, ARR requires two-way anonymity for both long and short papers.)
- **arXiv / Preprint Policy during Review:**
  - Under the **ACL Anonymity Policy update (effective Feb 15, 2024)**, followed by EACL 2027 and ARR, **there is no anonymity period**: authors **may** post or discuss non-anonymous preprints (e.g., on arXiv) before or during peer review, while the submitted PDF itself must remain anonymized (for blind review). Note that ARR/ACL still cautions against over-publicizing under review and incentivizes anonymous preprints for best-paper / borderline tiebreakers.
  - SlavicNLP 2027 CFP additionally states: *"Overlap with previously published work should be clearly mentioned at the time of submission. The authors should indicate along with their submission whether the paper has been submitted elsewhere."*
- **EACL 2027 Paper Integrity Policies (apply across EACL 2027 / ARR):**
  1. **Unverifiable References (GPTZero check):** EACL 2027 runs automated bibliography verification (`GPTZero`) and manually audits flagged entries; **any unverifiable/hallucinated citation can trigger desk rejection plus a 2-year ban (EACL 2027 & 2028) for all authors**. Every citation must be verified directly against primary sources!
  2. **Thinly Sliced Contributions & Overlap:** Max **10%** token reuse from prior papers; no overlap in stated contributions; concurrent submissions with overlapping authors on related topics must cite each other anonymously (`Anonymous (2026)`) and upload anonymized copies as supplementary material.
  3. **Generative AI Assistance:** AI writing assistance is permitted under ACL Publication Ethics, provided authors verify all claims/citations and disclose usage if required.
- **Responsible NLP Checklist & Service Workload:**
  - **Direct SlavicNLP submission (`SlavicNLP/-/Submission`):** OpenReview form includes `keywords`, `paper_type`, `email_sharing`, `data_release`; does NOT show ARR's Responsible NLP Checklist or ARR's mandatory reviewer/service-contributor quota fields on the direct OpenReview schema inspected `2026-12-18` (though adhering to the Responsible NLP Checklist questions—artifacts, licenses, compute, metrics, statistical tests—is strongly recommended).
  - **ARR Commitment path:** Requires full ARR metadata, OpenReview profiles with ORCID/DBLP/Anthology links, Responsible NLP Checklist, and ARR's sustainable reviewing / service-contributor registration (applicable from Oct 2026 ARR cycle).

## Before the LaTeX source is made public (arXiv, camera-ready)

- Strip `%` comments from the `.tex` and `.bib` files: they name internal paths (`paper/`, `scripts/`, `results/`) and rows of `numbers_short.md`. The review version is a PDF, so nothing is visible there.
