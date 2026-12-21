# TODO for the owner: disclosure of AI use

All quotations were read on the live pages on 2026-12-21.

**1. ACL Policy on Publication Ethics**, section "Guidelines for Generative Assistance in Authorship",
https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics

> "Generative AI tools and technologies may not be listed as authors of a submission, and any use of generative AI tools and technologies to create content, whether to support research or in review rebuttals, should be appropriate and should be fully disclosed in the Acknowledgements section - for instance, 'Section 3 was written with inputs from ChatGPT.'"

> "Any use not listed below is considered inappropriate use."

The list has: (a) help with the language of the author's own text, (b) short input suggestions, (c) literature search, (d) low-novelty text
("Authors should specify where such automatically generated text was used, and convince the reviewers that the generation was checked to be accurate"),
(e) new ideas ("The authors should disclose if models were used in this manner"),
(f) new ideas + new text ("ACL does not consider a generative model to be an entity that can fulfill the requirements of co-authorship").

**2. EACL 2027 call for papers**, "Paper Integrity Policies at EACL", https://2027.eacl.org/calls/papers/

> "There is growing concern in our community regarding unethical paper submissions that overwhelm community resources, including but not limited to, thinly sliced contributions, submissions with hallucinated citations, and entirely AI-generated papers (AI writing assistance is permitted). [...] Such submissions may be desk rejected, and all authors involved in the submission may be ineligible to commit their paper(s) to EACL 2027 and EACL 2028."

**This is a real risk for the current draft.** Its text, code and analysis scripts were produced by an AI agent from the owner's outline.
Before submission the authors have to rework the text themselves, check every claim, and describe the use truthfully. A disclosure line alone does not turn case (f) into case (a).

**3. ARR call**, "AI Writing/Coding Assistance Policy", https://aclrollingreview.org/cfp (applies if the paper goes through ARR)

> "Their use for writing or coding, as well as its scope, must be disclosed in the Responsible NLP Checklist. Details should be included in the Acknowledgements section."

**4. The conflict to settle.** The workshop call (https://bsnlp.cs.helsinki.fi/call-for-papers.html) says of the Acknowledgments section:

> "Do not include this section in the review version."

It has no AI rule of its own. No page we read says where the disclosure goes in an anonymous version.

- [ ] Ask the chairs (address in the call) whether the statement belongs in the review PDF, in the OpenReview form, or only in the camera-ready.
- [ ] Write the statement: tools, sections, code, analysis, literature search, internal review by AI agents.
- [ ] Replace the red mark in "Use of Generative AI" in `latex/main.tex`.
