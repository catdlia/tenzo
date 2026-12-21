# Licences of the evaluation corpora

Read at the primary sources on 2026-12-21. This is a reading of the texts, not legal advice.

| corpus | licence | where it is stated |
|---|---|---|
| FLORES-200 | CC BY-SA 4.0 | README of github.com/facebookresearch/flores: "FLORES-200: CC-BY-SA 4.0"; file `LICENSE_CC-BY-SA` in the same repository; dataset card huggingface.co/datasets/facebook/flores: "Licensed with Creative Commons Attribution Share Alike 4.0." |
| NTREX-128 | CC BY-SA 4.0 | README of github.com/MicrosoftTranslator/NTREX: "The NTREX-128 data set is released under the CC BY-SA 4.0 license."; `LICENSE.md` is the standard text |

NLLB-MD, a sibling of FLORES in the same repository, is CC BY-NC 4.0. We do not use it.

## What this means for our release

- **Scores** (`lp`, `w`) contain no corpus text.
- **Token ids** can be decoded back into the text. Treat them as a copy or an adaptation: keep the attribution, link the licence, say what was changed (windows joined, tokenized), and release them under CC BY-SA 4.0 (sections 3(a) and 3(b) of the licence).
- The code can keep its own licence. State the two licences separately.
- The FLORES+ card asks not to put the file in public without protection from scraping, and says the data should not be used for training. These are requests on the card, not clauses of the licence. **Open for the owner:** releasing a script that builds the ids from the original files avoids the question.
- Citations asked for: NLLB Team 2022 (FLORES); Federmann et al. 2022 and Barrault et al. 2019 (NTREX). All three are in `references.bib`.

## Not checked

- `LICENSE_CC-BY-SA` of FLORES was read to about 40,000 characters. After the licence it adds a section on code files.
- The licence of Belebele and of the corpora of the older C++ runs (`t30`) was not checked here.
