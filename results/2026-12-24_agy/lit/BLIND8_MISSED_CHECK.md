# Перевірка 12 пропущених робіт із `BLIND8.md`

Дата: 2026-12-25.
Джерело списку: `origin/agent2/2026-12-25-ds:results/2026-12-25_ds/blind8/BLIND8.md` (рядки 43–59).
Усі 12 робіт відкрито й перевірено особисто через сторінки arXiv, ACL Anthology та CrossRef API (метадані й анотації). Файли `paper/` не редагувалися.

## Підсумок відбору

| Категорія | Кількість | Роботи |
|---|---|---|
| **ЦИТУВАТИ** (рекомендовано додати) | **5** | Pappalardo (EACL 2027 Findings), Ahia et al. (EMNLP 2023), Yamaguchi et al. (ACL 2026), Ni et al. (NAACL 2022), Foroutan et al. (ACL 2026) |
| **ОПЦІЙНО** (якщо є місце) | **2** | Kurz et al. (TACL 2026), Enomoto et al. (NAACL 2025 Short) |
| **НЕ ЦИТУВАТИ** | **5** | Lukauskas (2026), Zhao et al. (2026), Lee et al. (2026), Alastruey et al. (2025), Hoang et al. (2026) |

---

## 1. ЦИТУВАТИ (5 робіт)

1. **Pappalardo (2026; прийнято до Findings of EACL 2027) — *Estimating Silenced Tokens in Quantized LLMs*** (`arXiv:2611.29536`)
   - *Що перевірено:* 10 с., 4 рис., 5 табл. Квантування вихідної голови (`lm_head`) глушить токени вже на 8 бітах (переважно не-латинські: корейська, китайська, тайська, арабська, іврит), так що жадібний декодер ніколи не може їх вибрати.
   - *Чому цитувати:* це третій мовно-чутливий механізм квантування, який наша вагова сітка свідомо виключає (у §3 ми лишаємо `lm_head` і ембедінги нестиснутими).
   - *Де в `main_8.tex`:* §3 (`Measure and Data`, рядок 88) — одним реченням після «output head and embeddings untouched» (або §2 `Related Work`, рядок 71).

2. **Ahia, Kumar, Gonen, Kasai, Mortensen, Smith, Tsvetkov (EMNLP 2023) — *Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models*** (`10.18653/v1/2023.emnlp-main.614`, с. 9904–9923)
   - *Що перевірено:* рецензована стаття EMNLP 2023 (ACL Anthology `.bib`). Показує нерівність фінансової та обчислювальної вартості токенізації у комерційних API за 22 мовами.
   - *Чому цитувати:* канонічне посилання поруч із `petrov-etal-2023-tokenizers` для мотивації токенної частини доплати.
   - *Де в `main_8.tex`:* §3 (рядок 86) поруч із `petrov-etal-2023-tokenizers` (або §5, рядок 181).

3. **Yamaguchi, Morishita, Villavicencio, Aletras (ACL 2026 Main) — *Mitigating Catastrophic Forgetting in Target Language Adaptation of LLMs via Source-Shielded Updates*** (`10.18653/v1/2026.acl-long.865`, с. 18949–18975; `arXiv:2512.04844`)
   - *Що перевірено:* підтверджено через CrossRef (`ACL 2026 Volume 1: Long Papers`). Досліджує адаптацію instruct LLM до цільової мови без розмітки: повне донавчання викликає сильне катастрофічне забування джерельної мови, яке суттєво зменшує захист критичних параметрів.
   - *Чому цитувати:* напряму стосується механізму загального подорожчання інших мов у «братах» (і пояснює, чому English-replay важливий у контрольованій адаптації D-A16).
   - *Де в `main_8.tex`:* §4.4 (`Who Pays`, рядок 150) поруч із `zheng-etal-2024-breaking` і `liu-niehues-2025-conditions`.

4. **Ni, Jin, Freitag, Sachan, Schölkopf (NAACL 2022) — *Original or Translated? A Causal Analysis of the Impact of Translationese on Machine Translation Performance*** (`10.18653/v1/2022.naacl-main.389`, с. 5303–5320)
   - *Що перевірено:* рецензована стаття NAACL 2022 (ACL Anthology `.bib`). Причинний аналіз впливу напрямку перекладу й translationese на оцінювання МП (CausalMT).
   - *Чому цитувати:* пряме теоретичне підґрунтя для перевірки D-A11 (напрямок перекладу «англійська — єдиний оригінал»).
   - *Де в `main_8.tex`:* §5 (`What the Surcharge Consists of`, рядки 183–184).

5. **Foroutan, Meister, Paul, Niklaus, Ahmadi, Bosselut, Sennrich (ACL 2026 Main) — *Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization*** (`10.18653/v1/2026.acl-long.342`, с. 7514–7538; `arXiv:2508.04796`)
   - *Що перевірено:* підтверджено через CrossRef (`ACL 2026 Volume 1: Long Papers`). Показує, що Parity-Aware BPE значно зменшує міжмовну нерівність довжин токенізації за незначної втрати глобального стиснення.
   - *Чому цитувати:* підкреслює, що 0.73 частки токенів — це не незмінна властивість мов, а наслідок інженерного вибору частотного BPE.
   - *Де в `main_8.tex`:* §3 (рядок 86) або §5 (рядок 181) одним реченням (або Limitations).

---

## 2. ОПЦІЙНО (2 роботи — лише за наявності місця в ліміті 8 сторінок)

6. **Kurz, Chen, Flek, Zhao (TACL 2026, vol. 14, с. 167–192) — *On the Limitations of Language-targeted Pruning: Investigating the Calibration Language Impact in Multilingual LLM Pruning*** (`10.1162/tacl.a.599`; `arXiv:2408.14398`)
   - *Оцінка:* інший вид стиснення (прунінг, не квантування), але рецензована праця в TACL, яка підтримує і §2 (рядок 73, калібрувальна мова), і §3 (рядок 84, розходження між PPL/SNR і якістю на завданнях). Додати 1 коротким посиланням, якщо залишиться місце.

7. **Enomoto, Kim, Chen, Komachi (NAACL 2025 Short) — *A Fair Comparison without Translationese: English vs. Target-language Instructions for Multilingual LLMs*** (`10.18653/v1/2025.naacl-short.55`, с. 649–670)
   - *Оцінка:* рецензована коротка стаття про інструкції, перекладені з англійської. Для нашого паралельного корпусу (не інструкцій) достатньо Ni et al. (2022), тож опційно поруч у §5 (рядок 183).

---

## 3. НЕ ЦИТУВАТИ (5 робіт)

8. **Lukauskas (2026, `arXiv:2608.26175`) — *Lost in Compression: A Controlled Cross-Lingual Audit of Extractive Prompt Compressors*** — препринт про екстрактивне видалення токенів із промпта (LLMLingua-2 / XProvence), а не квантування кешу чи ваг; інша задача й механізм.
9. **Zhao, Maskey, Oostermeijer, Orr, Jones (2026, `arXiv:2607.29397`) — *Studying quantization trade-offs for efficient inference deployment in machine translation*** — препринт про системний latency/throughput та chunking при деплої EuroLLM у МП; для якості перекладу під квантуванням уже маємо `marie-fujita-2025-uneven`.
10. **Lee, Qorib, Soegeng, Ng (2026, `arXiv:2606.15044`) — *Equity with Efficiency: An Empirical Study of Tokenizers for Multilingual Large Language Models*** — препринт на 11 мовах Південно-Східної Азії; перекривається сильнішими рецензованими працями (`petrov-etal-2023-tokenizers`, `ahia-etal-2023-languages`, `foroutan-etal-2026-parity`).
11. **Alastruey, Janeiro, Allauzen, Elbayad, Barrault, Costa-jussà (2025, `arXiv:2508.02256`) — *Interference Matrix: Quantifying Cross-Lingual Interference in Transformer Encoders*** — препринт на малих BERT-енкодерах, навчених з нуля на парах мов; не стосується CPT каузальних LLM і не стосується квантування.
12. **Hoang, Zhao, Lu, Zhang (2026, `arXiv:2606.05613`) — *Multilingual Fine-Tuning via Localized Gradient Conflict Resolution*** — препринт про розподілену MOO-оптимізацію під час спільного багатомовного файнтюнінгу; далі від одномовної адаптації «братів», ніж `zheng-etal-2024-breaking` і `yamaguchi-etal-2026-source`.

---

## Перевірені BibTeX-записи (для 5 рекомендованих + 2 опційних)

```bibtex
@misc{pappalardo-2026-silenced,
  title = {Estimating Silenced Tokens in Quantized {LLM}s},
  author = {Pappalardo, Giuseppe},
  year = {2026},
  eprint = {2611.29536},
  archivePrefix = {arXiv},
  note = {Accepted to Findings of EACL 2027},
  url = {https://arxiv.org/abs/2611.29536}
}

@inproceedings{ahia-etal-2023-languages,
  title = {Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models},
  author = {Ahia, Orevaoghene and Kumar, Sachin and Gonen, Hila and Kasai, Jungo and Mortensen, David and Smith, Noah and Tsvetkov, Yulia},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  month = dec,
  year = {2023},
  address = {Singapore},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2023.emnlp-main.614/},
  doi = {10.18653/v1/2023.emnlp-main.614},
  pages = {9904--9923}
}

@inproceedings{yamaguchi-etal-2026-source,
  title = {Mitigating Catastrophic Forgetting in Target Language Adaptation of {LLM}s via Source-Shielded Updates},
  author = {Yamaguchi, Atsuki and Morishita, Terufumi and Villavicencio, Aline and Aletras, Nikolaos},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year = {2026},
  publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2026.acl-long.865},
  pages = {18949--18975}
}

@inproceedings{ni-etal-2022-original,
  title = {Original or Translated? A Causal Analysis of the Impact of Translationese on Machine Translation Performance},
  author = {Ni, Jingwei and Jin, Zhijing and Freitag, Markus and Sachan, Mrinmaya and Sch{\"o}lkopf, Bernhard},
  booktitle = {Proceedings of the 2022 Conference of the {N}orth {A}merican Chapter of the {A}ssociation for {C}omputational {L}inguistics: Human Language Technologies},
  month = jul,
  year = {2022},
  address = {Seattle, United States},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2022.naacl-main.389/},
  doi = {10.18653/v1/2022.naacl-main.389},
  pages = {5303--5320}
}

@inproceedings{foroutan-etal-2026-parity,
  title = {Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization},
  author = {Foroutan, Negar and Meister, Clara and Paul, Debjit and Niklaus, Joel and Ahmadi, Sina and Bosselut, Antoine and Sennrich, Rico},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year = {2026},
  publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2026.acl-long.342},
  pages = {7514--7538}
}

% --- Optional ---
@article{kurz-etal-2026-limitations,
  title = {On the Limitations of Language-targeted Pruning: Investigating the Calibration Language Impact in Multilingual {LLM} Pruning},
  author = {Kurz, Simon and Chen, Jian-Jia and Flek, Lucie and Zhao, Zhixue},
  journal = {Transactions of the Association for Computational Linguistics},
  volume = {14},
  year = {2026},
  pages = {167--192},
  doi = {10.1162/tacl.a.599}
}

@inproceedings{enomoto-etal-2025-fair,
  title = {A Fair Comparison without Translationese: {E}nglish vs. Target-language Instructions for Multilingual {LLM}s},
  author = {Enomoto, Taisei and Kim, Hwichan and Chen, Zhousi and Komachi, Mamoru},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the {A}mericas Chapter of the {A}ssociation for {C}omputational {L}inguistics: Human Language Technologies (Volume 2: Short Papers)},
  month = apr,
  year = {2025},
  address = {Albuquerque, New Mexico},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2025.naacl-short.55/},
  doi = {10.18653/v1/2025.naacl-short.55},
  pages = {649--670}
}
```
