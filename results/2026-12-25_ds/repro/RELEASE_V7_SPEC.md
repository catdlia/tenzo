# Release v7: специфікація нових даних, Pool A, ліцензій і expected_numbers

Дата: 2026-12-26. Read-only до `release/`, `paper/`, чужих гілок; нічого не змінювалося. Джерела: `origin/claude/2026-12-22-bits` @ `6b384dbf` (повний хеш `6b384dbfb911db26d3fd23abeb8b9fc57b3cccb0`; v6 pin `1370bd02` — `1370bd02f5245550c7411a8cc59a8348de142ffb`) і `origin/claude/2026-12-22-paper` @ `0d9f2d23`.
Файли-супутники в цій теці: `release_v7_manifest.json` (машиночитний manifest, з якого згенеровано таблиці нижче), `expected_numbers_v7_additions.json` (чернетка JSON-додатку для `release/expected_numbers.json`), `test_release_v7_pool_a.py` (перевірка всього цього).

## 1. `release/sources.json` — що змінити
- `commits.bits`: `1370bd02f5245550c7411a8cc59a8348de142ffb` → **`6b384dbfb911db26d3fd23abeb8b9fc57b3cccb0`** (включає D-A13/A14/D2-11/D-A12; `bits_da11` можна лишити `5159d63dfaa6c06286049e63e9b5df861ac9f08d` або теж поставити на цей хеш).
- `commits.paper`: `e4727c0c74291115bbf2e34216ca98942a7b3624` → **`0d9f2d23`** (для build не використовується, але pin актуальний; `agy_paper_7`: прибрано подвійне округлення — `Mistral WMT24++ DE` тепер `−0.49`, `Q4_K_M Gemma-3-4B TR +0.04 → +0.03`, `sibling_table.json`/`siblings_q4km.json` мають 6 знаків; у `main_8.tex` D-A11 тепер `0.73` і `0.14`; `WRITE_ME.md` оновлено, рядок про 20 моделей лишається — 25 моделей це додаток, пул §5 ще 19).
- `datasets` (було 18, стане 20): додати `weights_gguf_da12` (`ref:bits`, `src:results/2026-12-22_support/gguf_da12`, `dst:weights/gguf_da12`, `filter:gguf`) і `weights_wq_da13` (`src:results/2026-12-22_support/wq_da13`, `dst:weights/wq_da13`, `filter:wq_siblings`); існуючий `cache_support` (src `results/2026-12-22_support/data`, filter `support_data`) після підняття pin сам додасть 5 нових каталогів моделей.
- `description` sources.json: оновити на рядки G1–G19, A1–A13, Ґ22–Ґ27 (D-A11/A12/A13/A14/D2-11).

## 2. Точний manifest нових файлів із `bits @ 6b384dbf`

Разом у трьох нових каталогах: **147 файлів** (з них фільтрами release експортуються **81**), exported bytes = **1947065** (1.857 MiB), усі files bytes = **3642328** (3.474 MiB). `exported=no` — файли є в bits, але поточні фільтри release їх не копіюють (bins/сирі CSV у `cache_support`; `meta_bul.json` у `wq_da13`).

### `weights/gguf_da12` (src `results/2026-12-22_support/gguf_da12`): файлів 42, експортовано 42, bytes exported 82383, усі 82383

```
src | dst | bytes | sha256 | exported
results/2026-12-22_support/gguf_da12/bggpt-4b.cuda/meta.json | weights/gguf_da12/bggpt-4b.cuda/meta.json | 1474 | 215a2f3b8f7e3f5dc6f25697c37230a64db86dbad27edc49e8224834f69bfb01 | yes
results/2026-12-22_support/gguf_da12/bggpt-4b.cuda/ntrexgguf_bul.csv | weights/gguf_da12/bggpt-4b.cuda/ntrexgguf_bul.csv | 1993 | dc4f3bb231b83fa729918740c3d0612497a6ef4f7b9c006a524bd3e90c9504db | yes
results/2026-12-22_support/gguf_da12/bggpt-4b.cuda/ntrexgguf_deu.csv | weights/gguf_da12/bggpt-4b.cuda/ntrexgguf_deu.csv | 1998 | 6227ba4f8545b331b09c229a664beb9189e791cfe992ae4de5d88a4e8abcfcde | yes
results/2026-12-22_support/gguf_da12/bggpt-4b.cuda/ntrexgguf_eng.csv | weights/gguf_da12/bggpt-4b.cuda/ntrexgguf_eng.csv | 1996 | 82986f1ab20e8130b647120c476cad39ce4b2b2065c9367861e9028295cc1ffa | yes
results/2026-12-22_support/gguf_da12/bggpt-4b.cuda/ntrexgguf_pol.csv | weights/gguf_da12/bggpt-4b.cuda/ntrexgguf_pol.csv | 1996 | 04fb550c3d797886e739a7197f624f715ccfbfbd37df428b3a26ebcac3de66ea | yes
results/2026-12-22_support/gguf_da12/bggpt-4b.cuda/ntrexgguf_tur.csv | weights/gguf_da12/bggpt-4b.cuda/ntrexgguf_tur.csv | 1997 | fd3469947c85973bb5a7d94ff6d179d16d6e8d40a24064cfbab3c2d854e88e69 | yes
results/2026-12-22_support/gguf_da12/bggpt-4b.cuda/ntrexgguf_ukr.csv | weights/gguf_da12/bggpt-4b.cuda/ntrexgguf_ukr.csv | 1996 | 2a4ce7f3e3626d7dba511b95613988143f900e7d504391f5a60c6189d599474a | yes
results/2026-12-22_support/gguf_da12/bggpt-9b.cuda/meta.json | weights/gguf_da12/bggpt-9b.cuda/meta.json | 1474 | 977acf153a45b5bcd0b22cfb1a34b0e2e06b4463557ffdae4c63cf4ffff0f3aa | yes
results/2026-12-22_support/gguf_da12/bggpt-9b.cuda/ntrexgguf_bul.csv | weights/gguf_da12/bggpt-9b.cuda/ntrexgguf_bul.csv | 1994 | 048a66be7f0392711cf7fe1f67a99a866cee13e2c1477d6a539be24c55c867cd | yes
results/2026-12-22_support/gguf_da12/bggpt-9b.cuda/ntrexgguf_deu.csv | weights/gguf_da12/bggpt-9b.cuda/ntrexgguf_deu.csv | 1997 | 0169e361a5d673540fcd61eeddf8d73965ea09d29619304d1e299b80dc30fac4 | yes
results/2026-12-22_support/gguf_da12/bggpt-9b.cuda/ntrexgguf_eng.csv | weights/gguf_da12/bggpt-9b.cuda/ntrexgguf_eng.csv | 1977 | 67316fae07b590ccfdd7c1cf3bc28eef2f47c0cd3a44c2bcf211db25eccb1c1b | yes
results/2026-12-22_support/gguf_da12/bggpt-9b.cuda/ntrexgguf_pol.csv | weights/gguf_da12/bggpt-9b.cuda/ntrexgguf_pol.csv | 1994 | 6936935f9d36ee3af873034f775d2906b1bcbc74c5eaca978cc1a064bd3d85ca | yes
results/2026-12-22_support/gguf_da12/bggpt-9b.cuda/ntrexgguf_tur.csv | weights/gguf_da12/bggpt-9b.cuda/ntrexgguf_tur.csv | 1993 | d3d884491bf6e9621bce270d976cb2a3f6c41091e1ea9f6ff1ccca3fc2f17f4c | yes
results/2026-12-22_support/gguf_da12/bggpt-9b.cuda/ntrexgguf_ukr.csv | weights/gguf_da12/bggpt-9b.cuda/ntrexgguf_ukr.csv | 1995 | 371450298a2a740339cccf60e1186707f80cdecadae826c9ead6edb4def115c1 | yes
results/2026-12-22_support/gguf_da12/bielik-7b.cuda/meta.json | weights/gguf_da12/bielik-7b.cuda/meta.json | 1520 | 565ac58d06c22e044045cdf22ba7316a2ce150266c710c224001099cbcd68d87 | yes
results/2026-12-22_support/gguf_da12/bielik-7b.cuda/ntrexgguf_bul.csv | weights/gguf_da12/bielik-7b.cuda/ntrexgguf_bul.csv | 2063 | 4ad9ea4d884946dd7ed2a200e890641e2045fffb7b3599bdac40d230f991038f | yes
results/2026-12-22_support/gguf_da12/bielik-7b.cuda/ntrexgguf_deu.csv | weights/gguf_da12/bielik-7b.cuda/ntrexgguf_deu.csv | 2021 | 793850be6b0ff197d45f02734768abbe6814c50b880c48392c25678ce33cd975 | yes
results/2026-12-22_support/gguf_da12/bielik-7b.cuda/ntrexgguf_eng.csv | weights/gguf_da12/bielik-7b.cuda/ntrexgguf_eng.csv | 1997 | c0801fea8d24ee964c361d6ec99d6f4adbd11c20c0d39bf5299b471d007c6228 | yes
results/2026-12-22_support/gguf_da12/bielik-7b.cuda/ntrexgguf_pol.csv | weights/gguf_da12/bielik-7b.cuda/ntrexgguf_pol.csv | 1997 | 44b52aab1aadd4b6c96331847b7f17cd3c38c5894e0ba958f3f01e4033d471e4 | yes
results/2026-12-22_support/gguf_da12/bielik-7b.cuda/ntrexgguf_tur.csv | weights/gguf_da12/bielik-7b.cuda/ntrexgguf_tur.csv | 2060 | fb2d70bd41843c1e44df12d7e4945a8a94234f60a088a10f754f10e3c7dbd5b1 | yes
results/2026-12-22_support/gguf_da12/bielik-7b.cuda/ntrexgguf_ukr.csv | weights/gguf_da12/bielik-7b.cuda/ntrexgguf_ukr.csv | 2065 | 862454728937de0132b4b791cee22e31cd7915494cbbe0a50719205dd658c3ec | yes
results/2026-12-22_support/gguf_da12/leolm-7b.cuda/meta.json | weights/gguf_da12/leolm-7b.cuda/meta.json | 2206 | ddc73367a6417d0540cdff6f60bd211f33fcf0a276b5a0804ff38f64669cd830 | yes
results/2026-12-22_support/gguf_da12/leolm-7b.cuda/ntrexgguf_bul.csv | weights/gguf_da12/leolm-7b.cuda/ntrexgguf_bul.csv | 2032 | 963fa6a778b090b130f2c6db27aff068ad33dc7ab19fd93960f56e6578b25191 | yes
results/2026-12-22_support/gguf_da12/leolm-7b.cuda/ntrexgguf_deu.csv | weights/gguf_da12/leolm-7b.cuda/ntrexgguf_deu.csv | 1991 | bd5cfaa3f5d18cc44ae3e03da4b5bb4934e8ff45d3ff981effd82b6d2d1ba63d | yes
results/2026-12-22_support/gguf_da12/leolm-7b.cuda/ntrexgguf_eng.csv | weights/gguf_da12/leolm-7b.cuda/ntrexgguf_eng.csv | 1990 | cb5f45ee1ed50c4c1beffe832d4d4da5d23619af94109cfab39aa4777ca4b7aa | yes
results/2026-12-22_support/gguf_da12/leolm-7b.cuda/ntrexgguf_pol.csv | weights/gguf_da12/leolm-7b.cuda/ntrexgguf_pol.csv | 2008 | cd01355734b95a1be45d2d815865834a0b0473fc39dc08fcecb212674948c33c | yes
results/2026-12-22_support/gguf_da12/leolm-7b.cuda/ntrexgguf_tur.csv | weights/gguf_da12/leolm-7b.cuda/ntrexgguf_tur.csv | 2050 | 01e7b30c7eebf8e774167aea47ac33df739216c06cf7b6d209862b67f455b0b4 | yes
results/2026-12-22_support/gguf_da12/leolm-7b.cuda/ntrexgguf_ukr.csv | weights/gguf_da12/leolm-7b.cuda/ntrexgguf_ukr.csv | 2028 | d43d1c2db55f9bc01e8f42de4348a8f481ff4a591e2a1de571c8d326e8db925e | yes
results/2026-12-22_support/gguf_da12/mamaylm-4b.cuda/meta.json | weights/gguf_da12/mamaylm-4b.cuda/meta.json | 1481 | b9586fe783a7815db8caffe780832425dedf2ffbfd0b6f4b7c790fa4c4b4519f | yes
results/2026-12-22_support/gguf_da12/mamaylm-4b.cuda/ntrexgguf_bul.csv | weights/gguf_da12/mamaylm-4b.cuda/ntrexgguf_bul.csv | 1994 | 2e28627cba8b549bf76efd793a6e4eeb3db3fdf6b160cdb694f631a7a729b08b | yes
results/2026-12-22_support/gguf_da12/mamaylm-4b.cuda/ntrexgguf_deu.csv | weights/gguf_da12/mamaylm-4b.cuda/ntrexgguf_deu.csv | 1995 | 1b2f5eac9adaa540b048410bacba69910148337190bc2c2786880e14dd50c565 | yes
results/2026-12-22_support/gguf_da12/mamaylm-4b.cuda/ntrexgguf_eng.csv | weights/gguf_da12/mamaylm-4b.cuda/ntrexgguf_eng.csv | 1994 | 3f1ae636408cd78edc1f6da4bc66e2221ba7289aa5708a440006ee59672fcf4d | yes
results/2026-12-22_support/gguf_da12/mamaylm-4b.cuda/ntrexgguf_pol.csv | weights/gguf_da12/mamaylm-4b.cuda/ntrexgguf_pol.csv | 1995 | a454a9a86de47f84663050dd9db85e0891f72457605a49b5d606b665ec3eccbb | yes
results/2026-12-22_support/gguf_da12/mamaylm-4b.cuda/ntrexgguf_tur.csv | weights/gguf_da12/mamaylm-4b.cuda/ntrexgguf_tur.csv | 1994 | dfcfd9588ccb43971f076353752ee1ef6e5d3a5e55d8afa39fdedf34f2cc0f21 | yes
results/2026-12-22_support/gguf_da12/mamaylm-4b.cuda/ntrexgguf_ukr.csv | weights/gguf_da12/mamaylm-4b.cuda/ntrexgguf_ukr.csv | 1993 | 2d762b4f571facd68ecad289aa117fb54ab661a671ce67140b199aba993b44c3 | yes
results/2026-12-22_support/gguf_da12/mamaylm-9b.cuda/meta.json | weights/gguf_da12/mamaylm-9b.cuda/meta.json | 2070 | 5d97d65a47469e87b35ca5e7ef4adc3250be61eb78b5c8313f5fc73bf8a86dd4 | yes
results/2026-12-22_support/gguf_da12/mamaylm-9b.cuda/ntrexgguf_bul.csv | weights/gguf_da12/mamaylm-9b.cuda/ntrexgguf_bul.csv | 1997 | df48a467ec5a0a0e8e01ed6d58cfcfb7a420e150bb81d50902f73050ef08acff | yes
results/2026-12-22_support/gguf_da12/mamaylm-9b.cuda/ntrexgguf_deu.csv | weights/gguf_da12/mamaylm-9b.cuda/ntrexgguf_deu.csv | 1992 | 40de54acaa6d2beb42da3564e634fbed8a6a372a7b69a523e57ae5947b855a24 | yes
results/2026-12-22_support/gguf_da12/mamaylm-9b.cuda/ntrexgguf_eng.csv | weights/gguf_da12/mamaylm-9b.cuda/ntrexgguf_eng.csv | 1989 | 28ddee1374a492cc90a0c789119ef33460c372bc26a50fd76ed1710a66d13013 | yes
results/2026-12-22_support/gguf_da12/mamaylm-9b.cuda/ntrexgguf_pol.csv | weights/gguf_da12/mamaylm-9b.cuda/ntrexgguf_pol.csv | 1999 | 3b15f6a31a04e663951222c560204090f26cfabbe42cb7a6f38e17c4f5b57a60 | yes
results/2026-12-22_support/gguf_da12/mamaylm-9b.cuda/ntrexgguf_tur.csv | weights/gguf_da12/mamaylm-9b.cuda/ntrexgguf_tur.csv | 1992 | 6252f40780f54821f612f97fe6aad0db4768c3d6b631fbe62d566b0ac3a4148d | yes
results/2026-12-22_support/gguf_da12/mamaylm-9b.cuda/ntrexgguf_ukr.csv | weights/gguf_da12/mamaylm-9b.cuda/ntrexgguf_ukr.csv | 1996 | fcd84883645f317c10ba4e54a67fb9a2e93e70f11ab063b879e4d98f391243f4 | yes
```

### `weights/wq_da13` (src `results/2026-12-22_support/wq_da13`): файлів 31, експортовано 29, bytes exported 584269, усі 587495

```
src | dst | bytes | sha256 | exported
results/2026-12-22_support/wq_da13/bggpt-7b.legacy32/meta.json | weights/wq_da13/bggpt-7b.legacy32/meta.json | 2261 | 02979f8c04b13dfad66a09cbee2765397c72310af30be6433ea77f986e03e07f | yes
results/2026-12-22_support/wq_da13/bggpt-7b.legacy32/ntrexwq_bul.csv | weights/wq_da13/bggpt-7b.legacy32/ntrexwq_bul.csv | 22214 | 270e01e3b77195286553633a27872624ba7910417029a0fbe1e7101ce99a042c | yes
results/2026-12-22_support/wq_da13/bggpt-7b.legacy32/ntrexwq_deu.csv | weights/wq_da13/bggpt-7b.legacy32/ntrexwq_deu.csv | 22154 | 93ac5f5df3174d4f1eb4d10cc9ff0e7a7342ba6050b89c6c44ba695688227965 | yes
results/2026-12-22_support/wq_da13/bggpt-7b.legacy32/ntrexwq_eng.csv | weights/wq_da13/bggpt-7b.legacy32/ntrexwq_eng.csv | 22164 | 304bb0c34184b182e7eaa2895ccf56df58bbd6e8ced99798fcade7ef11c5cee0 | yes
results/2026-12-22_support/wq_da13/bggpt-7b.legacy32/ntrexwq_pol.csv | weights/wq_da13/bggpt-7b.legacy32/ntrexwq_pol.csv | 22198 | 753df5c561e812c3b14a5ef00313cea0a85caa968d26620c8baf638b66e907e6 | yes
results/2026-12-22_support/wq_da13/bielik-7b.legacy32/meta_bul.json | - | 1609 | 9bd9198362f5db771e47510ecf57cff8ab126f34cb2b6af1555fef1ec975286e | no
results/2026-12-22_support/wq_da13/bielik-7b.legacy32/ntrexwq_bul.csv | weights/wq_da13/bielik-7b.legacy32/ntrexwq_bul.csv | 22256 | ac2e322a2f1a12a06b51143749ca09c9a32170f7d6340908fea7d176f59275f2 | yes
results/2026-12-22_support/wq_da13/bielik-7b.legacy32/ntrexwq_ces.csv | weights/wq_da13/bielik-7b.legacy32/ntrexwq_ces.csv | 22273 | 92bb9703aad769e47918422de6feb753745319f537f65fc9bbb1c8941077c895 | yes
results/2026-12-22_support/wq_da13/bielik-7b.legacy32/ntrexwq_deu.csv | weights/wq_da13/bielik-7b.legacy32/ntrexwq_deu.csv | 22202 | b80d2754b3464304b979c683ee7c07da5918a7702ebdd2cf196a8ac1f0b800ba | yes
results/2026-12-22_support/wq_da13/bielik-7b.legacy32/ntrexwq_eng.csv | weights/wq_da13/bielik-7b.legacy32/ntrexwq_eng.csv | 22191 | b6e806664516e2edc4ffdb04ee1520b515c8809d3153048b4af780d5be0adb40 | yes
results/2026-12-22_support/wq_da13/bielik-7b.legacy32/ntrexwq_pol.csv | weights/wq_da13/bielik-7b.legacy32/ntrexwq_pol.csv | 22261 | 58203d6de72776791acdaa44cb61edddac952800e1b9ac4ca0f89baccee71b64 | yes
results/2026-12-22_support/wq_da13/bielik-7b.legacy32/ntrexwq_tur.csv | weights/wq_da13/bielik-7b.legacy32/ntrexwq_tur.csv | 22218 | 5fe917a73d03aa4c618a0afe87d3dc42b3a8a08d61c7f427a841c58a3ce4c10c | yes
results/2026-12-22_support/wq_da13/bielik-7b.legacy32/ntrexwq_ukr.csv | weights/wq_da13/bielik-7b.legacy32/ntrexwq_ukr.csv | 22291 | 7672b5b06228fc66964e8bcaf7e1e5b7861f93b713072051d2109a9fd2ad6dd6 | yes
results/2026-12-22_support/wq_da13/leolm-7b.legacy32/meta_bul.json | - | 1617 | db106298466425a452f7f00f04005daa1e2071a47cae32ac6fcf622aa095a9e4 | no
results/2026-12-22_support/wq_da13/leolm-7b.legacy32/ntrexwq_bul.csv | weights/wq_da13/leolm-7b.legacy32/ntrexwq_bul.csv | 22226 | bf8f089c5c59d09e25f555d81eee2edb962977c79887eb28dac1bb07d3568015 | yes
results/2026-12-22_support/wq_da13/leolm-7b.legacy32/ntrexwq_ces.csv | weights/wq_da13/leolm-7b.legacy32/ntrexwq_ces.csv | 22265 | 652c75e98048f11ae9d4c75930606ab3aff00acf6e011cfb867599b9c7374f3f | yes
results/2026-12-22_support/wq_da13/leolm-7b.legacy32/ntrexwq_deu.csv | weights/wq_da13/leolm-7b.legacy32/ntrexwq_deu.csv | 22249 | ac99b34e8292f56bd750683a2569ff511c4fceb17870daf437ab1a64f386cdb1 | yes
results/2026-12-22_support/wq_da13/leolm-7b.legacy32/ntrexwq_eng.csv | weights/wq_da13/leolm-7b.legacy32/ntrexwq_eng.csv | 22181 | 7ba64626475538684b91d4e319490df65a19c6b852b00600d6eb4bb81798243c | yes
results/2026-12-22_support/wq_da13/leolm-7b.legacy32/ntrexwq_pol.csv | weights/wq_da13/leolm-7b.legacy32/ntrexwq_pol.csv | 22199 | 03ae8ff1ce9ea69ccd08874527aa7d1172428eec403bbcd985899df872c048d6 | yes
results/2026-12-22_support/wq_da13/leolm-7b.legacy32/ntrexwq_tur.csv | weights/wq_da13/leolm-7b.legacy32/ntrexwq_tur.csv | 22215 | e3eeb7d95afad3b675d60941d73944a6c943a1fbfed70f49e3a3485d4b5bc219 | yes
results/2026-12-22_support/wq_da13/leolm-7b.legacy32/ntrexwq_ukr.csv | weights/wq_da13/leolm-7b.legacy32/ntrexwq_ukr.csv | 22199 | 6f72dd3e0f158d189e6477be3c60b70beb5057e523594d15c5672063e382bf8e | yes
results/2026-12-22_support/wq_da13/leolm-llama2-7b.legacy32/meta.json | weights/wq_da13/leolm-llama2-7b.legacy32/meta.json | 2236 | 9aeee89c0a386b001c0314805aab56d1b15938de073689102216835077977c6c | yes
results/2026-12-22_support/wq_da13/leolm-llama2-7b.legacy32/ntrexwq_deu.csv | weights/wq_da13/leolm-llama2-7b.legacy32/ntrexwq_deu.csv | 22228 | 769e8be9a45787dde7aac0889554c4017b5ef4e6e298b93c0f3ec33449d769ef | yes
results/2026-12-22_support/wq_da13/leolm-llama2-7b.legacy32/ntrexwq_eng.csv | weights/wq_da13/leolm-llama2-7b.legacy32/ntrexwq_eng.csv | 22172 | e255916871fb476db479be413574a3df410994d1e12e19cc485b2e510f1997bb | yes
results/2026-12-22_support/wq_da13/leolm-llama2-7b.legacy32/ntrexwq_pol.csv | weights/wq_da13/leolm-llama2-7b.legacy32/ntrexwq_pol.csv | 22232 | 75f77cf4c7bc6d500650d7023c6e467e91f85a770f2b50e861c91f649975ea69 | yes
results/2026-12-22_support/wq_da13/leolm-llama2-7b.legacy32/ntrexwq_ukr.csv | weights/wq_da13/leolm-llama2-7b.legacy32/ntrexwq_ukr.csv | 22193 | 72aa2361a39ff96e9c44f2af50fb104aafd729f0eb150d7b18a5e8a68d713acf | yes
results/2026-12-22_support/wq_da13/qra-7b.legacy32/meta.json | weights/wq_da13/qra-7b.legacy32/meta.json | 2200 | 327488c49d0434947ae98bc87e72627041df8742cc6c60819a42832fe25fec94 | yes
results/2026-12-22_support/wq_da13/qra-7b.legacy32/ntrexwq_deu.csv | weights/wq_da13/qra-7b.legacy32/ntrexwq_deu.csv | 22193 | 7bfdfed1c636f12a1285c971647f31fb1f2affe3afc51a09a703b94615a3336d | yes
results/2026-12-22_support/wq_da13/qra-7b.legacy32/ntrexwq_eng.csv | weights/wq_da13/qra-7b.legacy32/ntrexwq_eng.csv | 22235 | 3e6cff1f0444292a618a39bb476d1d3263302e8b85374d7ad158eb7e94f90620 | yes
results/2026-12-22_support/wq_da13/qra-7b.legacy32/ntrexwq_pol.csv | weights/wq_da13/qra-7b.legacy32/ntrexwq_pol.csv | 22197 | ec6fd5408ae804058793a73ebe0697c63145e72f30998a7bb17068b8da5be2f4 | yes
results/2026-12-22_support/wq_da13/qra-7b.legacy32/ntrexwq_ukr.csv | weights/wq_da13/qra-7b.legacy32/ntrexwq_ukr.csv | 22166 | 735aa20a2da65e6235131215cc80d02f3a6ba6745dc392cd48809fbfa381d531 | yes
```

### `cache/support` (src `results/2026-12-22_support/data`): файлів 74, експортовано 10, bytes exported 1280413, усі 2972450

```
src | dst | bytes | sha256 | exported
results/2026-12-22_support/data/bggpt-7b.legacy32/bins.csv | - | 43 | 61c85e940304af9ab37294245b684a5368c2a6de0ed79ee364549218517639b8 | no
results/2026-12-22_support/data/bggpt-7b.legacy32/meta.json | cache/support/bggpt-7b.legacy32/meta.json | 4541 | 2458711572da0092f3a977072a853736336d60aa0a6e0e513e1159b03c2f2803 | yes
results/2026-12-22_support/data/bggpt-7b.legacy32/ntrex_bul.csv | - | 28599 | 607818777c17654c1b40fde4f2486482881c8bddc18f37c90ef3af31dc31752d | no
results/2026-12-22_support/data/bggpt-7b.legacy32/ntrex_deu.csv | - | 28486 | aebda270b0dce42461cbca212aa479906e3e674fc7bc7b140c60c12151dc0613 | no
results/2026-12-22_support/data/bggpt-7b.legacy32/ntrex_eng.csv | - | 28560 | e90a8314cb5d58f3e7a959ab5ca44f6eaa5a9b188cfe80b5bfc6bd5529a7a976 | no
results/2026-12-22_support/data/bggpt-7b.legacy32/ntrex_pol.csv | - | 28377 | c712594eb5d1f9147fbb898e635af8e7d29ab1e56a6b9cb11354f7215144b0fe | no
results/2026-12-22_support/data/bggpt-7b.legacy32/ntrex_tur.csv | - | 28373 | 2b9cdc73f780dcf6ba172448edfd65e4a2f86055ba40d444b6576339c97d92f2 | no
results/2026-12-22_support/data/bggpt-7b.legacy32/ntrex_ukr.csv | - | 28365 | 071b3b3874a1cfb6360c3884428a554c1d505404040c678576ef4941a8d36692 | no
results/2026-12-22_support/data/bggpt-7b.legacy32/windows.csv | cache/support/bggpt-7b.legacy32/windows.csv | 212673 | 0bcb6371870ff76c6b4552249ee6bbd1bd0edf29ed98fe7094a640d30b3ee63f | yes
results/2026-12-22_support/data/bggpt-7b.legacy32/wmt24pp_bul.csv | - | 29086 | dfe9213db25da0ed8d6b804c76cc6677ed9478f4e3367440633be97adff37d85 | no
results/2026-12-22_support/data/bggpt-7b.legacy32/wmt24pp_deu.csv | - | 28938 | 5bf701152a2bf5cbcba2dedbea776b9552494b629aa93624194ffac61decf82e | no
results/2026-12-22_support/data/bggpt-7b.legacy32/wmt24pp_eng.csv | - | 29053 | b3e7d7dfe07278600bde3b5532d87efb9a270b642330db7c21bb6af73130a65c | no
results/2026-12-22_support/data/bggpt-7b.legacy32/wmt24pp_pol.csv | - | 28854 | 9d302eb44c2d73b3d9a9f4d53673117bace3ae16df739a846b3fa3ddf7c45122 | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/bins.csv | - | 43 | 61c85e940304af9ab37294245b684a5368c2a6de0ed79ee364549218517639b8 | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/meta.json | cache/support/leolm-llama2-7b.legacy32/meta.json | 4864 | abccb2da8bb6c93352aca6bce9487e6684ef99a6b5670bfadf3304a2f1ca407a | yes
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/ntrex_bul.csv | - | 28374 | dbd33a6ed2f1015c90e3711f5540ca902b7e2a3337fe38941ee0941510b9ff1e | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/ntrex_ces.csv | - | 28453 | 109b81b258680627ae3ae6e2bc1ca6a3c027a790a29ddc84c1dd92fb54018e09 | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/ntrex_deu.csv | - | 28539 | 7c07c41005ea06f8929bde2c3eda7a0cbdd909f924e368007f672613373bc757 | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/ntrex_ell.csv | - | 28514 | 720cf0c1d11018c7a80a0431898e4753b5aa9bf5142c5e68812bad19587d8b89 | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/ntrex_eng.csv | - | 28668 | 2f27cedca78f26335b40a639b14bbe4b6e880984144aa643ea5b6cccc939600a | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/ntrex_pol.csv | - | 28368 | 9739e23d425505025420d68f7a04289802580f0ed835de6e4bf582285ce6c1b9 | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/ntrex_tur.csv | - | 28385 | 4f88371d2e240d7e9296bccf8dc6de7ac60b6abee529b2c53e658e2a90fc176c | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/ntrex_ukr.csv | - | 28380 | af0e52b574b77d782116e6db7f8e3c7e87243eb53e8907294a9ccb98121ba269 | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/windows.csv | cache/support/leolm-llama2-7b.legacy32/windows.csv | 233401 | 33d2d5fcf1eb9017552ad1af3b62befa8c0eccf1661d792d6ee670cf842936b8 | yes
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/wmt24pp_deu.csv | - | 29010 | fdb3dd8a0377cca26fcf8e2a39b853a412632cb953c0020aaec62a464b0a43b9 | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/wmt24pp_eng.csv | - | 29090 | dc9edf278fd58885bf1cbec9121530f63c1e4df7737303f6cbb49f7cc520ce1a | no
results/2026-12-22_support/data/leolm-llama2-7b.legacy32/wmt24pp_pol.csv | - | 28859 | 5808647c6c02c519a8b30c82792e28ce481987dcbce9db0310d49ca971b7d99c | no
results/2026-12-22_support/data/llama-2-7b.legacy32/bins.csv | - | 43 | 61c85e940304af9ab37294245b684a5368c2a6de0ed79ee364549218517639b8 | no
results/2026-12-22_support/data/llama-2-7b.legacy32/meta.json | cache/support/llama-2-7b.legacy32/meta.json | 4859 | 59a892fa80a7c97b606b1e446ef2a9700b734ca7492ed309e06330ba4af9bbca | yes
results/2026-12-22_support/data/llama-2-7b.legacy32/ntrex_bul.csv | - | 28520 | 6fde9b611b283aaf0eff415a28eefa8284dd17a65b27015ed397b55e16362d2c | no
results/2026-12-22_support/data/llama-2-7b.legacy32/ntrex_ces.csv | - | 28534 | 301fe2ec4ecf1bf9ed6660e659836af6d1a8fb5f8547426fb08b8577632e6b38 | no
results/2026-12-22_support/data/llama-2-7b.legacy32/ntrex_deu.csv | - | 28600 | 33e96a617ee8c46f4825cee422a9a25bf1ccbad4521920f561dd765075521f10 | no
results/2026-12-22_support/data/llama-2-7b.legacy32/ntrex_ell.csv | - | 28511 | f7efef8ecf769c1cd144575b503d27bf01a2c8d2e1451ee36b20911bc9c308b4 | no
results/2026-12-22_support/data/llama-2-7b.legacy32/ntrex_eng.csv | - | 28701 | 47f73567ac30545a95b038a837446e8e9954fd97464ad3f1f8a19ec0cfaf1ed2 | no
results/2026-12-22_support/data/llama-2-7b.legacy32/ntrex_pol.csv | - | 28445 | 9c1cc44a4ad3580f2961516064ee6b84c56101760874eab7f0cd61fa6842bad9 | no
results/2026-12-22_support/data/llama-2-7b.legacy32/ntrex_tur.csv | - | 28411 | a1798f4555f8620a2d703bf951d8776b4a32fb97b3ceb94b5791030d203d95d6 | no
results/2026-12-22_support/data/llama-2-7b.legacy32/ntrex_ukr.csv | - | 28465 | 7807d1f124fd84ca95fbe8f1866bee7b0d495959cf203834267121c6ee4fdd47 | no
results/2026-12-22_support/data/llama-2-7b.legacy32/windows.csv | cache/support/llama-2-7b.legacy32/windows.csv | 233674 | d28771de8f71569877885d4536b4e3cc3270ce5fb39e9a206d725a63f75f46d3 | yes
results/2026-12-22_support/data/llama-2-7b.legacy32/wmt24pp_deu.csv | - | 29046 | 8ff5df2c03ec19ace7bf315faec80364a2274e4b358d4b56c97d28e4835450e7 | no
results/2026-12-22_support/data/llama-2-7b.legacy32/wmt24pp_eng.csv | - | 29157 | 55fa1ed3f2d4128f61fb07b4be574f7d7de829a2a1c513a6d17ee248eaa1a57d | no
results/2026-12-22_support/data/llama-2-7b.legacy32/wmt24pp_pol.csv | - | 28939 | 0b8fb065d46f1e6dbe653e7a3764b59646ce80a1f0a30713d6a7d0054f85f139 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/bins.csv | - | 43 | 61c85e940304af9ab37294245b684a5368c2a6de0ed79ee364549218517639b8 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/meta.json | cache/support/occiglot-7b.legacy32/meta.json | 6668 | 306f1a739adc4244071f53a04e1d988b3bc61d0fa477a0e439ea79abf3de6d47 | yes
results/2026-12-22_support/data/occiglot-7b.legacy32/ntrex_bul.csv | - | 28434 | 296e2fd1d9917968d90612c49b41a2edf8c975471c95f26490114886b5f88df7 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/ntrex_ces.csv | - | 28503 | 7a2e7d44cdac311f26b5cf62523012ee9f7511ccef0df7669f44753453879961 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/ntrex_deu.csv | - | 28693 | 491e33a8967361c8c9f93cae423efeec99f7dc36bd2865b3a4400500f2720e42 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/ntrex_ell.csv | - | 28479 | c13bddc1d0243ca330c1fda117e6e8705fdbb0b23f0c4ca1e18a5952b70002e9 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/ntrex_eng.csv | - | 28718 | 394f7eeea2347c2aff5f8382a971b57c04528989835cc07f1031a485c30d3047 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/ntrex_pol.csv | - | 28457 | 9cc30921da8c4897a7edfd7f1a8467f52f405b99a37917af3f53d6d49d5e06e6 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/ntrex_tur.csv | - | 28446 | 7ea458851d8aba5ede315f8de01e6703aab99344fd07ebbc9a552cf4a5f6f0e7 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/ntrex_ukr.csv | - | 28529 | b2c05fb76f7e7281f9f215c1f7f26267dfa77ea6f8997702f86ad27469d9f65c | no
results/2026-12-22_support/data/occiglot-7b.legacy32/windows.csv | cache/support/occiglot-7b.legacy32/windows.csv | 341399 | 3b2fb32516817cd12e0b14a4d745181ed1c69d166e7702af97a6b9da7f97579c | yes
results/2026-12-22_support/data/occiglot-7b.legacy32/wmt24pp_bul.csv | - | 28915 | 442e18a429746d7a006cfb667ae2241168c5f833fa2fe77d81d3c25c0635fc76 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/wmt24pp_ces.csv | - | 28928 | 17c5a804495ca17e37128cf1f87996a7bbfb777c5c8fc73484d3194eff933f41 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/wmt24pp_deu.csv | - | 29079 | 11518e8e8f2db224f53ef32e7ddfa4420207190b6a7a9675a2e0893ff6272d7c | no
results/2026-12-22_support/data/occiglot-7b.legacy32/wmt24pp_ell.csv | - | 28957 | f3306d55a1ce1252ed5b1481f1b70352f2085184cbbcc23b06c4d6f565bb75d7 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/wmt24pp_eng.csv | - | 29166 | a4fc43a0b2ac426ddfd469481c9f8caf8f773bcf47677f0524578068f9085aa5 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/wmt24pp_pol.csv | - | 28973 | e643b1b2bbfd464384fe585eda753f46f70c84f0d681669385af2cecf6b1b838 | no
results/2026-12-22_support/data/occiglot-7b.legacy32/wmt24pp_tur.csv | - | 28889 | 7577db69769ac24daef1bb386edb573a1879ebce19b23e0890026f0728c1459c | no
results/2026-12-22_support/data/occiglot-7b.legacy32/wmt24pp_ukr.csv | - | 28947 | e7b8fd5591448f2dd387570bc40c361872c87202b1eb142ecfce24dd3875239e | no
results/2026-12-22_support/data/qra-7b.legacy32/bins.csv | - | 43 | 61c85e940304af9ab37294245b684a5368c2a6de0ed79ee364549218517639b8 | no
results/2026-12-22_support/data/qra-7b.legacy32/meta.json | cache/support/qra-7b.legacy32/meta.json | 4828 | b26d82f9a274f3ddb21205c24d07b1297f45800adf55e0cd20fdd80f30f9e317 | yes
results/2026-12-22_support/data/qra-7b.legacy32/ntrex_bul.csv | - | 28430 | da47e90e2ed90cac9d0b9aaa5f610e4e8eae1d9b66ef63c09b0db10b2c264717 | no
results/2026-12-22_support/data/qra-7b.legacy32/ntrex_ces.csv | - | 28424 | 40032ff8a56bae23329f6f0d5786943756e6cc0af3af3f6e0e49084dd7d6d016 | no
results/2026-12-22_support/data/qra-7b.legacy32/ntrex_deu.csv | - | 28531 | c6b26fd6b6420f3094ca786953d708511ae066d3b8d29bb2b9f8bbbc3e2dc88a | no
results/2026-12-22_support/data/qra-7b.legacy32/ntrex_ell.csv | - | 28571 | 7aa169be32565ea5b230f7c2aecb8a4e1b007eebb0100a2c6547b6535e685913 | no
results/2026-12-22_support/data/qra-7b.legacy32/ntrex_eng.csv | - | 28727 | 137b7d892137974822e3135d9c7aeb6ac744c520ad429acc656a0365d776af55 | no
results/2026-12-22_support/data/qra-7b.legacy32/ntrex_pol.csv | - | 28455 | 2951cecc31be7cefae0efbf74bf2334c6135ef90d1bd27911edea9ce05cd5d37 | no
results/2026-12-22_support/data/qra-7b.legacy32/ntrex_tur.csv | - | 28451 | b93a33fc6163ceefc445c138a9c372384cd7984c3a33f633ff72840ada791b20 | no
results/2026-12-22_support/data/qra-7b.legacy32/ntrex_ukr.csv | - | 28457 | 43b4292fcf71950a281967fd05bd804acca9bb1df254a154d3f4457c574d8d4c | no
results/2026-12-22_support/data/qra-7b.legacy32/windows.csv | cache/support/qra-7b.legacy32/windows.csv | 233506 | 19a08970a02f13c816475abacf016dcb70ba89b6545f0cee14e0d48c8d2aa5b1 | yes
results/2026-12-22_support/data/qra-7b.legacy32/wmt24pp_deu.csv | - | 28977 | 0e252d89177ce75de63633d5348830a92f2c55647681278be4d59633d8ba7632 | no
results/2026-12-22_support/data/qra-7b.legacy32/wmt24pp_eng.csv | - | 29164 | 9049506d0dbe11ebefe35676f61d6bd1b71f96a8deb09b1e50afbb369dcd28ae | no
results/2026-12-22_support/data/qra-7b.legacy32/wmt24pp_pol.csv | - | 28862 | 0526c994007da53e6fa6e53a74a3026243cfde023e9f90393b6c3207894c9fad | no
```

## 3. Pool A: точний exclude-список і перевірка 19 моделей

`metrics_core.pool_a_cells()` бере моделі з `load_support_models()` (експорт `cache/support` + `cache/b1` + `cache/pool_extra`), відкидає `adapted` із `ADAPT_PAIRS.csv` і родину `Qwen2.5`. Після переходу на `bits@6b384dbf` без нових виключень виходить **22** моделей — Pool A зламався б (було 19).
Точний новий exclude-список (нормалізовані ключі `norm(repo)`, як у `metrics_core.norm`):

```python
POOL_A_NEW_EXCLUDES = {
    "llama-2-7b-hf",
    "occiglot-7b-de-en",
    "qwen3-8b-base",
    "qra-7b",
    "leo-hessianai-7b",
    "bggpt-7b-instruct-v0.2",
}
# llama-2-7b-hf       <- dir llama-2-7b.legacy32 (NousResearch/Llama-2-7b-hf): база D-A13, не в ADAPT_PAIRS
# occiglot-7b-de-en    <- dir occiglot-7b.legacy32 (occiglot/occiglot-7b-de-en): D-A14, не в ADAPT_PAIRS
# qwen3-8b-base        <- dir qwen3-8b.legacy32 у cache/b1 (Qwen/Qwen3-8B): поза пулом 19 (окремий виняток A9б/A9в)
# qra-7b               <- dir qra-7b.legacy32 (OPI-PG/Qra-7b): вже в ADAPT_PAIRS, лишаємо явно
# leo-hessianai-7b     <- dir leolm-llama2-7b.legacy32 (LeoLM/leo-hessianai-7b): вже в ADAPT_PAIRS, лишаємо явно
# bggpt-7b-instruct-v0.2 <- dir bggpt-7b.legacy32 (INSAIT-Institute/BgGPT-7B-Instruct-v0.2): вже в ADAPT_PAIRS, лишаємо явно
```

Перевірка: до явних excludes (але вже без `adapted` і `Qwen2.5`) — **22** моделей; після — **19** рівно. Три ключі, які треба виключити додатково (бо не в `ADAPT_PAIRS`): `llama-2-7b-hf`, `occiglot-7b-de-en`, `qwen3-8b-base`; решта три (`qra-7b`, `leo-hessianai-7b`, `bggpt-7b-instruct-v0.2`) вже в `adapted`, але входять у явний список для ясності.

Той самий фільтр на `bits@1370bd02` (v6) дає ті самі 19 ключів (перевіряє `test_release_v7_pool_a.py`):

- `eurollm-1.7b`
- `falcon3-3b-base`
- `gemma-2-2b-it`
- `gemma-2-9b-it`
- `gemma-3-12b-pt`
- `gemma-3-4b-it`
- `gemma-3-4b-pt`
- `granite-3.3-2b-base`
- `llama-3.1-8b`
- `llama-3.2-1b`
- `llama-3.2-3b`
- `mistral-7b-v0.1`
- `olmo-2-0425-1b`
- `phi-4-mini-instruct`
- `qwen3-1.7b-base`
- `qwen3-14b-base`
- `salamandra-2b`
- `smollm3-3b-base`
- `tinyllama-1.1b-intermediate-step-1431k-3t`

Відповідність нових каталогів `cache/support` → ключ моделі:

| каталог | repo | `norm(repo)` | family | pool | в ADAPT_PAIRS |
|---|---|---|---|---|---|
| `bggpt-7b.legacy32` | `INSAIT-Institute/BgGPT-7B-Instruct-v0.2` | `bggpt-7b-instruct-v0.2` | Mistral | 0 | yes |
| `leolm-llama2-7b.legacy32` | `LeoLM/leo-hessianai-7b` | `leo-hessianai-7b` | Llama-2 | 0 | yes |
| `llama-2-7b.legacy32` | `NousResearch/Llama-2-7b-hf` | `llama-2-7b-hf` | Llama-2 | 0 | no |
| `occiglot-7b.legacy32` | `occiglot/occiglot-7b-de-en` | `occiglot-7b-de-en` | Mistral | 0 | no |
| `qra-7b.legacy32` | `OPI-PG/Qra-7b` | `qra-7b` | Llama-2 | 0 | yes |
| `cache/b1/qwen3-8b.legacy32` | `Qwen/Qwen3-8B-Base` | `qwen3-8b-base` | Qwen3 | — | no (окремий виняток A9б) |

## 4. Ліцензії з карток HF (read-only, 26.12.2026) + WMT18/20/23

Картки читано `curl -fsSL https://huggingface.co/<repo>/raw/<revision>/README.md` (без токенів/авторизації; лише публічні картки; нічого не завантажувано у вагах/текстах).

| Модель (repo) | revision | роль | license із картки | файл/рядок картки | raw URL (read-only) |
|---|---|---|---|---|---|
| `OPI-PG/Qra-7b` | `638ecc88465b01129541b97df38a6467c256d963` | adapted PL (D-A13/D2) | `license: llama2` (YAML); текст: LLama 2 Community License Agreement | frontmatter + таблиця Model details | https://huggingface.co/OPI-PG/Qra-7b/raw/638ecc88465b01129541b97df38a6467c256d963/README.md |
| `LeoLM/leo-hessianai-7b` | `88c5ac07006ea8f1b5d10aa4f03f0d624dd27e56` | adapted DE (D-A13/D2) | YAML `license` відсутній; текст: Llama-2 community license (посилання на LLAMA 2 COMMUNITY LICENSE AGREEMENT) | вступ + Model Details | https://huggingface.co/LeoLM/leo-hessianai-7b/raw/88c5ac07006ea8f1b5d10aa4f03f0d624dd27e56/README.md |
| `INSAIT-Institute/BgGPT-7B-Instruct-v0.2` | `27d7711b0afb0aa2d5edb6a0b5780aff371b662a` | adapted BG (D-A13, новий словник) | `license: apache-2.0`; текст: Apache 2.0 | frontmatter + текст | https://huggingface.co/INSAIT-Institute/BgGPT-7B-Instruct-v0.2/raw/27d7711b0afb0aa2d5edb6a0b5780aff371b662a/README.md |
| `occiglot/occiglot-7b-de-en` | `38ade6647746e49e5ac9c1075dda757f19bdb5f0` | adapted DE control (D-A14) | `license: apache-2.0`; текст: Apache 2.0 | frontmatter + Model details | https://huggingface.co/occiglot/occiglot-7b-de-en/raw/38ade6647746e49e5ac9c1075dda757f19bdb5f0/README.md |
| `NousResearch/Llama-2-7b-hf` | `8efe6c9b93655b934e27bd9981e3ec13e55aee9d` | base Llama-2 (D-A13/D2) | YAML `license` відсутній; gated; текст: Use governed by Meta license (Llama 2 Community License Agreement), meta-llama/Llama-2-7b-hf | frontmatter + Model Details note | https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/8efe6c9b93655b934e27bd9981e3ec13e55aee9d/README.md |

Для `DATA_AND_MODEL_LICENSES.md`: додати рядки вище (Qra-7b — `llama2`, LeoLM-Llama2 — `llama2 (card text)`, BgGPT-7B — `apache-2.0`, Occiglot-7B — `apache-2.0`, NousResearch Llama-2 base — `llama2 (gated Meta Llama 2 license)`); наявний рядок `CYFRAGOVPL/Llama-PLLuM-8B-base-2412` назвати як у картці/ADAPT_PAIRS (`CYFRAGOVPL/Llama-PLLuM-8B-base` @5f6d2690) за бажанням; оновити note «updated 9-pair/8-pair D2» → 11-pair NTREX / 8-pair WMT24++.

### WMT18/20/23 (корпуси `cache/direction_rev`, D-A11; вже в пакеті v6, але в ліцензіях відсутні)

- WMT18: https://www.statmt.org/wmt18/translation-task.html (перевірено HTTP 200) — `revces` (cs-en), `revdeu` (de-en), `revtur` (tr-en), `fwd18` (en-cs/de/tr).
- WMT20: https://www.statmt.org/wmt20/translation-task.html (HTTP 200) — `revpol` (pl-en).
- WMT23: https://www.statmt.org/wmt23/translation-task.html (HTTP 200) — `revukr` (uk-en).
- Джерело вікон за `results/2026-12-22_support/wmtrev/ids_meta.json`: «sacrebleu test sets; free for research use, the texts belong to the publishers»; код збору — `scripts/bits_make_wmtrev.py` через https://github.com/mjpost/sacrebleu (release package містить лише числові суми, не текст). Додати в ліцензії рядок WMT18/WMT20/WMT23 (research use; тексти належать видавцям; посилання вище).

## 5. Чернетка `expected_numbers_v7_additions.json`

Файл: `results/2026-12-25_ds/repro/expected_numbers_v7_additions.json` — 94 записів у форматі `{id,label,path,expected,tol[,note]}`: `E22`: 23, `E23`: 8, `E24`: 16, `E25`: 17, `E27`: 25, `E7`: 5. Звірено з `d2_eleven.json`, `da13_cache.json`, `da13_weights.json`, `da14_control.json`, `da12_q4km.json` @6b384dbf.

Ключові значення: E7_nt **0.526 [0.340, 0.737]**, E7_nt_dr 0.311, n=11; E22 (Llama-2) cache NTREX 0.352 [0.302, 0.408], WMT 0.317 [0.274, 0.361], weights 0.300 [0.268, 0.329]; E23 own fall −0.057/−0.091, sibling rise +0.460/+0.441; E24 Occiglot 0.875 [0.806, 0.952]/0.760 [0.702, 0.820], two German −0.133/−0.159, 13%/17%; E25 BgGPT-7B same_text 1.207/0.874/1.185/0.810, weights 1.160/0.800, tokens 0.284/0.310; E27 Q4_K_M 0.175 [0.148, 0.202], 0.414 [0.367, 0.458], 0.846 [0.792, 0.903], placebos 0.028/0.084/0.309, bpw 5.117/4.980/4.824.

Відкриті пункти (у JSON `open_items`): E7_ng/E7_ng_n/E7_l_nt перерахувати або лишити legacy-фільтр; E8 лишається 9/8 (p2 для нових моделей немає); E27 різниці 0.04/0.06/0.15 і 7B German drop 0.23 — paper-only, не в `da12_q4km.json`; E24 `without_english.two German.deu` у JSON має протилежний знак до тексту paper (конвенція Occiglot−LeoLM).

## 6. `test_release_v7_pool_a.py`

Запуск: `python3 results/2026-12-25_ds/repro/test_release_v7_pool_a.py` (CPU, лише `git show`; нічого не пише в репо). Перевіряє: (1) manifest із `release_v7_manifest.json` проти живих `bits@6b384dbf` (список файлів, sha256, bytes, exported-фільтри, dst; 147/81 файлів; 42/31/74; 42/29/10; 2 `meta_bul.json` не експортуються); (2) Pool A: до явних excludes 22, після рівно 19, набір дорівнює 19 моделям із `bits@1370bd02` (v6), і всі 6 нових ключів явно перелічені; (3) `expected_numbers_v7_additions.json`: 94 унікальні ID, усі поля, ключові значення збігаються з закритими JSON; (4) SPEC містить 5 HF-ліцензій і посилання WMT18/20/23.

