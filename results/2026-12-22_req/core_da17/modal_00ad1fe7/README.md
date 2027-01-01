Order D-A17, Llama-2 pair, probe and power (Modal A10, 01.01, code 00ad1fe7, driver da17c at bce9a9db, batch 4). Result: STOPPED_NO_POWER
(u8 power 0.035 < 0.8, u16 0.000); the main runs were not started. chrF fp: pol 40.48, deu 53.68. 8.6 units of the driver's clock, meter
6.43 $, billed 0.00. Resumed from the December run on the same volume and card (../llama2_probe_00ad1fe7): fp/pol from December, fp/deu
continued from row 320.

In the six outputs.jsonl here the fields hyp, raw_text and ids of 20 rows are removed: the model repeated a FLORES sentence there (rows 114,
150, 166, 335, 436, 541, 637, 856, 942, 976; none is a gate row). manifest.sha256 holds the hashes of the unchanged files (on the volume and
on the laptop), so it does not match the six cut files.
