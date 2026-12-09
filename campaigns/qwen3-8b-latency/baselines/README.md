# Baselines

One subdirectory per tuning run: `<engine>/<config-name>/` containing the
launch command, the framework and SDK versions, `bench.jsonl` from
`usmith bench --label <engine>`, and the profile/attribution of one decode step.

`gsm8k.json` holds the best baseline's GSM8K score (`scripts/gsm8k_gate.py --save`).
