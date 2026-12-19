**DP-Prompt with google/flan-t5-base on CPU, same 40 prompts as Table 10; target Qwen2.5-0.5B-Instruct. KV: original sensitive word found in the text inverted from the layer-0 value cache.**

| Defence | eps per token | KV TRF1 (%) | Echo rate (%) | Output (%) | Paraphrase / prompt length |
|---|---|---|---|---|---|
| DP-Prompt (T 0.75) | 53.3 | 60.7 ± 10.9 | 16.3 ± 10.0 | 16.3 ± 10.0 | 0.70 |
