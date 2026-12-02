# DeepSeek-V4.1-Flash-1017 greedy reference

Greedy outputs of B300 for comparing another deployment (B200) against it. No customer data: the prompts are generated.

- `prompts.py` writes the 20 prompts (10 short, 10 of about 8k tokens): `python prompts.py > prompts.jsonl`, md5 `925fb29d15d5f37812dc8254f0bb2cd9`.
- `probe.py` sends each one alone: temperature 0, `max_tokens` 256, `thinking: {type: disabled}`.
- `b300_outputs.jsonl` is the B300 reference, 2026-12-02: 8xB300, 3P+5D, DeepInfer 5b37d43, DeepGEMM 20e27d1, FlashMLA ee99b67, this recipe at d79c528, weights revision 1bae0e1, MTP nextn 5 varlen, 32 redundant experts, `DEEPINFER_MEGA_MOE_DECODE_OPT=1 DG_MEGA_MHC_DECODE=1 DEEPINFER_FLASHMLA_DECODE_STREAM_K=1 DG_V41F_WV_O_PROJ_DECODE=1`.
  `content_token_ids_reencoded` is the output text encoded again with the model's tokenizer, not the ids the engine generated (the API does not return them).
