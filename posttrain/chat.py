"""SFT example construction: chat formatting and label masking. YOURS.

The core idea pinned here: in SFT you train on the ASSISTANT tokens only.
Prompt tokens go into the context but their label is -100 (the ignore_index
of F.cross_entropy), so the model is never penalized for "predicting" the
user's words.

Contract (pinned by tests/test_chat.py — pure token-id level, no tokenizer):
- `build_sft_example(prompt_ids, response_ids, max_len, pad_id)` returns
  (input_ids, labels), both lists of length min(len(prompt)+len(response), max_len):
  - input_ids = prompt_ids + response_ids, truncated to max_len from the RIGHT
    (keep the prompt start; a truncated response is still supervised up to the cut);
  - labels match input_ids positionally, with -100 over every prompt position
    and the real token id over every response position;
  - NO padding here (batching pads later; pad_id is accepted for signature
    stability and ignored for now).
- `pad_batch(examples, pad_id)` right-pads a list of (input_ids, labels) to
  the longest example: input_ids padded with pad_id, labels padded with -100;
  returns (input_ids_tensor, labels_tensor, attention_mask_tensor), all
  (B, T_max) int64, mask 1 over real tokens and 0 over padding.

On the GPU box, prompt_ids/response_ids come from the Qwen tokenizer's chat
template (see scripts/); these functions stay tokenizer-agnostic.
"""

import torch


def build_sft_example(prompt_ids, response_ids, max_len: int, pad_id: int = 0):
    input_ids = prompt_ids + response_ids
    input_ids = input_ids[:max_len]
    labels = [-100] * len(prompt_ids) + response_ids
    labels = labels[:max_len]
    return input_ids, labels


def pad_batch(examples, pad_id: int = 0):
    T_max = 0
    for input_id, _ in examples:
        if len(input_id) > T_max:
            T_max = len(input_id)
    input_ids = []
    labels = []
    attention_masks = []
    for input_id, label in examples:
        input_id_padded = input_id + [pad_id] * (T_max - len(input_id))
        input_ids.append(input_id_padded)
        label_tensor_padded = label + [-100] * (T_max - len(input_id))
        labels.append(label_tensor_padded)
        attention_mask = [1] * len(input_id) + [0] * (T_max - len(input_id))
        attention_masks.append(attention_mask)
    input_id_tensor = torch.tensor(input_ids, dtype=torch.int64)
    label_tensor = torch.tensor(labels, dtype=torch.int64)
    attention_mask_tensor = torch.tensor(attention_masks, dtype=torch.int64)
    return input_id_tensor, label_tensor, attention_mask_tensor