import torch

from posttrain.chat import build_sft_example, pad_batch


def test_masks_prompt_supervises_response():
    ids, labels = build_sft_example([1, 2, 3], [4, 5], max_len=10)
    assert ids == [1, 2, 3, 4, 5]
    assert labels == [-100, -100, -100, 4, 5]


def test_truncates_from_the_right():
    ids, labels = build_sft_example([1, 2, 3], [4, 5, 6], max_len=4)
    assert ids == [1, 2, 3, 4]
    assert labels == [-100, -100, -100, 4]


def test_prompt_longer_than_max_len():
    ids, labels = build_sft_example([1, 2, 3, 4, 5], [6], max_len=3)
    assert ids == [1, 2, 3]
    assert labels == [-100, -100, -100]


def test_pad_batch():
    examples = [
        ([1, 2], [-100, 2]),
        ([3, 4, 5], [-100, 4, 5]),
    ]
    input_ids, labels, mask = pad_batch(examples, pad_id=0)

    assert input_ids.shape == labels.shape == mask.shape == (2, 3)
    assert input_ids.dtype == labels.dtype == torch.int64

    assert input_ids[0].tolist() == [1, 2, 0]
    assert labels[0].tolist() == [-100, 2, -100], "padding is masked in labels"
    assert mask[0].tolist() == [1, 1, 0]

    assert input_ids[1].tolist() == [3, 4, 5]
    assert labels[1].tolist() == [-100, 4, 5]
    assert mask[1].tolist() == [1, 1, 1]
