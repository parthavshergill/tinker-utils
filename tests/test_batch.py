from __future__ import annotations

from tinker_utils.batch import padding_stats


def test_padding_stats():
    stats = padding_stats([128, 512, 256])
    assert stats["batch_tokens"] == 896
    assert stats["max_len"] == 512
    assert round(stats["pad_ratio"], 2) == 0.42  # (512*3-896)/(512*3) ≈ 0.4167
