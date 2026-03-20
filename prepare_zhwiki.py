# prepare_zhwiki.py
import os
from datasets import load_dataset, Value

OUT_PATH = "input_zhwiki.txt"
DATASET_NAME = "0xDing/wikipedia-cn-20230720-filtered"

def pick_text_column(ds):
    # 找字符串列；优先用 text/content 这种常见名字
    text_cols = []
    for c, feat in ds.features.items():
        if isinstance(feat, Value) and feat.dtype == "string":
            text_cols.append(c)
    for preferred in ["text", "content", "article", "paragraph"]:
        if preferred in text_cols:
            return preferred
    if not text_cols:
        raise RuntimeError(f"No string columns found: {ds.features}")
    return text_cols[0]

def main(max_chars=200_000_000):  # 先写 200MB 左右，够你跑出不错 demo；想全量就调大/去掉限制
    ds = load_dataset(DATASET_NAME, split="train")  # 第一次会下载，数据较大
    text_col = pick_text_column(ds)
    print("Using text column:", text_col)

    written = 0
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for ex in ds:
            s = ex[text_col]
            if not s:
                continue
            # 可选：把很多空行压一下，减少“格式噪声”
            s = "\n".join(line.strip() for line in s.splitlines() if line.strip())
            f.write(s + "\n\n")
            written += len(s) + 2
            if written >= max_chars:
                break

    print(f"Saved to {OUT_PATH}, approx chars: {written}")

if __name__ == "__main__":
    main()
