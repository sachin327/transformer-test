"""
PyTorch dataset + dataloader to create (inputs, labels) batches for causal LM training.

- Input: text file where each line is a text sequence.
- Tokenizer: a callable `tokenizer(text) -> List[int]` must be provided by the user.
- The dataset will prepend BOS and append EOS to each tokenized line.
- It will create sliding windows of length `context_length` (default stride=1).
- `inputs` are windows of token ids.
- `labels` are the next-token targets for every position in the window (shifted left by 1).
- No `-100` is used. Positions with no valid next token are filled with EOS token id.

Example usage at bottom shows how to construct a DataLoader and iterate batches.
"""

from typing import Callable, List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader, random_split

from tokenizer import Tokenizer


class CausalLMWindowDataset(Dataset):
    """Dataset that converts lines of text into input/label windows for causal LM.

    Args:
        file_path: path to a text file where each line is an example sequence.
        tokenizer: callable that maps text -> List[int] (token ids).
        bos_id: int id for BOS token (prepended to sequence).
        eos_id: int id for EOS token (appended to sequence and used for padding/unused labels).
        context_length: window length the model consumes.
        stride: sliding window stride (default 1). If you prefer non-overlapping windows use stride=context_length.
        max_lines: optional int to limit number of lines read (useful for debugging).
    """

    def __init__(
        self,
        file_path: str,
        tokenizer: Callable[[str], List[int]],
        bos_id: int,
        eos_id: int,
        context_length: int,
        stride: int = 1,
        max_lines: Optional[int] = None,
    ):
        self.file_path = file_path
        self.tokenizer = tokenizer
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.context_length = context_length
        self.stride = stride
        self.max_lines = max_lines

        # Preprocess all windows into memory for simplicity. If you have a huge corpus
        # you can change this to an IterableDataset that yields windows on the fly.
        self.windows = self._build_windows()

    def _line_to_ids(self, line: str) -> List[int]:
        """Tokenize line and add BOS/EOS tokens."""
        tokens = self.tokenizer.encode(line.strip())
        # ensure tokens is a list of ints
        if not isinstance(tokens, list):
            tokens = list(tokens)
        return [self.bos_id] + tokens + [self.eos_id]

    def _build_windows(self) -> List[Tuple[List[int], List[int]]]:
        windows: List[Tuple[List[int], List[int]]] = []
        with open(self.file_path, "r", encoding="utf-8") as f:
            for i, raw_line in enumerate(f):
                if self.max_lines is not None and i >= self.max_lines:
                    break
                line = raw_line.rstrip("\n")
                if line == "":
                    # skip empty lines (or you can treat them as just BOS+EOS)
                    continue
                ids = self._line_to_ids(line)

                # create sliding windows of size context_length
                # For each window `input_window`, the `label_window` is the next-token for each position.
                # If the window extends beyond the available tokens, we pad inputs with EOS and
                # set corresponding labels to EOS (no -100 used).
                n = len(ids)
                start = 0
                # We still want to create at least one window for short sequences
                while start < n:
                    input_window = ids[start : start + self.context_length]
                    # if input_window is shorter than context_length, pad with eos
                    if len(input_window) < self.context_length:
                        pad_len = self.context_length - len(input_window)
                        input_window = input_window + [self.eos_id] * pad_len

                    # labels are the next token after each input position
                    # That corresponds to ids[(start+1) : (start+1+context_length)]
                    label_window = ids[start + 1 : start + 1 + self.context_length]
                    if len(label_window) < self.context_length:
                        pad_len = self.context_length - len(label_window)
                        # fill missing labels with EOS (no -100)
                        label_window = label_window + [self.eos_id] * pad_len

                    windows.append((input_window, label_window))

                    # advance by stride; stop if we are at the end and we already produced the final window
                    if start + self.context_length >= n:
                        break
                    start += self.stride
        return windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.LongTensor, torch.LongTensor]:
        input_ids, label_ids = self.windows[idx]
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(
            label_ids, dtype=torch.long
        )


def collate_fn(
    batch: List[Tuple[torch.LongTensor, torch.LongTensor]],
) -> Tuple[torch.LongTensor, torch.LongTensor]:
    """Collate that stacks inputs and labels into tensors of shape (B, context_length).

    batch: list of tuples (input_tensor, label_tensor) where both are 1-D tensors of length context_length.
    Returns: inputs (B, context_length), labels (B, context_length)
    """
    inputs = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.stack([item[1] for item in batch], dim=0)
    return inputs, labels


# -------------------- Example usage --------------------
if __name__ == "__main__":

    file_path = "data/sample.txt"  # each line is a sentence
    BOS_ID = 500
    EOS_ID = 501
    CONTEXT_LENGTH = 8
    BATCH_SIZE = 3
    STRIDE = 1  # set to CONTEXT_LENGTH for non-overlapping windows
    tokenizer = Tokenizer()

    dataset = CausalLMWindowDataset(
        file_path=file_path,
        tokenizer=tokenizer,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        context_length=CONTEXT_LENGTH,
        stride=STRIDE,
    )

    # split into train/val
    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    dataloader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )

    # iterate one batch and show shapes
    for inputs, labels in dataloader:
        print("inputs.shape:", inputs.shape)  # (BATCH_SIZE, CONTEXT_LENGTH)
        print("labels.shape:", labels.shape)  # (BATCH_SIZE, CONTEXT_LENGTH)
        print("inputs:\n", inputs)
        print("labels:\n", labels)

    # Notes:
    # - This implementation never uses -100. Missing/unused positions are filled with EOS_ID.
    # - If you want to mask out EOS positions during loss computation, produce an attention mask
    #   or a loss mask in your training loop where mask=labels != EOS_ID.
    # - For large corpora: convert to an IterableDataset that streams windows to avoid storing all windows in memory.
