# How to use

Open a terminal in this folder.

## 1. Train

```bash
python3 train.py --steps 1000
```

When it finishes, it saves `model.pt` in this folder.

## 2. Get an output

```bash
python3 train.py --sample --text "Hello"
```

It prints 32 characters inside quotation marks. Copy only the characters between the quotation marks.

For more variation, use a higher temperature, such as `-t 2`:

```bash
python3 train.py --sample -t 2 --text "Hello"
```

## 3. Check if those characters are in the training data

Run this command, replacing `PASTE_THE_COPIED_CHARACTERS_HERE` with what you copied:

```bash
grep -F -- 'PASTE_THE_COPIED_CHARACTERS_HERE' training_data.txt
```

Keep the single quotes around the copied characters.

- **Nothing is printed:** those characters are not in `training_data.txt`.
- **A line is printed:** those characters are in `training_data.txt`.
