"""One prompt for every system. Retrieval only adds a background block."""
from config import CONTEXT_BLOCK, LETTERS, QUESTION_BLOCK


def build_prompt(row, passages=None):
    context = CONTEXT_BLOCK.format(passages="\n\n".join(passages)) if passages else ""
    body = QUESTION_BLOCK.format(context=context, question=row["question"],
                                 **{letter: row[letter] for letter in LETTERS})
    return f"[INST] {body} [/INST]"


def encode_example(tokenizer, prompt, answer):
    """Token ids and labels for training. Only the answer letter is scored. Nothing is cut."""
    prompt_ids = tokenizer(prompt)["input_ids"]
    full_ids = tokenizer(f"{prompt} {answer}")["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids or len(full_ids) != len(prompt_ids) + 1:
        raise ValueError("The answer must be exactly one token after the prompt")
    return full_ids, [-100] * len(prompt_ids) + full_ids[-1:]


def letter_token_ids(tokenizer):
    """The token the model would write for each letter, read in place after a prompt."""
    probe = build_prompt({"question": "Q", **{letter: "x" for letter in LETTERS}})
    ids = [encode_example(tokenizer, probe, letter)[0][-1] for letter in LETTERS]
    if len(set(ids)) != len(LETTERS):
        raise ValueError(f"Letter tokens are not distinct: {ids}")
    return ids
