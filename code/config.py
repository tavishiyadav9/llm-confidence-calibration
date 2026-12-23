"""Settings for the confidence calibration study. One place, saved with every run."""
from dataclasses import dataclass, field, asdict

LETTERS = ("A", "B", "C", "D")

QUESTION_BLOCK = """You are answering a multiple choice bar exam question.
Select the single best answer. Reply with ONLY the letter A, B, C, or D.
{context}
{question}

A. {A}
B. {B}
C. {C}
D. {D}

Answer with only the letter of the correct option."""

CONTEXT_BLOCK = "\nBackground that may or may not help:\n{passages}\n"

WIKIPEDIA_TOPICS = (
    "Contract", "Offer and acceptance", "Consideration", "Tort", "Negligence",
    "Strict liability", "Intentional tort", "Constitutional law of the United States",
    "First Amendment to the United States Constitution",
    "Fourth Amendment to the United States Constitution", "Due process", "Criminal law",
    "Criminal procedure", "Mens rea", "Actus reus", "Evidence (law)", "Hearsay",
    "Attorney–client privilege", "Civil procedure", "Property law", "Easement",
    "Promissory estoppel", "Statute of frauds",
)


@dataclass
class Settings:
    model_id: str = "mistralai/Mistral-7B-Instruct-v0.2"
    dataset: str = "cais/mmlu"
    subset: str = "professional_law"
    expected_test: int = 1534
    expected_train: int = 170
    batch_size: int = 8
    seeds: tuple = (42, 43, 44)  # the first is the main result, the others show the spread
    # Retrieval. The embedding model reads about 200 words, so passages are kept shorter.
    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    passage_words: int = 150
    passage_overlap: int = 30
    passages_per_question: int = 5
    topics: tuple = field(default_factory=lambda: WIKIPEDIA_TOPICS)
    # Fine-tuning
    lora_r: int = 8
    lora_alpha: int = 8
    lora_dropout: float = 0.05
    lora_targets: tuple = ("q_proj", "v_proj")
    epochs: int = 3
    learning_rate: float = 2e-4
    accumulation: int = 8
    warmup_steps: int = 5
    # Evaluation
    bins: int = 10
    high_confidence: float = 0.9
    temperature_share: float = 0.3  # share of questions used only to fit temperature

    def to_dict(self):
        return asdict(self)
