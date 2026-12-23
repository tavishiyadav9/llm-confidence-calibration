"""Runs the study: python run_study.py --out results [--limit 50]

Each stage is saved as soon as it finishes, and finished stages are not run again.
"""
import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from config import Settings
from data import fetch_passages, load_questions, overlap
from metrics import fit_temperature, paired_bootstrap, summarize, temperature_split
from prompts import build_prompt


def write(path, value):
    path.write_text(json.dumps(value, indent=1))


def evaluate(scores, key, settings):
    options = {"bins": settings.bins, "high": settings.high_confidence}
    fit, held_out = temperature_split(len(key), settings.temperature_share, settings.seeds[0])
    report = {"systems": {}, "differences_from_base": {}}
    for name, s in scores.items():
        t = fit_temperature(s[fit], key[fit])
        report["systems"][name] = {
            "all_questions": summarize(s, key, **options),
            "temperature": t,
            "held_out_before": summarize(s[held_out], key[held_out], **options),
            "held_out_after": summarize(s[held_out], key[held_out], temperature=t, **options)}
        if name != "base":
            report["differences_from_base"][name] = {
                m: paired_bootstrap(scores["base"], s, key, m, **options)
                for m in ("accuracy", "ece", "auroc", "sure_and_wrong")}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    from model import fine_tune, load_model, score

    settings, out = Settings(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, test = load_questions(settings)
    repeated = overlap(train, test)
    train = [row for i, row in enumerate(train) if i not in set(repeated)]
    test = test[:args.limit] if args.limit else test
    key = np.array([row["answer"] for row in test])
    record = {"settings": settings.to_dict(), "limit": args.limit, "python": platform.python_version(),
              "packages": {p: version(p) for p in ("torch", "transformers", "peft", "bitsandbytes")},
              "training_questions_also_in_test": repeated, "seconds": {}, "letter_share": {}}

    passages_file = out / "passages.json"
    if not passages_file.exists():
        passages, sources = fetch_passages(settings)
        write(passages_file, {"sources": sources, "passages": passages})
    passages = json.loads(passages_file.read_text())["passages"]
    from retrieval import find_passages
    found = find_passages([row["question"] for row in test], passages, settings)
    prompts = {"base": [build_prompt(r) for r in test],
               "rag": [build_prompt(r, p) for r, p in zip(test, found)]}
    # The main fine-tuned model comes first, then the same training with other seeds.
    trained = {"fine_tuned" if i == 0 else f"fine_tuned_seed_{seed}": seed
               for i, seed in enumerate(settings.seeds)}

    record_file = out / "run_record.json"
    if record_file.exists():
        earlier = json.loads(record_file.read_text())
        record.update(seconds=earlier["seconds"], letter_share=earlier["letter_share"])
    scores, tokenizer, model = {}, None, None
    for name in ("base", "rag", *trained):
        file = out / f"{name}_scores.json"
        if file.exists():
            scores[name] = np.array(json.loads(file.read_text()))
            continue
        if name in trained:
            adapter, training_file = out / f"{name}_adapter", out / f"{name}_training.json"
            if not training_file.exists():
                model = None
                tokenizer, model = load_model(settings)
                model, training = fine_tune(model, tokenizer, train, settings, trained[name])
                model.save_pretrained(adapter)
                write(training_file, training)
            model = None
            tokenizer, model = load_model(settings, adapter)
        elif model is None:
            tokenizer, model = load_model(settings)
        started = time.time()
        scores[name], share = score(model, tokenizer, prompts.get(name, prompts["base"]),
                                    settings.batch_size)
        record["seconds"][name] = time.time() - started
        record["letter_share"][name] = {"mean": float(share.mean()), "lowest": float(share.min()),
                                        "under_half": int((share < 0.5).sum())}
        write(out / f"{name}_letter_share.json", share.tolist())
        write(file, scores[name].tolist())
        write(record_file, record)
        print(name, "finished in", round(record["seconds"][name]), "seconds", flush=True)

    write(out / "answer_key.json", key.tolist())
    write(out / "report.json", evaluate(scores, key, settings))
    print((out / "report.json").read_text())


if __name__ == "__main__":
    main()
