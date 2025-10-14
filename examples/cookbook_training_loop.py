"""
Example: Minimal SFT loop with Tinker API + tinker_utils (Python-first, no subprocess).

Note: This is a runnable template if you have the Tinker API installed and configured.
"""

import os
from pathlib import Path

import numpy as np

try:
    import jsonlines
    import tinker
    from tinker import types
    from tinker_utils.checkpoint import is_best, record
except Exception:  # pragma: no cover - example only
    tinker = None
    types = None


def main():
    run_dir = Path("exp/piglatin")
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    ckpts_path = run_dir / "checkpoints.jsonl"
    os.environ.setdefault("TKU_RUN_DIR", str(run_dir))

    if tinker is None:
        print("Please install and configure Tinker API to run this example.")
        return

    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model="Qwen/Qwen3-30B-A3B-Base"
    )
    tokenizer = training_client.get_tokenizer()

    def process_example(example: dict, tokenizer) -> types.Datum:
        prompt = f"English: {example['input']}\nPig Latin:"
        ptoks = tokenizer.encode(prompt, add_special_tokens=True)
        pwei = [0] * len(ptoks)
        ctoks = tokenizer.encode(f" {example['output']}\n\n", add_special_tokens=False)
        cwei = [1] * len(ctoks)
        tokens = ptoks + ctoks
        weights = pwei + cwei
        input_tokens = tokens[:-1]
        target_tokens = tokens[1:]
        weights = weights[1:]
        return types.Datum(
            model_input=types.ModelInput.from_ints(tokens=input_tokens),
            loss_fn_inputs=dict(weights=weights, target_tokens=target_tokens),
        )

    examples = [
        {"input": "banana split", "output": "anana-bay plit-say"},
        {"input": "coding wizard", "output": "oding-cay izard-way"},
    ]
    processed_examples = [process_example(ex, tokenizer) for ex in examples]

    best = None
    for step in range(1, 21):
        fwdbwd = training_client.forward_backward(processed_examples, "cross_entropy").result()
        training_client.optim_step(types.AdamParams(learning_rate=1e-4)).result()
        logprobs = np.concatenate([o["logprobs"].tolist() for o in fwdbwd.loss_fn_outputs])
        weights = np.concatenate(
            [ex.loss_fn_inputs["weights"].tolist() for ex in processed_examples]
        )
        loss = float(-np.dot(logprobs, weights) / max(1, weights.sum()))
        # Include optional fields: step_time (s). If you track tokens per step,
        # also log "batch_tokens": <int> for richer comparisons.
        with jsonlines.open(str(metrics_path), mode="a") as w:
            w.write({"step": step, "loss": loss, "step_time": 0.5})

        if is_best(loss=loss, ckpts_path=str(ckpts_path)):
            resume_path = training_client.save_state(name=f"{step:04d}").result().path
            record(step=step, path=resume_path, metrics={"loss": loss}, ckpts_path=str(ckpts_path))
            best = resume_path

    print("Best checkpoint:", best)


if __name__ == "__main__":
    main()
