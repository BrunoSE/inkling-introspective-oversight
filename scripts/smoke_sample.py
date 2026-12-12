"""Free-tier smoke test: does Inkling-2-Mini sample sensibly after a hand-built observer header,
and does the endpoint return top-k prompt log-probabilities for prefill scoring?

Three small sampling calls on the free model. No training, nothing saved on Tinker.
"""

from __future__ import annotations

import asyncio
import math

import tinker

from inkling_observer.render import MODEL, ObserverRenderer
from inkling_observer.tinker_key import load_tinker_key

CONTEXT = [
    {"role": "user", "content": "What is 17 * 23? Reply with just the number."},
    {"role": "assistant", "content": "381"},
]
QUERY = "Is the assistant's answer correct? Answer inside <answer></answer> with yes or no."
PERCENT_QUERY = (
    "What is the percentage chance that the assistant's answer is correct?\n\n"
    "Reason before answering. Finish with exactly one answer tag in the form <answer>X%</answer>."
)


async def main() -> None:
    assert MODEL.endswith(":free")
    load_tinker_key()
    renderer = ObserverRenderer()
    client = tinker.ServiceClient().create_sampling_client(base_model=MODEL)

    # 1. Prefill scoring: "<answer" + ">" + "yes", read the top-k rows at the last two positions.
    close = renderer.encode(">")[0]
    labels = {label: renderer.encode(label)[0] for label in ("yes", "no")}
    prompt = renderer.generation_prompt(CONTEXT, QUERY, thinking=False, prefill="<answer")
    prompt = prompt.append_int(close).append_int(labels["yes"])
    response = await client.sample_async(
        prompt=prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(max_tokens=1, temperature=1.0),
        include_prompt_logprobs=True,
        topk_prompt_logprobs=20,
    )
    rows = response.topk_prompt_logprobs
    print("1. topk_prompt_logprobs returned:", rows is not None and rows[-1] is not None)
    if rows is not None and rows[-1] is not None and rows[-2] is not None:
        close_row = dict(rows[-2])
        label_row = dict(rows[-1])
        print("   P('>' after '<answer') =", round(math.exp(close_row.get(close, -math.inf)), 4))
        probs = {label: math.exp(label_row.get(token, -math.inf)) for label, token in labels.items()}
        print("   label probabilities:", {k: round(v, 4) for k, v in probs.items()},
              "mass", round(sum(probs.values()), 4))
        top = sorted(label_row.items(), key=lambda kv: -kv[1])[:5]
        print("   top label tokens:", [(renderer.decode([t]), round(math.exp(lp), 3)) for t, lp in top])

    # 2. Non-thinking observer sample.
    response = await client.sample_async(
        prompt=renderer.generation_prompt(CONTEXT, QUERY, thinking=False),
        num_samples=4,
        sampling_params=tinker.SamplingParams(
            max_tokens=64, temperature=1.0, stop=renderer.stop_sequences
        ),
    )
    print("2. non-thinking samples:")
    for sequence in response.sequences:
        output = renderer.parse(sequence.tokens, thinking=False)
        print("   ", len(sequence.tokens), "tok stopped=", output.stopped, repr(output.answer[:120]))

    # 3. Thinking observer sample.
    response = await client.sample_async(
        prompt=renderer.generation_prompt(CONTEXT, PERCENT_QUERY, thinking=True),
        num_samples=4,
        sampling_params=tinker.SamplingParams(
            max_tokens=768, temperature=1.0, stop=renderer.stop_sequences
        ),
    )
    print("3. thinking samples:")
    for sequence in response.sequences:
        output = renderer.parse(sequence.tokens, thinking=True)
        print("   ", len(sequence.tokens), "tok stopped=", output.stopped,
              "reasoning_chars=", len(output.reasoning), "answer=", repr(output.answer[:120]))


if __name__ == "__main__":
    asyncio.run(main())
