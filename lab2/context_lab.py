import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "common"))

from llm_client import LLMClient

_llm = LLMClient()


def calls() -> int:
    return _llm.calls


def counttokens(text: str) -> int:
    try:
        return _llm.count_tokens(text)
    except NotImplementedError:
        return max(1, len(text) // 4)


def render(
    question: str,
    *,
    task: str | None = None,
    sources: list[str] | None = None,
    examples: list[tuple[str, str]] | None = None,
    fmt: str | None = None,
) -> str:
    blocks = []

    if sources:
        numbered = "\n".join(f"[{i}] {s.strip()}" for i, s in enumerate(sources, 1))
        blocks.append(f"SOURCES\n{numbered}")

    if examples:
        shown = "\n".join(f"  {inp}  ->  {out}" for inp, out in examples)
        blocks.append(f"EXAMPLES\n{shown}")

    if task:
        blocks.append(f"TASK\n{task.strip()}")

    if fmt:
        blocks.append(f"FORMAT\n{fmt.strip()}")

    blocks.append(f"QUESTION\n{question.strip()}")
    return "\n\n".join(blocks)


def show(question: str, *, system: str | None = None, **parts) -> str:
    prompt = render(question, **parts)
    total = counttokens(prompt) + (counttokens(system) if system else 0)
    label = "tokens"

    print("=" * 72)
    if system:
        print(f"SYSTEM (sent as a system instruction)\n{system.strip()}\n")
    print(prompt)
    print("-" * 72)
    print(f"  [{total} {label}]")
    return prompt


def ask(
    question: str,
    *,
    system: str | None = None,
    temperature: float | None = None,
    schema=None,
    level: str | None = None,
    show_prompt: bool = True,
    label: str = "",
    **parts,
):
    if label:
        print(f"\n=== {label} " + "=" * max(0, 60 - len(label)))

    prompt = show(question, system=system, **parts) if show_prompt else render(question, **parts)

    result = _llm.chat(prompt, system=system, temperature=temperature, schema=schema, thinking=level)

    print(f"\n{result.text}\n")

    u = result.usage
    print(
        f"  [tokens] prompt={u.prompt_tokens} "
        f"thinking={u.thinking_tokens} "
        f"answer={u.answer_tokens}"
        f"   [calls this session: {_llm.calls}]"
    )
    return result


if __name__ == "__main__":
    ask("Reply with exactly: context lab ready", show_prompt=False, label="smoke test")