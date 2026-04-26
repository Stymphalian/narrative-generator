import os

import dspy


class BasicQA(dspy.Signature):
    """Answer a question."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


def main() -> None:
    lm = dspy.LM(
        model="openai/deepseek-v4-flash",
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        api_base="https://api.deepseek.com",
    )
    dspy.configure(lm=lm)

    qa = dspy.Predict(BasicQA)
    result = qa(question="What is a narrative?")
    print(result.answer)


if __name__ == "__main__":
    main()
