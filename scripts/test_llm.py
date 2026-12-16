"""
Smoke-test the configured LLM provider: python -m scripts.test_llm
"""

from app.config.settings import settings
from app.llm.factory import create_llm


def main() -> None:
    llm = create_llm(settings)

    response = llm.generate(
        """
        What is diabetes?
        Answer in 3 sentences.
        """
    )

    print(response)


if __name__ == "__main__":
    main()
