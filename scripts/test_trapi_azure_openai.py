from openai import AzureOpenAI
from azure.identity import (
    ChainedTokenCredential,
    AzureCliCredential,
    ManagedIdentityCredential,
    get_bearer_token_provider,
)


def main() -> None:
    # Authenticate by trying az login first, then managed identity (if available)
    scope = "api://trapi/.default"
    credential = get_bearer_token_provider(
        ChainedTokenCredential(
            AzureCliCredential(),
            ManagedIdentityCredential(),
        ),
        scope,
    )

    api_version = "2024-10-21"
    deployment_name = "gpt-4o_2024-11-20"
    instance = "gcr/shared"
    endpoint = f"https://trapi.research.microsoft.com/{instance}"

    client = AzureOpenAI(
        azure_endpoint=endpoint,
        azure_ad_token_provider=credential,
        api_version=api_version,
    )

    response = client.chat.completions.create(
        model=deployment_name,
        messages=[
            {
                "role": "user",
                "content": "Give a one word answer, what is the capital of France?",
            },
        ],
    )

    response_content = response.choices[0].message.content
    print("Model response:", response_content)


if __name__ == "__main__":
    main()

