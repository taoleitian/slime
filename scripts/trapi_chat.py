import requests
from azure.identity import AzureCliCredential, get_bearer_token_provider

API_PATH = "redmond/interactive"
MODEL = "gpt-4o_2024-11-20"
API_VERSION = "2024-02-01"
BASE_URL = f"https://trapi.research.microsoft.com/{API_PATH}/openai"

def get_token():
    scope = "api://trapi/.default"
    credential = get_bearer_token_provider(AzureCliCredential(), scope)
    return credential()

def chat(messages: list, token: str) -> str:
    url = f"{BASE_URL}/deployments/{MODEL}/chat/completions?api-version={API_VERSION}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {"messages": messages}
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]

def main():
    print(f"TRAPI Chat ({MODEL}) — 输入 'exit' 退出\n")
    token = get_token()
    history = []

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            break

        history.append({"role": "user", "content": user_input})
        try:
            reply = chat(history, token)
            history.append({"role": "assistant", "content": reply})
            print(f"\nAssistant: {reply}\n")
        except requests.HTTPError as e:
            print(f"Error: {e.response.status_code} {e.response.text}\n")

if __name__ == "__main__":
    main()
