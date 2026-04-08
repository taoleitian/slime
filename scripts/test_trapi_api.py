import requests
from azure.identity import AzureCliCredential, get_bearer_token_provider

# Get access token
scope = "api://trapi/.default"
credential = get_bearer_token_provider(AzureCliCredential(), scope)
token = credential()

# Set up request
url = "https://trapi.research.microsoft.com/tmds/deployments"
headers = {
    "Authorization": f"Bearer {token}"
}

# Make request
response = requests.get(url, headers=headers)
print("Status:", response.status_code)
for line in response.iter_lines():
    print(line.decode('utf-8'))
