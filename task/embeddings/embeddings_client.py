import json

import requests

DIAL_EMBEDDINGS = 'https://ai-proxy.lab.epam.com/openai/deployments/{model}/embeddings'


class DialEmbeddingsClient:
    def __init__(self, api_key: str, model_name: str):
        self.api_key = api_key
        self.model_name = model_name

    def get_embeddings(self, input_list: list[str]) -> dict[int, list[float]]:
        url = DIAL_EMBEDDINGS.format(model=self.model_name)
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}'
        }
        payload = {
            'input': input_list
        }
        response = requests.post(url, headers=headers, data=json.dumps(payload))
        response.raise_for_status()
        data = response.json()
        embeddings_dict = {item['index']: item['embedding'] for item in data['data']}
        return embeddings_dict

