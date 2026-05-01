from fastapi.testclient import TestClient
import api
from utils import generate_synthetic_fraud_data

client = TestClient(api.app)
# Generate one sample transaction
sample = generate_synthetic_fraud_data().head(1).drop(columns=['is_fraud','fraud_probability_true']).to_dict(orient='records')
resp = client.post('/predict', json=sample)
print('status_code:', resp.status_code)
print('json:', resp.json())
