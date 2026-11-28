import requests

# Send a GET request to the local API.
r = requests.get("http://127.0.0.1:8000/", timeout=30)

# Print the status code and welcome message.
print("GET Status Code:", r.status_code)
print("GET Response:", r.json())


data = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

# Send a POST request using the sample census data.
r = requests.post(
    "http://127.0.0.1:8000/data/",
    json=data,
    timeout=30
)

# Print the status code and prediction result.
print("POST Status Code:", r.status_code)
print("POST Response:", r.json())
