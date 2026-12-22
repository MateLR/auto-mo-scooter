from flask import Flask, request
from pipeline import check, train, register

app = Flask(__name__)
app.post("/check")(check)
app.post("/train")(train)


@app.post("/register")
def registry():
    return register(request.get_json())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, threaded=False)
