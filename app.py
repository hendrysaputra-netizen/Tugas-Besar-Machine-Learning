"""Aplikasi web klasifikasi Wine (lanjutan Tugas Besar Part 2): PCA/LDA + Logistic Regression PyTorch."""
import json
import os

from flask import Flask, jsonify, render_template, request, send_from_directory

from inference import InvalidInput, WinePredictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(BASE_DIR, "reports")


def load_report():
    path = os.path.join(REPORT_DIR, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def create_app(model_path=None, data_path=None) -> Flask:
    app = Flask(__name__)
    predictor = WinePredictor(
        model_path or os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "models", "wine_model.pth")),
        data_path or os.path.join(BASE_DIR, "data", "wine.csv"))
    report = load_report()
    schema = predictor.schema()

    @app.template_filter("pct")
    def pct(value, digits=1):
        return f"{float(value) * 100:.{digits}f}%"

    @app.get("/")
    def index():
        return render_template("index.html", schema=schema, meta=predictor.meta)

    @app.get("/evaluasi")
    def evaluasi():
        return render_template("evaluasi.html", report=report, meta=predictor.meta, classes=predictor.class_names)

    @app.get("/reports/<path:name>")
    def report_file(name):
        return send_from_directory(REPORT_DIR, name)

    @app.post("/api/predict")
    def api_predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "features" not in body:
            return jsonify(error="Body JSON harus memuat 'features'."), 400
        try:
            return jsonify(predictor.predict(body["features"], body.get("method", schema["default_method"])))
        except InvalidInput as e:
            return jsonify(error=str(e)), 400

    @app.get("/api/schema")
    def api_schema():
        return jsonify(schema)

    @app.get("/api/embedding")
    def api_embedding():
        return jsonify(predictor.embedding_payload())

    @app.get("/api/model")
    def api_model():
        return jsonify(meta={k: v for k, v in predictor.meta.items() if k != "test_idx"},
                       variants={k: {"label": v["label"], "k": v["k"], "metrics": v["metrics"]}
                                 for k, v in predictor.variants.items()})

    @app.get("/api/health")
    def api_health():
        return jsonify(status="ok")

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
