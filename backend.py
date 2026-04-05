from flask import Flask, request, jsonify
from model import FeedbackModel

app = Flask(__name__)
feedback_model = FeedbackModel()

@app.route('/data', methods=['GET'])
def get_data():
    df, cluster_labels = feedback_model.get_data()
    return jsonify({
        "dataframe": df.to_dict(orient="records"),
        "cluster_labels": cluster_labels
    })

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    user_review = data.get("review", "")
    
    result = feedback_model.predict(user_review)
    if "error" in result:
        return jsonify(result), 400
        
    return jsonify(result)

if __name__ == '__main__':
    app.run(port=5000, debug=True)
