# install: pip install flask scikit-learn pillow numpy
from flask import Flask, request, jsonify
from PIL import Image
from sklearn.cluster import KMeans
import numpy as np
import io

app = Flask(__name__)

@app.route("/palette", methods=["POST"])
def get_palette():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    image = Image.open(file.stream).convert('RGB')
    image = image.resize((100, 100))  # Downsample for speed
    pixels = np.array(image).reshape(-1, 3)

    kmeans = KMeans(n_clusters=5, n_init='auto')
    kmeans.fit(pixels)
    colors = kmeans.cluster_centers_.astype(int).tolist()

    return jsonify({'palette': colors})

if __name__ == "__main__":
    app.run(debug=True)
