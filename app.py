from flask import Flask,render_template,redirect, request,jsonify
import os
from ultralytics import YOLO

app = Flask(__name__)
#DAWNedVision
MODEL_PATH = 'yolov8m.pt'
model = YOLO(MODEL_PATH)


UPLOAD_FOLDER = 'static/uploads'
RESULTS_FOLDER = "static/results"
# app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
# app.config['RESULTS_FOLDER'] = RESULTS_FOLDER


os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

def find_result(filepath, filename):
    result = model.predict(filepath)
    result_name = RESULTS_FOLDER +'/'+ filename + '_result.jpg'
    result[0].save(filename=result_name)
    return result_name

@app.route('/upload', methods=['POST'])
def upload():
    if 'Image' not in request.files:
        return jsonify({'error': 'No file part in the request.'}), 400

    file = request.files['Image']
    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading.'}), 400
    
    file.save(f'{UPLOAD_FOLDER}/{file.filename}')
    save_path = os.path.join(UPLOAD_FOLDER, file.filename)
    result_img = find_result(save_path,file.filename)
    #return jsonify({'message': 'Model works successfully.'})
    return render_template('results.html', file = save_path, result = result_img )
@app.route('/metrics')
def metrics():
    return render_template('metrics.html')


