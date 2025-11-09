from flask import Flask, render_template, request, jsonify
import torch
from torchvision import transforms
from PIL import Image
import io
import base64
from model import DenseNet

app = Flask(__name__)


car_classes = [
    'Sedan', 'SUV', 'Coupe', 'Convertible', 'Hatchback',
    'Pickup Truck', 'Minivan', 'Sports Car', 'Electric Car', 'Luxury Car'
]


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DenseNet(num_classes=len(car_classes))
model.load_state_dict(torch.load('car_classifier_trained.pth', map_location=device))
model.eval()


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def predict_image(image):
    """Предсказание класса изображения"""
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

    return car_classes[predicted.item()], probabilities[predicted.item()].item()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:

        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'})

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'})


        image = Image.open(file.stream).convert('RGB')


        predicted_class, confidence = predict_image(image)


        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return jsonify({
            'predicted_class': predicted_class,
            'confidence': round(confidence * 100, 2),
            'image_data': f"data:image/jpeg;base64,{img_str}"
        })

    except Exception as e:
        return jsonify({'error': str(e)})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)