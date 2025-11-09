// static/script.js
document.addEventListener('DOMContentLoaded', function() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const resultSection = document.getElementById('resultSection');
    const loading = document.getElementById('loading');
    const previewImage = document.getElementById('previewImage');
    const predictedClass = document.getElementById('predictedClass');
    const confidenceValue = document.getElementById('confidenceValue');

    // Drag and drop functionality
    uploadArea.addEventListener('dragover', function(e) {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', function() {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', function(e) {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    // File input change
    fileInput.addEventListener('change', function(e) {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // Click on upload area
    uploadArea.addEventListener('click', function() {
        fileInput.click();
    });
});

function handleFile(file) {
    if (!file.type.match('image.*')) {
        alert('Please upload an image file');
        return;
    }

    // Show loading
    document.getElementById('loading').style.display = 'block';
    document.getElementById('uploadArea').style.display = 'none';

    // Create FormData
    const formData = new FormData();
    formData.append('file', file);

    // Send to server
    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.error) {
            throw new Error(data.error);
        }

        // Display results
        previewImage.src = data.image_data;
        predictedClass.textContent = data.predicted_class;
        confidenceValue.textContent = data.confidence + '%';

        // Show result section
        document.getElementById('loading').style.display = 'none';
        document.getElementById('resultSection').style.display = 'block';
    })
    .catch(error => {
        console.error('Error:', error);
        alert('Error: ' + error.message);
        resetApp();
    });
}

function resetApp() {
    document.getElementById('fileInput').value = '';
    document.getElementById('resultSection').style.display = 'none';
    document.getElementById('loading').style.display = 'none';
    document.getElementById('uploadArea').style.display = 'block';
}