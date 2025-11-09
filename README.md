<h1>Веб-сервис</h2> - классификация типов автомобилей с использованием глубокого обучения. Модель основана на архитектуре DenseNet (Dense Convolutional Network), которая обеспечивает высокую точность распознавания при эффективном использовании параметров.

DenseNet (Dense Convolutional Network) - это архитектура сверточных нейронных сетей, представленная в 2017 году. Ее ключевая особенность - **плотные соединения** (dense connections) между слоями.

### Установка и запуск

```
# Клонирование репозитория
git clone https://github.com/your-username/carvision-classifier.git
cd carvision-classifier

# Установка зависимостей
pip install -r requirements.txt

# Запуск приложения
// С обучением:
python train.py
python app_trained_model
// Без обучения:
python app_imported_model
```

Откройте браузер и перейдите по адресу: `http://localhost:5000`

## Cтек

### Backend:
- **PyTorch** - Фреймворк глубокого обучения
- **DenseNet-121** - Архитектура нейронной сети
- **Flask** - Веб-фреймворк
- **PIL/Pillow** - Обработка изображений

### Frontend:
- **HTML5/CSS3** - Адаптивный интерфейс
- **JavaScript** - Интерактивность

##  Структура проекта

```
carvision-classifier/
├── app_imported_model     # Flask приложение с импортированной моделью
├── app_trained_model      # Flask приложение с обученной моделью
├── model.py              # Архитектура DenseNet
├── train.py              # Скрипт обучения модели
├── requirements.txt      # Зависимости Python
├── templates/
│   └── index.html       # Главная страница
└── static/
    ├── style.css        # Стили CSS
    └── script.js        # Клиентский JavaScript
```

### Transfer Learning:

```python
model = models.densenet121(pretrained=True)
# Замена последнего слоя для наших классов
model.classifier = nn.Linear(1024, num_classes)
```
