# VideoRAG - Шаги для успешного запуска

## Системные требования

### CUDA Toolkit
Проект требует установленного **CUDA Toolkit** для работы с GPU. Убедитесь, что у вас установлена совместимая версия CUDA.

**Проверка CUDA:**
```bash
nvidia-smi
```

**Рекомендуемые версии:**
- CUDA Toolkit: 11.8 или 12.1
- PyTorch: 2.1.2+cu121 (с поддержкой CUDA 12.1)

### Минимальные требования:
- **GPU:** NVIDIA GPU с поддержкой CUDA
- **RAM:** Минимум 16GB (рекомендуется 24GB+)
- **Python:** 3.11
- **Conda:** для управления environment

## Проблемы и их решения

### 1. Проблема с CUDA/cuDNN
**Ошибка:** `Could not locate cudnn_ops_infer64_8.dll`

**Решение:** 
- Установлена CPU версия PyTorch вместо CUDA версии
- Переустановили PyTorch с поддержкой CUDA:
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 torchaudio==2.1.2+cu121 --index-url https://download.pytorch.org/whl/cu121
```

### 2. Проблема с NumPy
**Ошибка:** `RuntimeError: Numpy is not available`

**Решение:**
- Установлена неправильная версия NumPy (2.3.2 вместо 1.26.4)
- Переустановили NumPy на версию из README:
```bash
pip uninstall numpy -y
pip install numpy==1.26.4
```

### 3. Проблема с pytorchvideo
**Ошибка:** `TypeError: EncodedVideo.from_path() got an unexpected keyword argument 'sample_rate'`

**Решение:**
- Установлена неправильная версия pytorchvideo
- Установили версию из git как указано в README:
```bash
pip uninstall pytorchvideo -y
pip install git+https://github.com/facebookresearch/pytorchvideo.git@28fe037d212663c6a24f373b94cc5d478c8c1a1d
```

## Установленные библиотеки

### Основные зависимости:
- **PyTorch:** 2.1.2+cu121 (с поддержкой CUDA)
- **NumPy:** 1.26.4
- **pytorchvideo:** версия из git (28fe037d212663c6a24f373b94cc5d478c8c1a1d)
- **moviepy:** 1.0.3
- **faster-whisper:** 1.0.3
- **transformers:** 4.37.1
- **tiktoken:** для токенизации
- **openai:** для API
- **ollama:** для локальных моделей
- **tenacity:** для retry логики
- **nano-vectordb:** для векторной базы данных
- **imagebind:** для мультимодальных эмбеддингов

### Дополнительные зависимости:
- **tqdm:** для прогресс-баров
- **PIL:** для обработки изображений
- **torchvision:** 0.16.2+cu121
- **torchaudio:** 2.1.2+cu121

## Проверка установки

### 1. Проверка CUDA:
```bash
nvidia-smi
```

### 2. Проверка Python библиотек:
```python
import torch
import numpy
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")
print(f"NumPy: {numpy.__version__}")
```

**Ожидаемый результат:**
- `CUDA available: True`
- `CUDA version: 12.1` (или другая установленная версия)

## Запуск проекта

1. Активируйте conda environment:
```bash
conda activate videorag
```

2. Перейдите в папку проекта:
```bash
cd VideoRAG-algorithm
```

3. Запустите скрипт:
```bash
python process_videos_pomudoro.py
```

## Результат

После всех исправлений проект успешно:
- ✅ Разбивает видео на сегменты
- ✅ Выполняет распознавание речи (Whisper)
- ✅ Создает описания сегментов (MiniCPM-V)
- ✅ Кодирует видео-эмбеддинги (ImageBind)
- ✅ Сохраняет данные в векторную базу данных

## Ключевые моменты

1. **Важность версий:** Все библиотеки должны соответствовать версиям из README
2. **CUDA поддержка:** PyTorch должен быть установлен с поддержкой CUDA
3. **Git зависимости:** Некоторые библиотеки (pytorchvideo) требуют установки из git
4. **Совместимость:** NumPy версия критична для работы с ImageBind 