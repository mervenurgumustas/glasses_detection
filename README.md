# Gözlük Tespiti (Glasses Detection)

Bir fotoğraftaki kişinin gözlük takıp takmadığını tespit eden, Python ve TensorFlow/Keras ile geliştirilmiş görüntü işleme projesi.

## İçerik
- `dataset/` – Eğitimde kullanılan görüntüler
- `model.h5` – Eğitilmiş model
- `test.py` – Modeli test görüntüleri üzerinde çalıştıran betik
- `test*.jpg / test*.png` – Örnek test görüntüleri

## Kurulum
```bash
python -m venv tf_env
tf_env\Scripts\activate
pip install tensorflow numpy pillow
```

## Kullanım
```bash
python test.py
```