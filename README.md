# LeafGuard AI
Klasifikasi penyakit daun tomat dengan MobileNetV2 dan ResNet50.

Nurul Deby Heryani (202510370110037)

## Latar belakang dan tujuan
Penyakit daun dapat menurunkan hasil panen tomat dan sulit dikenali secara manual.
Proyek ini membandingkan dua model deep learning dan menerapkannya pada aplikasi web.

## Dataset
[PlantVillage](https://data.mendeley.com/datasets/tywbtsjrjv/1), versi tanpa augmentasi.
8 kelas x 625 = 5.000 gambar (4.000 train, 496 validation, 504 test).
Augmentasi hanya pada data train.

## Instalasi (Python 3.12)
    pip install pdm
    pdm install
    pdm run streamlit run app.py

## Model
Keduanya memakai transfer learning (bobot ImageNet): lapisan klasifikasi dilatih dulu,
lalu 30 lapisan terakhir di-fine-tuning (BatchNormalization tetap dibekukan).

## Hasil dan analisis
| Model | Accuracy | F1 macro | Waktu latih | Ukuran |
|---|---|---|---|---|
| MobileNetV2 | 89,68% | 89,33% | 11,4 menit | 21,8 MB |
| ResNet50 | 92,26% | 91,99% | 26,8 menit | 210,6 MB |

![CM MobileNetV2](hasil/cm_mobilenetv2.png)
![CM ResNet50](hasil/cm_resnet50.png)
![Kurva MobileNetV2](hasil/kurva_mobilenetv2.png)
![Kurva ResNet50](hasil/kurva_resnet50.png)

- ResNet50 lebih akurat, MobileNetV2 jauh lebih ringan sehingga dipakai untuk deployment.
- Early blight paling sulit dan sering tertukar dengan Late blight.
- ResNet50 menunjukkan gejala overfitting ringan.
- Keterbatasan: foto dataset berlatar seragam, sehingga akurasi di lapangan bisa lebih rendah.

## Demo
(https://leafguard-ai-lhnhrgv68ubqsj87f8ercj.streamlit.app)
