"""Ambil 5.000 gambar tomat (8 kelas x 625) lalu bagi train/val/test."""
import random
import shutil
from pathlib import Path

SUMBER = Path("Plant_leave_diseases_dataset_without_augmentation")
HASIL = Path("data_tomat")
KELUARKAN = ("mosaic", "target_spot")
random.seed(42)

if HASIL.exists():
    shutil.rmtree(HASIL)

kelas = sorted(
    p for p in SUMBER.rglob("Tomato*")
    if p.is_dir() and not any(x in p.name.lower() for x in KELUARKAN)
)
assert len(kelas) == 8, f"Harus 8 kelas, ketemu {len(kelas)}. Cek folder SUMBER."

for folder in kelas:
    gambar = sorted(f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    pilih = random.sample(gambar, 625)
    bagian = {"train": pilih[:500], "val": pilih[500:562], "test": pilih[562:]}
    for nama, daftar in bagian.items():
        tujuan = HASIL / nama / folder.name
        tujuan.mkdir(parents=True)
        for f in daftar:
            shutil.copy(f, tujuan / f.name)
    print(folder.name, "OK")

print("Selesai: 4.000 train, 496 val, 504 test")
