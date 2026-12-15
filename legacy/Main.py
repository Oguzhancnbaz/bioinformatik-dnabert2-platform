import matplotlib.pyplot as plt
import requests
from pathlib import Path
import csv

# Sonuçları kaydedeceğimiz klasörleri oluştur
Path("data").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# NCBI'den alacağımız biyolojik kaydın kimliği
accession = "NM_000546.6"

url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

params = {
    "db": "nuccore",
    "id": accession,
    "rettype": "fasta",
    "retmode": "text"
}

print("Biyolojik veri indiriliyor...")

try:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    # FASTA verisini al
    fasta_text = response.text

    # FASTA başlığını ve biyolojik diziyi ayır
    lines = fasta_text.strip().splitlines()

    if not lines or not lines[0].startswith(">"):
        raise ValueError("Geçerli bir FASTA kaydı alınamadı.")

    header = lines[0]
    sequence = "".join(lines[1:]).upper()

    if not sequence:
        raise ValueError("Biyolojik dizi boş.")

    # Nükleotidleri say
    nucleotides = ["A", "T", "G", "C", "U"]

    counts = {
        nucleotide: sequence.count(nucleotide)
        for nucleotide in nucleotides
    }

    # GC yüzdesini hesapla
    gc_count = counts["G"] + counts["C"]
    valid_count = sum(counts.values())

    gc_percent = (
        gc_count / valid_count * 100
        if valid_count > 0
        else 0
    )

    # Ham veriyi FASTA dosyasına kaydet
    with open("data/dna_verisi.fasta", "w", encoding="utf-8") as file:
        file.write(fasta_text)

    # Analiz sonuçlarını CSV dosyasına kaydet
    with open(
        "results/analiz_sonuclari.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["Nükleotid", "Sayı"])

        for nucleotide, count in counts.items():
            writer.writerow([nucleotide, count])

        writer.writerow(["Dizi uzunluğu", len(sequence)])
        writer.writerow(["GC yüzdesi", round(gc_percent, 2)])

    print("\nVeri başarıyla alındı!")
    print("Kayıt:", header)
    print("Dizi uzunluğu:", len(sequence))
    print("Nükleotid sayıları:", counts)
    print(f"GC yüzdesi: %{gc_percent:.2f}")
    print("\nSonuçlar results klasörüne kaydedildi.")

except requests.RequestException as error:
    print("İnternet veya veri indirme hatası:", error)

except ValueError as error:
    print("Veri işleme hatası:", error)
# Nükleotid sayılarını grafikte göster
nucleotides = ["A", "T", "G", "C", "U"]
values = [counts[n] for n in nucleotides]

plt.figure(figsize=(8, 5))
plt.bar(nucleotides, values)

plt.title("Biyolojik Dizide Nükleotid Dağılımı")
plt.xlabel("Nükleotid")
plt.ylabel("Sayı")

plt.tight_layout()
plt.savefig("results/nukleotid_grafigi.png")
plt.show()

print("Grafik kaydedildi: results/nukleotid_grafigi.png")
