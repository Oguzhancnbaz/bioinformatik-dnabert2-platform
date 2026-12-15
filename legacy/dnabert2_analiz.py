from typing import Tuple

import requests
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


ACCESSIONS = {
    "TP53": "NM_000546.6",
    "HBB": "NM_000518.5",
}
NCBI_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
MODEL_NAME = "zhihan1996/DNABERT-2-117M"


def fetch_sequence(accession: str) -> str:
    """NCBI nuccore veritabanından FASTA dizisini indirir."""
    params = {
        "db": "nuccore",
        "id": accession,
        "rettype": "fasta",
        "retmode": "text",
    }
    resp = requests.get(NCBI_URL, params=params, timeout=30)
    resp.raise_for_status()
    lines = resp.text.strip().splitlines()
    return "".join(lines[1:]).upper()


def get_embedding(sequence: str, tokenizer, model, device: str) -> Tuple[torch.Tensor, int]:
    """DNA dizisi için 768 boyutlu ortalama DNABERT-2 embedding vektörü üretir."""
    tokens = tokenizer(sequence, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        hidden_states = model(tokens)[0]
        embedding = hidden_states.mean(dim=1)
    return embedding, tokens.shape[1]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Kullanılan cihaz: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("DNABERT-2 modeli yükleniyor...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True).to(device)
    model.eval()

    embeddings = {}
    sequences = {}

    for gene, acc in ACCESSIONS.items():
        seq = fetch_sequence(acc)
        sequences[gene] = seq
        emb, token_count = get_embedding(seq, tokenizer, model, device)
        embeddings[gene] = emb
        print(f"{gene} ({acc}): {len(seq)} bp -> {token_count} BPE token -> embedding {tuple(emb.shape)}")

    # TP53 ve HBB arasındaki kosinüs benzerliği
    sim_tp53_hbb = F.cosine_similarity(embeddings["TP53"], embeddings["HBB"]).item()
    print(f"\nTP53 vs HBB Kosinüs Benzerliği: {sim_tp53_hbb:.4f}")

    # Örnek mutasyon etkisi testi (HBB dizisinin ortasında tek baz değişimi)
    hbb_seq = sequences["HBB"]
    mid = len(hbb_seq) // 2
    orig_base = hbb_seq[mid]
    mut_base = "G" if orig_base != "G" else "A"
    hbb_mut = hbb_seq[:mid] + mut_base + hbb_seq[mid + 1 :]

    mut_emb, _ = get_embedding(hbb_mut, tokenizer, model, device)
    sim_mut = F.cosine_similarity(embeddings["HBB"], mut_emb).item()
    print(f"HBB Nokta Mutasyonu ({mid + 1}. baz {orig_base}->{mut_base}) Benzerliği: {sim_mut:.6f}")


if __name__ == "__main__":
    main()
