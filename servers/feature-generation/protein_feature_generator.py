"""Protein feature generation from UniProt IDs / sequences.

Ported from ``pna/pna/utils/protein_feature_generator.py``. Kept as a LOCAL
module (loaded under a unique ``sys.modules`` name by ``core.py``) so the heavy
ESM/torch path never loads unless embeddings are explicitly requested.

This module computes **scalar physicochemical / structural** features only.
Sequence fetching hits the UniProt REST API (network). ``gor4`` (GOR4 secondary
structure predictor) is lazy-imported on first use.

Heavy deps (biopython) are imported at module top because every scalar feature
needs them; if you only need the embedding path, use ``protein_embedding.py``.
"""
import io
import requests
import numpy as np
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis


all_amino_acids = list("ACDEFGHIKLMNPQRSTVWY")

amino_acid_groups = {
    'hydrophobic': ['A', 'V', 'L', 'I', 'P', 'F', 'W', 'M'],
    'positive': ['K', 'R', 'H'],
    'negative': ['D', 'E'],
}

Kyte_Doolittle = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}

Hopp_Woods = {
    'A': -0.5, 'R': 3.0, 'N': 0.2, 'D': 3.0, 'C': -1.0,
    'Q': 0.2, 'E': 3.0, 'G': 0.0, 'H': -0.5, 'I': -1.8,
    'L': -1.8, 'K': 3.0, 'M': -1.3, 'F': -2.5, 'P': 0.0,
    'S': 0.3, 'T': -0.4, 'W': -3.4, 'Y': -2.3, 'V': -1.5
}

_gor4 = None


def _get_gor4():
    """Lazily construct the GOR4 predictor (heavy-ish import)."""
    global _gor4
    if _gor4 is None:
        from gor4 import GOR4
        _gor4 = GOR4()
    return _gor4


def get_protein_sequence(uniprot_id: str, timeout: int = 30):
    """Fetch the amino-acid sequence for a UniProt accession.

    Tries UniProtKB, then falls back to UniParc. Raises if not found.
    """
    if not uniprot_id:
        return {}

    try:
        response = requests.get(f"https://rest.uniprot.org/uniprot/{uniprot_id}.fasta", timeout=timeout)
        if response.status_code == 200:
            return {"sequence": str(SeqIO.read(io.StringIO(response.text), "fasta").seq), "source": "UniProtKB"}
    except Exception:
        pass

    try:
        response = requests.get(f"https://rest.uniprot.org/uniparc/search?query={uniprot_id}&fields=upi", timeout=timeout)
        if response.status_code == 200:
            uniparc_id = response.json()['results'][0]['uniParcId']
            response = requests.get(f"https://rest.uniprot.org/uniparc/{uniparc_id}.fasta", timeout=timeout)
            if response.status_code == 200:
                return {"sequence": str(SeqIO.read(io.StringIO(response.text), "fasta").seq), "source": "UniParc"}
    except Exception:
        pass

    raise Exception(f"Can not find {uniprot_id}")


def get_molecular_weight(sequence: str):
    return round(float(ProteinAnalysis(sequence).molecular_weight()), 6)


def get_isoelectric_point(sequence: str):
    return round(float(ProteinAnalysis(sequence).isoelectric_point()), 6)


def get_instability_index(sequence: str):
    return round(float(ProteinAnalysis(sequence).instability_index()), 6)


def get_aromaticity(sequence: str):
    return round(float(ProteinAnalysis(sequence).aromaticity()), 6)


def get_gravy(sequence: str):
    return round(float(ProteinAnalysis(sequence).gravy()), 6)


def get_net_charge_pH74(sequence: str):
    return round(float(ProteinAnalysis(sequence).charge_at_pH(7.4)), 6)


def get_net_charge_pH56(sequence: str):
    return round(float(ProteinAnalysis(sequence).charge_at_pH(5.6)), 6)


def get_net_charge_pH20(sequence: str):
    return round(float(ProteinAnalysis(sequence).charge_at_pH(2.0)), 6)


def get_charge_density_pH74(sequence: str):
    return round(get_net_charge_pH74(sequence) / len(sequence), 6)


def get_charge_density_pH56(sequence: str):
    return round(get_net_charge_pH56(sequence) / len(sequence), 6)


def get_charge_density_pH20(sequence: str):
    return round(get_net_charge_pH20(sequence) / len(sequence), 6)


def get_molar_extinction_reduced(sequence: str):
    return round(float(ProteinAnalysis(sequence).molar_extinction_coefficient()[0]), 6)


def get_molar_extinction_oxidized(sequence: str):
    return round(float(ProteinAnalysis(sequence).molar_extinction_coefficient()[1]), 6)


def get_flexibility_mean(sequence: str):
    return round(float(np.mean(ProteinAnalysis(sequence).flexibility())), 6)


def get_flexibility_std(sequence: str):
    return round(float(np.std(ProteinAnalysis(sequence).flexibility())), 6)


def get_amino_acid_counts(sequence: str):
    return {aa: sequence.count(aa) for aa in all_amino_acids}


def get_amino_acid_percentages(sequence: str):
    seq_len = len(sequence)
    counts = get_amino_acid_counts(sequence)
    return {f"percent_{aa}": round(counts[aa] / seq_len * 100, 4) for aa in all_amino_acids}


def get_hydrophobic_group_percent(sequence: str):
    seq_len = len(sequence)
    counts = get_amino_acid_counts(sequence)
    return round(sum(counts[aa] for aa in amino_acid_groups['hydrophobic']) / seq_len * 100, 4)


def get_positive_group_percent(sequence: str):
    seq_len = len(sequence)
    counts = get_amino_acid_counts(sequence)
    return round(sum(counts[aa] for aa in amino_acid_groups['positive']) / seq_len * 100, 4)


def get_negative_group_percent(sequence: str):
    seq_len = len(sequence)
    counts = get_amino_acid_counts(sequence)
    return round(sum(counts[aa] for aa in amino_acid_groups['negative']) / seq_len * 100, 4)


def get_kd_hydrophobicity_mean(sequence: str):
    return round(float(np.mean([Kyte_Doolittle[aa] for aa in sequence])), 6)


def get_kd_hydrophobicity_std(sequence: str):
    return round(float(np.std([Kyte_Doolittle[aa] for aa in sequence])), 6)


def get_hydrophobic_residue_percent(sequence: str):
    seq_len = len(sequence)
    count = sum(1 for aa in sequence if Kyte_Doolittle[aa] > 0)
    return round(count / seq_len * 100, 4)


def get_hydrophilic_residue_percent(sequence: str):
    seq_len = len(sequence)
    count = sum(1 for aa in sequence if Kyte_Doolittle[aa] < 0)
    return round(count / seq_len * 100, 4)


def get_hw_hydrophilicity_mean(sequence: str):
    return round(float(np.mean([Hopp_Woods[aa] for aa in sequence])), 6)


def get_hw_hydrophilicity_std(sequence: str):
    return round(float(np.std([Hopp_Woods[aa] for aa in sequence])), 6)


def get_helix_ratio(sequence: str):
    return _get_gor4().predict(sequence)['predictions'].count('H') / len(sequence)


def get_strand_ratio(sequence: str):
    return _get_gor4().predict(sequence)['predictions'].count('E') / len(sequence)


def get_coil_ratio(sequence: str):
    return _get_gor4().predict(sequence)['predictions'].count('C') / len(sequence)


def get_all_protein_feature_names():
    """All standard scalar protein physicochemical feature names."""
    return [
        "sequence_length", "molecular_weight", "isoelectric_point",
        "instability_index", "aromaticity", "gravy",
        "net_charge_pH7.4", "net_charge_pH5.6", "net_charge_pH2.0",
        "charge_density_pH7.4", "charge_density_pH5.6", "charge_density_pH2.0",
        "molar_extinction_reduced", "molar_extinction_oxidized",
        "flexibility_mean", "flexibility_std",
        "group_hydrophobic_percent", "group_positive_percent", "group_negative_percent",
        "kd_hydrophobicity_mean", "kd_hydrophobicity_std",
        "hydrophobic_residue_percent", "hydrophilic_residue_percent",
        "hw_hydrophilicity_mean", "hw_hydrophilicity_std",
        "helix_ratio", "strand_ratio", "coil_ratio",
        "percent_A", "percent_C", "percent_D", "percent_E",
        "percent_F", "percent_G", "percent_H", "percent_I",
        "percent_K", "percent_L", "percent_M", "percent_N",
        "percent_P", "percent_Q", "percent_R", "percent_S",
        "percent_T", "percent_V", "percent_W", "percent_Y"
    ]


def get_protein_physicochemical_features(sequence: str, include_features: list = None, exclude_features: list = None):
    """Compute scalar protein features for one sequence as a dict.

    Invalid/non-standard residues are stripped before computation.
    """
    cleaned_seq = ''.join([aa for aa in sequence.strip().upper() if aa in all_amino_acids])

    full_features = {
        "sequence_length": len(cleaned_seq),
        "molecular_weight": get_molecular_weight(cleaned_seq),
        "isoelectric_point": get_isoelectric_point(cleaned_seq),
        "instability_index": get_instability_index(cleaned_seq),
        "aromaticity": get_aromaticity(cleaned_seq),
        "gravy": get_gravy(cleaned_seq),

        "net_charge_pH7.4": get_net_charge_pH74(cleaned_seq),
        "net_charge_pH5.6": get_net_charge_pH56(cleaned_seq),
        "net_charge_pH2.0": get_net_charge_pH20(cleaned_seq),
        "charge_density_pH7.4": get_charge_density_pH74(cleaned_seq),
        "charge_density_pH5.6": get_charge_density_pH56(cleaned_seq),
        "charge_density_pH2.0": get_charge_density_pH20(cleaned_seq),

        "molar_extinction_reduced": get_molar_extinction_reduced(cleaned_seq),
        "molar_extinction_oxidized": get_molar_extinction_oxidized(cleaned_seq),
        "flexibility_mean": get_flexibility_mean(cleaned_seq),
        "flexibility_std": get_flexibility_std(cleaned_seq),

        "group_hydrophobic_percent": get_hydrophobic_group_percent(cleaned_seq),
        "group_positive_percent": get_positive_group_percent(cleaned_seq),
        "group_negative_percent": get_negative_group_percent(cleaned_seq),

        "kd_hydrophobicity_mean": get_kd_hydrophobicity_mean(cleaned_seq),
        "kd_hydrophobicity_std": get_kd_hydrophobicity_std(cleaned_seq),
        "hydrophobic_residue_percent": get_hydrophobic_residue_percent(cleaned_seq),
        "hydrophilic_residue_percent": get_hydrophilic_residue_percent(cleaned_seq),
        "hw_hydrophilicity_mean": get_hw_hydrophilicity_mean(cleaned_seq),
        "hw_hydrophilicity_std": get_hw_hydrophilicity_std(cleaned_seq),

        "helix_ratio": get_helix_ratio(cleaned_seq),
        "strand_ratio": get_strand_ratio(cleaned_seq),
        "coil_ratio": get_coil_ratio(cleaned_seq)
    }
    full_features.update(get_amino_acid_percentages(cleaned_seq))
    include_features = include_features or get_all_protein_feature_names()
    exclude_features = exclude_features or []
    return {k: v for k, v in full_features.items() if k in include_features and k not in exclude_features}
