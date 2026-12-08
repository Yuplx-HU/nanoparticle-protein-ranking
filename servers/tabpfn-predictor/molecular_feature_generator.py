"""Molecule feature generation from SMILES.

Ported from ``pna/pna/utils/molecular_feature_generator.py``. Local module
(loaded under a unique ``sys.modules`` name by ``core.py``).

Computes 2D RDKit/Mordred descriptors; the 3D block (SASA / PMI / NPR /
radius-of-gyration / eccentricity) is computed only when ``use_3d=True`` and is
silently skipped if 3D embedding fails. Invalid SMILES raise ``ValueError``.
"""
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import (
    Descriptors, rdMolDescriptors, rdPartialCharges,
    AllChem, QED, rdFreeSASA
)
from mordred import WienerIndex, ZagrebIndex

RDLogger.DisableLog('rdApp.*')


def _get_mol(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return mol


def _get_3d_mol(mol: Chem.Mol, random_state: int):
    """Generate and optimize 3D conformation from base mol."""
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=random_state) != 0:
        raise ValueError("3D conformation generation failed")
    if AllChem.UFFOptimizeMolecule(mol) != 0:
        raise ValueError("3D geometry optimization failed")
    return mol


# >>> Basic Physicochemical Properties >>>
def get_mol_weight(mol: Chem.Mol):
    return Descriptors.MolWt(mol)

def get_logp(mol: Chem.Mol):
    return Descriptors.MolLogP(mol)

def get_mol_mr(mol: Chem.Mol):
    return Descriptors.MolMR(mol)

def get_tpsa(mol: Chem.Mol):
    return Descriptors.TPSA(mol)

def get_esol_logs(mol: Chem.Mol):
    mol_wt = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    num_rotatable = Descriptors.NumRotatableBonds(mol)
    num_aromatic_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    return 0.16 - 0.63 * logp - 0.0062 * mol_wt + 0.066 * num_rotatable - 0.74 * num_aromatic_rings
# << Basic Physicochemical Properties <<


# >>> Atom & Bond Counts >>>
def get_num_h_bond_donors(mol: Chem.Mol):
    return Descriptors.NumHDonors(mol)

def get_num_h_bond_acceptors(mol: Chem.Mol):
    return Descriptors.NumHAcceptors(mol)

def get_num_heteroatoms(mol: Chem.Mol):
    return Descriptors.NumHeteroatoms(mol)

def get_num_heavy_atoms(mol: Chem.Mol):
    return rdMolDescriptors.CalcNumHeavyAtoms(mol)

def get_num_valence_electrons(mol: Chem.Mol):
    return Descriptors.NumValenceElectrons(mol)

def get_num_halogens(mol: Chem.Mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() in [9, 17, 35, 53])

def get_num_sp2_carbons(mol: Chem.Mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6 and atom.GetHybridization() == Chem.HybridizationType.SP2)

def get_num_sp3_carbons(mol: Chem.Mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6 and atom.GetHybridization() == Chem.HybridizationType.SP3)

def get_num_aromatic_carbons(mol: Chem.Mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6 and atom.GetIsAromatic())

def get_num_nitrogens(mol: Chem.Mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 7)

def get_num_oxygens(mol: Chem.Mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 8)

def get_num_sulfurs(mol: Chem.Mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 16)

def get_num_rotatable_bonds(mol: Chem.Mol):
    return Descriptors.NumRotatableBonds(mol)

def get_num_aromatic_bonds(mol: Chem.Mol):
    return sum(1 for bond in mol.GetBonds() if bond.GetIsAromatic())
# <<< Atom & Bond Counts <<<


# >>> Rings & Aromaticity >>>
def get_num_rings_total(mol: Chem.Mol):
    return rdMolDescriptors.CalcNumRings(mol)

def get_num_aromatic_rings(mol: Chem.Mol):
    return rdMolDescriptors.CalcNumAromaticRings(mol)

def get_num_aliphatic_rings(mol: Chem.Mol):
    return Descriptors.NumAliphaticRings(mol)

def get_num_aromatic_heterocycles(mol: Chem.Mol):
    return Descriptors.NumAromaticHeterocycles(mol)

def get_num_saturated_rings(mol: Chem.Mol):
    return Descriptors.NumSaturatedRings(mol)

def get_aromatic_ring_ratio(mol: Chem.Mol):
    num_aromatic = get_num_aromatic_rings(mol)
    num_total = get_num_rings_total(mol)
    return num_aromatic / num_total if num_total > 0 else 0.0
# <<< Rings & Aromaticity <<<


# >>> Hybridization & Flexibility >>>
def get_fraction_csp3(mol: Chem.Mol):
    return Descriptors.FractionCSP3(mol)

def get_fraction_csp2(mol: Chem.Mol):
    num_sp2 = get_num_sp2_carbons(mol)
    num_c = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6)
    return num_sp2 / num_c if num_c > 0 else 0.0
# <<< Hybridization & Flexibility <<<


# >>> Topological Indices >>>
def get_balaban_j(mol: Chem.Mol):
    return Descriptors.BalabanJ(mol)

def get_bertz_ct(mol: Chem.Mol):
    return Descriptors.BertzCT(mol)

def get_wiener_index(mol: Chem.Mol):
    return WienerIndex.WienerIndex()(mol)

def get_zagreb1(mol: Chem.Mol):
    return ZagrebIndex.ZagrebIndex(version=1)(mol)

def get_zagreb2(mol: Chem.Mol):
    return ZagrebIndex.ZagrebIndex(version=2)(mol)
# <<< Topological Indices <<<


# >>> Electronic & Charge Features >>>
def get_max_partial_charge(mol: Chem.Mol):
    rdPartialCharges.ComputeGasteigerCharges(mol)
    charges = [float(atom.GetProp('_GasteigerCharge')) for atom in mol.GetAtoms()]
    return max(charges) if charges else 0.0

def get_min_partial_charge(mol: Chem.Mol):
    rdPartialCharges.ComputeGasteigerCharges(mol)
    charges = [float(atom.GetProp('_GasteigerCharge')) for atom in mol.GetAtoms()]
    return min(charges) if charges else 0.0

def get_charge_variance(mol: Chem.Mol):
    rdPartialCharges.ComputeGasteigerCharges(mol)
    charges = [float(atom.GetProp('_GasteigerCharge')) for atom in mol.GetAtoms()]
    if not charges:
        return 0.0
    mean_charge = sum(charges) / len(charges)
    return sum((c - mean_charge) ** 2 for c in charges) / len(charges)

def get_formal_charge(mol: Chem.Mol):
    return Chem.GetFormalCharge(mol)
# <<< Electronic & Charge Features <<<


# >>> 3D Structure Features >>>
def get_sasa(mol_3d: Chem.Mol):
    radii = rdFreeSASA.classifyAtoms(mol_3d)
    return rdFreeSASA.CalcSASA(mol_3d, radii)

def get_labute_asa(mol_3d: Chem.Mol):
    return rdMolDescriptors.CalcLabuteASA(mol_3d)

def get_pmi1(mol_3d: Chem.Mol):
    return rdMolDescriptors.CalcPMI1(mol_3d)

def get_pmi2(mol_3d: Chem.Mol):
    return rdMolDescriptors.CalcPMI2(mol_3d)

def get_pmi3(mol_3d: Chem.Mol):
    return rdMolDescriptors.CalcPMI3(mol_3d)

def get_npr1(mol_3d: Chem.Mol):
    pmi1, pmi3 = get_pmi1(mol_3d), get_pmi3(mol_3d)
    return pmi1 / pmi3 if pmi3 != 0 else 0.0

def get_npr2(mol_3d: Chem.Mol):
    pmi2, pmi3 = get_pmi2(mol_3d), get_pmi3(mol_3d)
    return pmi2 / pmi3 if pmi3 != 0 else 0.0

def get_radius_of_gyration(mol_3d: Chem.Mol):
    return rdMolDescriptors.CalcRadiusOfGyration(mol_3d)

def get_eccentricity(mol_3d: Chem.Mol):
    return rdMolDescriptors.CalcEccentricity(mol_3d)
# <<< 3D Structure Features <<<


# >>> Drug-Likeness & Rules >>>
def get_qed(mol: Chem.Mol):
    return QED.qed(mol)

def get_lipinski_violations(mol: Chem.Mol):
    violations = 0
    if Descriptors.MolWt(mol) > 500:
        violations += 1
    if Descriptors.MolLogP(mol) > 5:
        violations += 1
    if Descriptors.NumHDonors(mol) > 5:
        violations += 1
    if Descriptors.NumHAcceptors(mol) > 10:
        violations += 1
    return violations

def get_veber_compliance(mol: Chem.Mol):
    return Descriptors.NumRotatableBonds(mol) <= 10 and Descriptors.TPSA(mol) <= 140

def get_ghose_violations(mol: Chem.Mol):
    violations = 0
    if not (160 <= Descriptors.MolWt(mol) <= 480):
        violations += 1
    if not (-0.4 <= Descriptors.MolLogP(mol) <= 5.6):
        violations += 1
    if not (20 <= mol.GetNumAtoms() <= 70):
        violations += 1
    if not (40 <= Descriptors.MolMR(mol) <= 130):
        violations += 1
    return violations
# <<< Drug-Likeness & Rules <<<


# >>> Density Features >>>
def get_h_bond_donor_density(mol: Chem.Mol):
    num_donors = get_num_h_bond_donors(mol)
    num_heavy = get_num_heavy_atoms(mol)
    return num_donors / num_heavy if num_heavy > 0 else 0.0

def get_h_bond_acceptor_density(mol: Chem.Mol):
    num_acceptors = get_num_h_bond_acceptors(mol)
    num_heavy = get_num_heavy_atoms(mol)
    return num_acceptors / num_heavy if num_heavy > 0 else 0.0

def get_aromatic_carbon_density(mol: Chem.Mol):
    num_aromatic_c = get_num_aromatic_carbons(mol)
    num_heavy = get_num_heavy_atoms(mol)
    return num_aromatic_c / num_heavy if num_heavy > 0 else 0.0
# <<< Density Features <<<


# >>> Main Feature Collection >>>
def get_all_molecule_feature_names():
    """All molecule descriptor names (2D + 3D)."""
    return [
        "mol_weight", "logp", "mol_mr", "tpsa", "esol_logs",
        "num_h_bond_donors", "num_h_bond_acceptors", "num_heteroatoms",
        "num_heavy_atoms", "num_valence_electrons", "num_halogens",
        "num_sp2_carbons", "num_sp3_carbons", "num_aromatic_carbons",
        "num_nitrogens", "num_oxygens", "num_sulfurs",
        "num_rotatable_bonds", "num_aromatic_bonds",
        "num_rings_total", "num_aromatic_rings", "num_aliphatic_rings",
        "num_aromatic_heterocycles", "num_saturated_rings", "aromatic_ring_ratio",
        "fraction_csp3", "fraction_csp2",
        "balaban_j", "bertz_ct", "wiener_index", "zagreb1", "zagreb2",
        "max_partial_charge", "min_partial_charge", "charge_variance", "formal_charge",
        "sasa", "labute_asa", "pmi1", "pmi2", "pmi3", "npr1", "npr2",
        "radius_of_gyration", "eccentricity",
        "qed", "lipinski_violations", "veber_compliance", "ghose_violations",
        "h_bond_donor_density", "h_bond_acceptor_density", "aromatic_carbon_density"
    ]


def get_all_molecule_3d_feature_names():
    return ["sasa", "labute_asa", "pmi1", "pmi2", "pmi3",
            "npr1", "npr2", "radius_of_gyration", "eccentricity"]


def get_molecular_features(smiles: str,
                           include_features: list = None, exclude_features: list = None,
                           use_3d: bool = False, random_state: int = 1412):
    """Compute molecule descriptors for one SMILES as a dict.

    With ``use_3d=False`` (default) only 2D descriptors are computed — this
    matches production usage and avoids the slow 3D embedding step.
    """
    mol = _get_mol(smiles)

    full_features = {
        "mol_weight": get_mol_weight(mol),
        "logp": get_logp(mol),
        "mol_mr": get_mol_mr(mol),
        "tpsa": get_tpsa(mol),
        "esol_logs": get_esol_logs(mol),

        "num_h_bond_donors": get_num_h_bond_donors(mol),
        "num_h_bond_acceptors": get_num_h_bond_acceptors(mol),
        "num_heteroatoms": get_num_heteroatoms(mol),
        "num_heavy_atoms": get_num_heavy_atoms(mol),
        "num_valence_electrons": get_num_valence_electrons(mol),
        "num_halogens": get_num_halogens(mol),
        "num_sp2_carbons": get_num_sp2_carbons(mol),
        "num_sp3_carbons": get_num_sp3_carbons(mol),
        "num_aromatic_carbons": get_num_aromatic_carbons(mol),
        "num_nitrogens": get_num_nitrogens(mol),
        "num_oxygens": get_num_oxygens(mol),
        "num_sulfurs": get_num_sulfurs(mol),

        "num_rotatable_bonds": get_num_rotatable_bonds(mol),
        "num_aromatic_bonds": get_num_aromatic_bonds(mol),

        "num_rings_total": get_num_rings_total(mol),
        "num_aromatic_rings": get_num_aromatic_rings(mol),
        "num_aliphatic_rings": get_num_aliphatic_rings(mol),
        "num_aromatic_heterocycles": get_num_aromatic_heterocycles(mol),
        "num_saturated_rings": get_num_saturated_rings(mol),
        "aromatic_ring_ratio": get_aromatic_ring_ratio(mol),

        "fraction_csp3": get_fraction_csp3(mol),
        "fraction_csp2": get_fraction_csp2(mol),

        "balaban_j": get_balaban_j(mol),
        "bertz_ct": get_bertz_ct(mol),
        "wiener_index": get_wiener_index(mol),
        "zagreb1": get_zagreb1(mol),
        "zagreb2": get_zagreb2(mol),

        "max_partial_charge": get_max_partial_charge(mol),
        "min_partial_charge": get_min_partial_charge(mol),
        "charge_variance": get_charge_variance(mol),
        "formal_charge": get_formal_charge(mol),

        "qed": get_qed(mol),
        "lipinski_violations": get_lipinski_violations(mol),
        "veber_compliance": get_veber_compliance(mol),
        "ghose_violations": get_ghose_violations(mol),

        "h_bond_donor_density": get_h_bond_donor_density(mol),
        "h_bond_acceptor_density": get_h_bond_acceptor_density(mol),
        "aromatic_carbon_density": get_aromatic_carbon_density(mol)
    }
    if use_3d:
        try:
            mol_3d = _get_3d_mol(mol, random_state)
            full_features.update({
                "sasa": get_sasa(mol_3d),
                "labute_asa": get_labute_asa(mol_3d),
                "pmi1": get_pmi1(mol_3d),
                "pmi2": get_pmi2(mol_3d),
                "pmi3": get_pmi3(mol_3d),
                "npr1": get_npr1(mol_3d),
                "npr2": get_npr2(mol_3d),
                "radius_of_gyration": get_radius_of_gyration(mol_3d),
                "eccentricity": get_eccentricity(mol_3d),
            })
        except Exception:
            pass
    include_features = include_features or get_all_molecule_feature_names()
    exclude_features = exclude_features or []
    return {k: v for k, v in full_features.items() if k in include_features and k not in exclude_features}
# <<< Main Feature Collection <<<
