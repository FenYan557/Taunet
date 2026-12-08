import csv
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

BASE = '/home/donghui/yangsensen/chem-lora/demol_qm9/data/'

# QM9 canonical SMILES -> connectivity InChIKey (first block)
qm9_keys = set()
sup = Chem.SDMolSupplier(BASE + 'qm9/qm9.sdf', removeHs=True)
n = 0
for m in sup:
    if m is None:
        continue
    n += 1
    s = m.GetProp('smiles') if m.HasProp('smiles') else Chem.MolToSmiles(m)
    m2 = Chem.MolFromSmiles(s)
    if m2 is not None:
        qm9_keys.add(MolToInchiKey(m2).split('-')[0])
print('QM9 mols read:', n, ' unique inchikey:', len(qm9_keys))

# PCQ valid SMILES
valid_keys = set()
with open(BASE + 'pcq/valid_smiles.csv') as f:
    rd = csv.reader(f)
    head = next(rd)
    print('valid_smiles header:', head)
    rows = [r for r in rd]
print('PCQ valid rows:', len(rows), 'first:', rows[0])
sidx = 0
for i, h in enumerate(head):
    if 'smi' in h.lower():
        sidx = i
for r in rows:
    m = Chem.MolFromSmiles(r[sidx])
    if m is not None:
        valid_keys.add(MolToInchiKey(m).split('-')[0])
print('PCQ valid unique inchikey:', len(valid_keys))

inter = qm9_keys & valid_keys
print('OVERLAP (connectivity inchikey):', len(inter))
print('fraction of valid:', len(inter) / len(valid_keys))
