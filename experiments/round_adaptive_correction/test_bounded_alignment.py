"""The bounded Table 1 scorer preserves the original RMSD metrics."""

import unittest

from rdkit import Chem
from rdkit.Chem import AllChem

import bounded_alignment
from paper_table1 import run as legacy


class AlignmentTests(unittest.TestCase):
    def test_chunked_and_legacy_metrics_match(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles("CCCO"))
        ids = AllChem.EmbedMultipleConfs(molecule, numConfs=5, randomSeed=12)
        self.assertEqual(len(ids), 5)
        conformers = []
        for index in ids:
            copy = Chem.Mol(molecule)
            coordinates = molecule.GetConformer(index).GetPositions()
            copy.RemoveAllConformers()
            conformer = Chem.Conformer(molecule.GetNumAtoms())
            for atom, point in enumerate(coordinates):
                conformer.SetAtomPosition(atom, point)
            copy.AddConformer(conformer)
            conformers.append(copy)
        expected = legacy.evaluate(conformers, conformers[:3])
        actual = bounded_alignment.evaluate(conformers, conformers[:3], max_pairs=5)
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
