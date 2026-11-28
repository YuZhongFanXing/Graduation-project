"""Batched annealed importance sampling for the author’s Table 4 target."""

import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adaptive_correction"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiment import Geometry, SOURCE, featurize_mol, get_transformation_mask, periodic
from volume import log_volume


TEST_MOLECULES = SOURCE / "data" / "DRUGS" / "test_mols.pkl"
PAPER_KT_300 = 1.38e-23 * 6.022e23 * 300 / 4148


class PaperGeometry(Geometry):
    def log_volume(self, coordinates):
        return log_volume(coordinates, self.edges.tolist(), self.data.mask_rotate)

    def log_target(self, torsions):
        coordinates = self.rotate(torsions)
        flattened = coordinates.reshape(len(coordinates), -1)
        energies = np.fromiter((self.field.CalcEnergy(position) for position in flattened.tolist()),
                               dtype=float, count=len(flattened))
        if not np.all(np.isfinite(energies)):
            raise ValueError("MMFF94s returned a nonfinite energy")
        return -energies / PAPER_KT_300 + self.log_volume(coordinates)


def read_cohort():
    """Read the first CREST conformer for the 3–7-rotor Table 4 molecules."""
    with TEST_MOLECULES.open("rb") as f:
        test_molecules = pickle.load(f)
    for smiles, conformers in test_molecules.items():
        mol = conformers[0]
        data = featurize_mol(mol, "drugs")
        _, rotate_masks = get_transformation_mask(data)
        if 3 <= len(rotate_masks) <= 7:
            yield smiles, mol


def annealed_importance_sample(geometry, steps=20, sigma=0.5, sample_count=32, rng=None):
    """Return terminal torsions, normalized importance weights and energy count."""
    if rng is None:
        rng = np.random.default_rng()
    size = (sample_count, geometry.dimension)
    state = rng.uniform(-np.pi, np.pi, size)
    log_density = geometry.log_target(state)
    log_weights = log_density / (steps + 1)
    for step in range(1, steps + 1):
        proposal = periodic(state + rng.normal(0, sigma, size))
        proposal_density = geometry.log_target(proposal)
        beta = step / (steps + 1)
        accepted = np.log(rng.random(sample_count)) < beta * (proposal_density - log_density)
        state[accepted] = proposal[accepted]
        log_density[accepted] = proposal_density[accepted]
        log_weights += log_density / (steps + 1)
    weights = np.exp(log_weights - logsumexp(log_weights))
    return state, weights, sample_count * (steps + 1)
