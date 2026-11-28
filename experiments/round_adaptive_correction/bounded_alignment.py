"""Exact Table 1 RMSD metrics with bounded RDKit worker lifetime."""

from multiprocessing import get_context

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from paper_table1 import run as legacy


MAX_PAIRS_PER_WORKER = 500_000


def _align_chunk(models, references, connection):
    try:
        matrix = np.empty((len(references), len(models)), dtype=float)
        for index, reference in enumerate(references):
            try:
                matrix[index] = [AllChem.GetBestAlignmentTransform(
                    reference, candidate, maxIters=50)[0] for candidate in models]
            except RuntimeError:
                matrix[index] = np.nan
        connection.send((matrix.min(axis=1), matrix.min(axis=0)))
    except Exception as error:
        connection.send(error)
    finally:
        connection.close()


def evaluate(generated, references, max_pairs=MAX_PAIRS_PER_WORKER):
    """Match legacy.evaluate exactly while releasing RDKit allocations per chunk."""
    if not generated or not references or max_pairs < len(generated):
        raise ValueError("Invalid conformers or alignment chunk size")
    if len(generated) * len(references) <= max_pairs:
        return legacy.evaluate(generated, references)
    models = [Chem.RemoveHs(mol) for mol in generated]
    references = [Chem.RemoveHs(mol) for mol in references]
    chunk_size = max(1, max_pairs // len(models))
    context = get_context("fork")
    recall_chunks = []
    precision = np.full(len(models), np.inf)
    for start in range(0, len(references), chunk_size):
        parent, child = context.Pipe(duplex=False)
        process = context.Process(target=_align_chunk,
                                  args=(models, references[start:start + chunk_size], child))
        process.start()
        child.close()
        try:
            result = parent.recv()
            process.join()
            if process.exitcode != 0 or isinstance(result, Exception):
                raise RuntimeError(f"Alignment worker failed: {result!r}")
            row_minima, column_minima = result
            recall_chunks.append(row_minima)
            precision = np.minimum(precision, column_minima)
        finally:
            parent.close()
            if process.is_alive():
                process.terminate()
                process.join()
    recall = np.concatenate(recall_chunks)
    return dict(zip(legacy.METRICS, [float((recall < legacy.THRESHOLD).mean()),
                                     None if np.isnan(recall).any() else float(recall.mean()),
                                     float((precision < legacy.THRESHOLD).mean()),
                                     None if np.isnan(precision).any() else float(precision.mean())]))
