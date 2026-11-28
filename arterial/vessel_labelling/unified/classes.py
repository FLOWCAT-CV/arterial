#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

# Class names of the unified labeller, without the model dependencies, so that feature extraction can use them.
# The 14 extracranial classes of the legacy and ResGAT models come first (same ids), then the intracranial ones.
# ICA is one class per side (neck to terminal bifurcation); ACA is one midline class (A1, A2, A3).
UNIFIED_CLASSES = ["other", "AA", "BT", "RCCA", "LCCA", "RSA", "LSA", "RVA", "LVA", "RICA", "LICA", "RECA", "LECA", "BA",
                   "RPCA", "LPCA", "RMCA", "LMCA", "RPcom", "LPcom", "Acom", "ACA"]
# The 14 classes of the extracranial models (ids 0-13), which feature extraction and access prediction use
EXTRACRANIAL_CLASSES = UNIFIED_CLASSES[:14]

def to_extracranial(vessel_type_name):
    """
    Maps a vessel type name to the 14 extracranial classes: intracranial classes become "other".

    Parameters
    ----------
    vessel_type_name : string
        Vessel type name (UNIFIED_CLASSES).

    Returns
    -------
    vessel_type : int
        Extracranial vessel type id.
    vessel_type_name : string
        Extracranial vessel type name.

    """
    if vessel_type_name in EXTRACRANIAL_CLASSES:
        return EXTRACRANIAL_CLASSES.index(vessel_type_name), vessel_type_name
    return 0, "other"
