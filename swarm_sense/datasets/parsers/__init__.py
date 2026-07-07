"""Dataset parsers for UCI HAR, WISDM, PAMAP2, MHEALTH, and CWRU."""
from .cwru import parse_cwru, CWRU_LABEL_MAP, window_cwru_data, CWRUParser, _check_scipy
from .mhealth import parse_mhealth, MHEALTH_LABEL_MAP, MHEALTHParser
from .pamap2 import parse_pamap2, parse_pamap2_dat, window_pamap2_data, PAMAP2_LABEL_MAP
from .uci_har import parse_uci_har
from .wisdm import parse_wisdm

__all__ = [
    "parse_cwru",
    "parse_mhealth",
    "parse_pamap2",
    "parse_pamap2_dat",
    "parse_uci_har",
    "parse_wisdm",
    "window_cwru_data",
    "window_pamap2_data",
    "CWRU_LABEL_MAP",
    "MHEALTH_LABEL_MAP",
    "PAMAP2_LABEL_MAP",
    "CWRUParser",
    "MHEALTHParser",
    "_check_scipy",
]
