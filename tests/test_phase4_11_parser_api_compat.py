"""Phase 4.11 parser API compatibility tests."""
import os, sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_cwru_parser_import():
    """Test CWRUParser can be imported."""
    from swarm_sense.datasets.parsers.cwru import CWRUParser
    print(f"CWRUParser: {CWRUParser}")
    assert CWRUParser is not None

def test_mhealth_parser_import():
    """Test MHEALTHParser can be imported."""
    from swarm_sense.datasets.parsers.mhealth import MHEALTHParser
    print(f"MHEALTHParser: {MHEALTHParser}")
    assert MHEALTHParser is not None

def test_cwru_instantiate():
    """Test CWRUParser can be instantiated."""
    from swarm_sense.datasets.parsers.cwru import CWRUParser
    # Should not crash with FileNotFoundError (doesn't try to load data in __init__)
    parser = CWRUParser(data_dir='/nonexistent/path')
    assert str(parser.data_dir) == '/nonexistent/path'

def test_mhealth_instantiate():
    """Test MHEALTHParser can be instantiated."""
    from swarm_sense.datasets.parsers.mhealth import MHEALTHParser
    parser = MHEALTHParser(data_dir='/nonexistent/path')
    assert str(parser.data_dir) == '/nonexistent/path'

def test_get_role_config():
    """Test get_role_config exists."""
    from swarm_sense.datasets.parsers.cwru import CWRUParser
    from swarm_sense.datasets.parsers.mhealth import MHEALTHParser
    assert hasattr(CWRUParser, 'get_role_config')
    assert hasattr(MHEALTHParser, 'get_role_config')
    print("get_role_config exists on both")

if __name__ == "__main__":
    test_cwru_parser_import()
    test_mhealth_parser_import()
    test_cwru_instantiate()
    test_mhealth_instantiate()
    test_get_role_config()
    print("All tests passed")