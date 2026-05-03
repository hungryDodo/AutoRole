"""Phase 4.13 production runbook tests."""
import os
import sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_runbook_exists():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_13_workstreams/production_runbook/phase4_13_windows_uart_injection_runbook.md"
    assert os.path.exists(path), f"Runbook not found: {path}"
    with open(path) as f:
        content = f.read()
    assert 'COM8' in content or 'COM' in content, "COM port placeholder missing"
    assert 'idf.py' in content, "idf.py build commands missing"
    assert 'Pass/Fail' in content or 'PASS' in content or 'FAIL' in content, "Pass/Fail criteria missing"
    print("Runbook exists and has required sections")

def test_injector_exists():
    path = "/home/appuser/projects/AutoRole/tools/autorole_uart_injector.py"
    assert os.path.exists(path), f"Injector not found: {path}"

def test_no_hardcoded_com_in_runbook():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_13_workstreams/production_runbook/phase4_13_windows_uart_injection_runbook.md"
    with open(path) as f:
        content = f.read()
    # Should have COM8 as placeholder, not hardcoded actual port
    import re
    com_ports = re.findall(r'COM\d+', content)
    assert len(com_ports) > 0, "No COM port placeholder found"
    # All should be COM8 (placeholder), not specific ports
    for port in com_ports:
        assert port == 'COM8', f"Non-placeholder COM port found: {port}"
    print(f"COM port placeholder OK: {com_ports}")

if __name__ == "__main__":
    test_runbook_exists()
    test_injector_exists()
    test_no_hardcoded_com_in_runbook()
    print("All production runbook tests passed")