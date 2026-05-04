"""AutoRoleMoE architecture validation tests."""
import sys, torch
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_backbone_forward_shape():
    from swarm_sense.models.backbone_head import SharedBackbone
    bb = SharedBackbone(in_channels=27, block0_channels=16, block1_channels=32)
    x = torch.randn(8, 100, 27)
    out = bb(x)
    assert out.shape == (8, 32), f"Expected (8, 32), got {out.shape}"
    print(f"backbone output: {out.shape} OK")

def test_head_forward_shape():
    from swarm_sense.models.backbone_head import RoleHead
    head = RoleHead(feature_dim=32, num_classes=12)
    features = torch.randn(8, 32)
    out = head(features)
    assert out.shape == (8, 12), f"Expected (8, 12), got {out.shape}"
    print(f"head output: {out.shape} OK")

def test_autorole_moe_role_switch():
    from swarm_sense.models.backbone_head import SharedBackbone, AutoRoleMoE
    bb = SharedBackbone(in_channels=27)
    model = AutoRoleMoE(backbone=bb, roles=['general', 'loc_wrist'])
    x = torch.randn(4, 100, 27)

    probs1, conf1 = model(x)
    model.set_role('loc_wrist')
    probs2, conf2 = model(x)
    # Should produce different outputs (different heads)
    assert not torch.allclose(probs1, probs2), "Role switch should change output"
    print("role_switch OK")

def test_backbone_params():
    from swarm_sense.models.backbone_head import SharedBackbone
    bb = SharedBackbone(in_channels=27, block0_channels=16, block1_channels=32)
    n_params = sum(p.numel() for p in bb.parameters())
    assert n_params < 10000, f"Backbone too large: {n_params}"
    print(f"backbone params: {n_params} (< 10K) OK")

def test_head_params():
    from swarm_sense.models.backbone_head import RoleHead
    head = RoleHead(feature_dim=32, num_classes=12)
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params < 500, f"Head too large: {n_params}"
    print(f"head params: {n_params} (< 500) OK")

def test_flash_budget():
    from swarm_sense.models.backbone_head import SharedBackbone, RoleHead
    bb_params = sum(p.numel() for p in SharedBackbone(in_channels=27).parameters())
    head_params = sum(p.numel() for p in RoleHead(feature_dim=32, num_classes=12).parameters())
    total_kb = (bb_params + head_params) * 4 / 1024
    assert total_kb < 40, f"Flash budget too large: {total_kb:.1f}KB"
    print(f"Flash budget: {total_kb:.1f}KB (< 40KB) OK")

if __name__ == "__main__":
    test_backbone_forward_shape()
    test_head_forward_shape()
    test_autorole_moe_role_switch()
    test_backbone_params()
    test_head_params()
    test_flash_budget()
    print("All AutoRoleMoE tests passed")