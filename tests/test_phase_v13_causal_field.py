import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "worker_cupy.py"


def _source() -> str:
    return TARGET.read_text(encoding="utf-8")


def test_auxiliary_wave_state_buffers_present():
    source = _source()
    assert "self.A_real = cp.zeros" in source
    assert "self.A_k = cp.zeros" in source
    assert "self.A_dot_k = cp.zeros" in source
    assert "self.c_affect = cp.float64" in source
    assert "self.c_sq_k_sq = (self.c_affect ** 2) * self.k_sq" in source


def test_update_field_of_affect_method_exists():
    source = _source()
    tree = ast.parse(source)
    method_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    assert "update_field_of_affect" in method_names


def test_run_loop_updates_aux_field_before_step():
    source = _source()
    update_idx = source.find("solver.update_field_of_affect(rho_k, dt)")
    step_idx = source.find("psi_k = solver.step(psi_k)")
    assert update_idx != -1, "Missing per-step auxiliary field update call"
    assert step_idx != -1, "Missing ETDRK4 step call"
    assert update_idx < step_idx, "Auxiliary field must update before solver.step each timestep"


def test_n_op_uses_affect_field_for_geometry_source():
    source = _source()
    assert "self.A_real[:] = self.ifft_single(self.A_k).real.astype(cp.float64, copy=False)" in source
    assert "derive_stable_conformal_factor_with_gradient(\n            self.A_real, geometry_params" in source


def test_phase5_artifact_persists_auxiliary_wave_fields():
    source = _source()
    assert "A_final = solver.A_real" in source
    assert "A_dot_final = solver.A_dot_k" in source
    assert "'A_final'" in source
    assert "'A_dot_final'" in source
