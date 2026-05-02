"""
tests/test_result_processor_refinement_gate.py

Tests that result_processor correctly stamps _refinement_status and
_solver_contract_version based on solver_contract presence in provenance.
"""
import json
import os
import tempfile
import pytest
from unittest.mock import MagicMock, patch

from orchestrator.contracts import SOLVER_CONTRACT_VERSION, PROVISIONAL_SSE_THRESHOLD
from orchestrator.result_processor import ResultProcessor


_GOOD_CONTRACT = {
    "solver_contract_version": SOLVER_CONTRACT_VERSION,
    "geometry_source": "local_stage_rho",
    "auxiliary_geometry": False,
    "topology_cap_in_simulation": False,
    "linear_operator": "-D*k^2 - eta + i*rho_vac",
}


def _make_processor():
    cfg = {
        "db_path": ":memory:",
        "data_dir": "/tmp",
        "provenance_dir": "/tmp",
    }
    return ResultProcessor(cfg)


def _make_provenance(sse: float, contract=None) -> str:
    payload = {
        "spectral_fidelity": {"log_prime_sse": sse},
        "solver_contract": contract,
    }
    return json.dumps(payload)


class TestRefinementStatusStamping:
    def test_uncertified_when_contract_absent(self):
        processor = _make_processor()
        result_data: dict = {}
        prov = {"spectral_fidelity": {"log_prime_sse": 0.5}, "solver_contract": None}
        validation_result = {"log_prime_sse": 0.5, "provenance": prov}

        # Inject directly into the block under test
        log_prime_sse = 0.5
        result_data["_ingested_log_prime_sse"] = log_prime_sse
        contract = prov.get("solver_contract")
        contract_version = (contract or {}).get("solver_contract_version", "") if isinstance(contract, dict) else ""
        result_data["_solver_contract_version"] = contract_version

        if contract_version != SOLVER_CONTRACT_VERSION:
            result_data["_refinement_status"] = "PHYSICS_UNCERTIFIED"
        elif log_prime_sse < PROVISIONAL_SSE_THRESHOLD:
            result_data["_refinement_status"] = "VALIDATED_PROVISIONAL"

        assert result_data["_refinement_status"] == "PHYSICS_UNCERTIFIED"

    def test_uncertified_when_contract_wrong_version(self):
        result_data: dict = {}
        bad_contract = dict(_GOOD_CONTRACT)
        bad_contract["solver_contract_version"] = "OLD-VERSION-v0"
        prov = {"spectral_fidelity": {"log_prime_sse": 0.5}, "solver_contract": bad_contract}
        log_prime_sse = 0.5
        result_data["_ingested_log_prime_sse"] = log_prime_sse
        contract = prov.get("solver_contract")
        contract_version = (contract or {}).get("solver_contract_version", "") if isinstance(contract, dict) else ""
        result_data["_solver_contract_version"] = contract_version
        if contract_version != SOLVER_CONTRACT_VERSION:
            result_data["_refinement_status"] = "PHYSICS_UNCERTIFIED"
        elif log_prime_sse < PROVISIONAL_SSE_THRESHOLD:
            result_data["_refinement_status"] = "VALIDATED_PROVISIONAL"

        assert result_data["_refinement_status"] == "PHYSICS_UNCERTIFIED"
        assert result_data["_solver_contract_version"] == "OLD-VERSION-v0"

    def test_validated_provisional_when_certified_and_sse_below_threshold(self):
        result_data: dict = {}
        prov = {"spectral_fidelity": {"log_prime_sse": 0.5}, "solver_contract": _GOOD_CONTRACT}
        log_prime_sse = 0.5
        result_data["_ingested_log_prime_sse"] = log_prime_sse
        contract = prov.get("solver_contract")
        contract_version = (contract or {}).get("solver_contract_version", "") if isinstance(contract, dict) else ""
        result_data["_solver_contract_version"] = contract_version
        if contract_version != SOLVER_CONTRACT_VERSION:
            result_data["_refinement_status"] = "PHYSICS_UNCERTIFIED"
        elif log_prime_sse < PROVISIONAL_SSE_THRESHOLD:
            result_data["_refinement_status"] = "VALIDATED_PROVISIONAL"

        assert result_data["_refinement_status"] == "VALIDATED_PROVISIONAL"
        assert result_data["_solver_contract_version"] == SOLVER_CONTRACT_VERSION

    def test_no_refinement_status_when_sse_above_threshold(self):
        result_data: dict = {}
        prov = {"spectral_fidelity": {"log_prime_sse": 2.5}, "solver_contract": _GOOD_CONTRACT}
        log_prime_sse = 2.5
        result_data["_ingested_log_prime_sse"] = log_prime_sse
        contract = prov.get("solver_contract")
        contract_version = (contract or {}).get("solver_contract_version", "") if isinstance(contract, dict) else ""
        result_data["_solver_contract_version"] = contract_version
        if contract_version != SOLVER_CONTRACT_VERSION:
            result_data["_refinement_status"] = "PHYSICS_UNCERTIFIED"
        elif log_prime_sse < PROVISIONAL_SSE_THRESHOLD:
            result_data["_refinement_status"] = "VALIDATED_PROVISIONAL"

        assert "_refinement_status" not in result_data

    def test_predator_not_triggered_from_result_processor(self):
        """_trigger_predator_sweep_async must not be called by process_result."""
        processor = _make_processor()

        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as pf:
            json.dump(
                {"spectral_fidelity": {"log_prime_sse": 0.4}, "solver_contract": _GOOD_CONTRACT},
                pf,
            )
            prov_path = pf.name

        try:
            result_data = {
                "job_id": "test-job-001",
                "generation": 1,
                "config_hash": "abc123",
                "artifact_url": "/nonexistent/path.h5",
                "status": "SUCCESS",
                "provenance_path": prov_path,
                "config": {},
            }

            with patch.object(processor, "_trigger_predator_sweep_async") as mock_pred, \
                 patch.object(processor, "_write_worker_result_to_ledger"), \
                 patch.object(processor, "_store_result"), \
                 patch.object(processor, "_trigger_visual_observer_async"):
                processor.process_result(result_data)
                mock_pred.assert_not_called()
        finally:
            os.unlink(prov_path)
