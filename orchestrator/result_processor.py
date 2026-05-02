#!/usr/bin/env python3

"""
result_processor.py
Processes simulation results with validation and lifecycle auditing.
"""

import os
import requests
import json
import logging
import sqlite3
import sys
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

from orchestrator.contracts import (
    JobResult,
    parse_job_result_payload,
    SOLVER_CONTRACT_VERSION,
    PROVISIONAL_SSE_THRESHOLD,
)
from .diagnostics.runtime_audit import log_lifecycle_event


class ResultProcessor:
    """Processes and validates simulation results."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.db_path = config['db_path']
        self.data_dir = config['data_dir']
        self.provenance_dir = config['provenance_dir']
        self.logger = logging.getLogger(__name__)

    def process_result(self, result_data: Dict[str, Any]) -> bool:
        """
        Process a single result from a worker.
        Returns True if processing successful.
        """
        try:
            result_model = parse_job_result_payload(result_data)
            canonical_result = result_model.model_dump()
            result_data.clear()
            result_data.update(canonical_result)

            job_id = canonical_result.get('job_id')
            generation = canonical_result.get('generation')
            config_hash = canonical_result.get('config_hash')

            if str(canonical_result.get("status", "")).upper() == "FAIL":
                self._write_worker_result_to_ledger(result_model)
                log_lifecycle_event(
                    stage='result_fail_ingest',
                    generation=generation,
                    config_hash=config_hash,
                    job_id=job_id,
                    details={"reason": canonical_result.get("reason") or canonical_result.get("error") or "worker_reported_fail"}
                )
                return False

            # Validate result using validation pipeline
            validation_result = self._validate_result(canonical_result)
            if not validation_result:
                self.logger.warning(f"Validation failed for job {job_id}")
                return False

            self._write_worker_result_to_ledger(result_model, validation_result)

            # Store in database
            self._store_result(canonical_result, validation_result)

            log_prime_sse = float(validation_result.get("log_prime_sse", 999.0))
            result_data["_ingested_log_prime_sse"] = log_prime_sse

            # Extract solver contract from provenance and set certification status.
            provenance_payload = validation_result.get("provenance", {})
            contract = provenance_payload.get("solver_contract") if isinstance(provenance_payload, dict) else None
            contract_version = (contract or {}).get("solver_contract_version", "") if isinstance(contract, dict) else ""
            result_data["_solver_contract_version"] = contract_version

            if contract_version != SOLVER_CONTRACT_VERSION:
                result_data["_refinement_status"] = "PHYSICS_UNCERTIFIED"
            elif log_prime_sse < PROVISIONAL_SSE_THRESHOLD:
                result_data["_refinement_status"] = "VALIDATED_PROVISIONAL"

            triage_tier: Optional[str] = None
            if log_prime_sse < 1.0:
                triage_tier = "GOLDEN"
            elif log_prime_sse < 3.0:
                triage_tier = "SILVER"
            if triage_tier:
                result_data["_triage_tier"] = triage_tier
                self._trigger_visual_observer_async(result_data, log_prime_sse, triage_tier)
                # Predator sweep is intentionally NOT triggered here.
                # It is gated on REFINEMENT_STABLE in orchestrator_engine.

            # Emit audit event
            log_lifecycle_event(
                stage='result_ingest',
                generation=generation,
                config_hash=config_hash,
                job_id=job_id,
                details={
                    "validation_score": validation_result.get('composite_fitness', 0.0),
                    "log_prime_sse": log_prime_sse,
                    "triage_tier": triage_tier,
                    "golden_threshold": 1.0,
                    "silver_threshold": 3.0,
                }
            )

            # Handle hunter persistence if needed
            if canonical_result.get('persist_hunter', False):
                self._persist_hunter_state(canonical_result)
                log_lifecycle_event(
                    stage='hunter_persist',
                    generation=generation,
                    config_hash=config_hash,
                    job_id=job_id
                )

            self.logger.info(f"Successfully processed result for job {job_id}")
            return True

        except Exception as e:
            self.logger.error(f"Error processing result: {e}")
            return False

    def trigger_champion_visual_async(self, result_data: Dict[str, Any], ingested_sse: float) -> None:
        """Launch champion visual observer pipeline for newly accepted global best results."""
        try:
            payload = {
                "plugin_id": "gif_pipeline_manager",
                "artifact_path": result_data.get('artifact_url'),
                "sse": ingested_sse
            }
            # The backend execution endpoint
            requests.post("http://localhost:8000/api/plugins/execute", json=payload, timeout=3.0)
        except Exception as e:
            self.logger.warning(f"Failed to trigger GIF pipeline: {e}")

    def _write_worker_result_to_ledger(
        self,
        result_model: JobResult,
        validation_result: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Authoritative ledger persistence for worker outputs (orchestrator-owned writes)."""
        from orchestrator.schema_utils import initialize_ledger_schema

        initialize_ledger_schema(self.db_path)
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=30000;")
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(runs)")
            run_columns = {row[1] for row in cursor.fetchall()}

            params = dict(result_model.config or {})
            generation = int(result_model.generation)
            config_hash = str(result_model.config_hash)
            origin = str(result_model.origin or params.get("origin") or "NATURAL")

            staged_path = result_model.staged_path
            staged_at = result_model.staged_at

            status = str(result_model.status).upper()
            if status == "SUCCESS" and validation_result is not None:
                log_prime_sse = float(validation_result.get("log_prime_sse", 999.0))
                if {"staged_path", "staged_at"}.issubset(run_columns):
                    cursor.execute(
                        "INSERT OR REPLACE INTO runs (config_hash, generation, status, fitness, origin, staged_path, staged_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (config_hash, generation, "SUCCESS", log_prime_sse, origin, staged_path, staged_at),
                    )
                else:
                    cursor.execute(
                        "INSERT OR REPLACE INTO runs (config_hash, generation, status, fitness, origin) VALUES (?, ?, ?, ?, ?)",
                        (config_hash, generation, "SUCCESS", log_prime_sse, origin),
                    )

                cursor.execute(
                    "INSERT OR REPLACE INTO parameters (config_hash, param_D, param_eta, param_rho_vac, param_a_coupling, param_splash_coupling, param_splash_fraction) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        config_hash,
                        params.get("param_D"),
                        params.get("param_eta"),
                        params.get("param_rho_vac"),
                        params.get("param_a_coupling"),
                        params.get("param_splash_coupling"),
                        params.get("param_splash_fraction"),
                    ),
                )

                provenance_payload = validation_result.get("provenance", {})
                spectral = provenance_payload.get("spectral_fidelity", {}) if isinstance(provenance_payload, dict) else {}
                aletheia = provenance_payload.get("aletheia_metrics", {}) if isinstance(provenance_payload, dict) else {}
                contract = provenance_payload.get("solver_contract") if isinstance(provenance_payload, dict) else {}
                contract_version = (contract or {}).get("solver_contract_version", "") if isinstance(contract, dict) else ""
                refinement_status = None
                if contract_version != SOLVER_CONTRACT_VERSION:
                    refinement_status = "PHYSICS_UNCERTIFIED"
                elif log_prime_sse < PROVISIONAL_SSE_THRESHOLD:
                    refinement_status = "VALIDATED_PROVISIONAL"
                peak_count = spectral.get("bragg_peaks_detected", spectral.get("n_bragg_peaks", 0))
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO metrics
                    (config_hash, log_prime_sse, bragg_peaks_detected, n_bragg_peaks, bragg_prime_sse, collapse_event_count, pcs, refinement_status, solver_contract_version)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        config_hash,
                        spectral.get("log_prime_sse"),
                        peak_count,
                        peak_count,
                        spectral.get("bragg_prime_sse", spectral.get("bragg_lattice_sse")),
                        spectral.get("collapse_event_count", 0),
                        aletheia.get("pcs"),
                        refinement_status,
                        contract_version,
                    ),
                )
            else:
                if {"staged_path", "staged_at"}.issubset(run_columns):
                    cursor.execute(
                        "INSERT OR REPLACE INTO runs (config_hash, generation, status, fitness, origin, staged_path, staged_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (config_hash, generation, "FAIL", 999.0, origin, staged_path, staged_at),
                    )
                else:
                    cursor.execute(
                        "INSERT OR REPLACE INTO runs (config_hash, generation, status, fitness, origin) VALUES (?, ?, ?, ?, ?)",
                        (config_hash, generation, "FAIL", 999.0, origin),
                    )

            conn.commit()
        finally:
            conn.close()

    def _validate_result(self, result_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Validate result using validation pipeline.

        Ownership Contract (Phase B Freeze):
        - Canonical ingest SSE (`log_prime_sse`) is sourced here from provenance.
        - Downstream orchestrator accounting/champion logic must consume this value
          through `process_result` output payload fields, not recompute SSE elsewhere.
        """
        try:
            provenance_path = result_data.get("provenance_path")
            if provenance_path and os.path.exists(provenance_path):
                with open(provenance_path, "r", encoding="utf-8") as handle:
                    provenance_payload = json.load(handle)

                spectral = provenance_payload.get("spectral_fidelity", {})
                log_prime_sse = float(spectral.get("log_prime_sse", 999.0))
                composite_fitness = 0.0 if log_prime_sse >= 999.0 else (1.0 / (log_prime_sse + 1e-9))

                return {
                    "composite_fitness": composite_fitness,
                    "log_prime_sse": log_prime_sse,
                    "provenance": provenance_payload,
                }

            sys.path.insert(0, str(Path(__file__).parent.parent))
            from validation_pipeline import ValidationPipeline

            artifact_path = result_data.get("artifact_url")
            params_path = result_data.get("params_path")
            if not artifact_path or not params_path:
                self.logger.error("Validation fallback requires artifact_url and params_path")
                return None

            pipeline = ValidationPipeline(
                input_path=artifact_path,
                params_path=params_path,
                output_dir=self.provenance_dir,
            )
            if not pipeline.run():
                return None

            config_hash = str(result_data.get("config_hash", ""))
            generated_provenance = os.path.join(self.provenance_dir, f"provenance_{config_hash}.json")
            if not os.path.exists(generated_provenance):
                return None

            with open(generated_provenance, "r", encoding="utf-8") as handle:
                provenance_payload = json.load(handle)
            spectral = provenance_payload.get("spectral_fidelity", {})
            log_prime_sse = float(spectral.get("log_prime_sse", 999.0))
            composite_fitness = 0.0 if log_prime_sse >= 999.0 else (1.0 / (log_prime_sse + 1e-9))
            return {
                "composite_fitness": composite_fitness,
                "log_prime_sse": log_prime_sse,
                "provenance": provenance_payload,
            }
        except Exception as e:
            self.logger.error(f"Validation error: {e}")
            return None

    def _trigger_visual_observer_async(self, result_data: Dict[str, Any], log_prime_sse: float, triage_tier: str) -> None:
        """Launch visual observer asynchronously with no blocking wait/check."""
        artifact_path = result_data.get("artifact_url")
        if not artifact_path or not os.path.exists(artifact_path):
            return

        repo_root = Path(__file__).resolve().parent.parent
        script_path = repo_root / "plugins" / "visualizers" / "gif_pipeline_manager.py"
        if not script_path.exists():
            self.logger.warning(f"Visual observer script missing: {script_path}")
            return

        try:
            sse_value = float(log_prime_sse)
        except (TypeError, ValueError):
            sse_value = 999.0

        tier_value = str(triage_tier or "SILVER").upper()
        cmd = [
            sys.executable,
            str(script_path),
            "--input",
            str(artifact_path),
            "--sse",
            str(sse_value),
            "--tier",
            tier_value,
        ]

        popen_kwargs: Dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
            "close_fds": True,
        }

        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        else:
            popen_kwargs["start_new_session"] = True

        try:
            subprocess.Popen(cmd, cwd=str(repo_root), **popen_kwargs)
            self.logger.info(
                f"Launched async visual observer for {tier_value} result "
                f"(SSE={sse_value:.6f}, hash={result_data.get('config_hash')})"
            )
        except Exception as exc:
            self.logger.warning(f"Failed to launch async visual observer: {exc}")

    def _trigger_predator_sweep_async(self, result_data: Dict[str, Any]) -> None:
        """Launch predator sweep asynchronously for GOLDEN results."""
        config_hash = result_data.get("config_hash")
        if not config_hash:
            return

        repo_root = Path(__file__).resolve().parent.parent
        script_path = repo_root / "predator_sweep.py"
        cmd = [
            sys.executable,
            str(script_path),
            "--target_hash",
            str(config_hash),
            "--db",
            str(repo_root / "simulation_ledger.db"),
        ]

        popen_kwargs: Dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
            "close_fds": True,
            "cwd": str(repo_root),
        }

        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        else:
            popen_kwargs["start_new_session"] = True

        try:
            subprocess.Popen(cmd, **popen_kwargs)
            self.logger.info(f"Launched async Predator sweep for GOLDEN hash {str(config_hash)[:12]}")
        except Exception as exc:
            self.logger.warning(f"Failed to launch Predator sweep: {exc}")

    def _store_result(self, result_data: Dict[str, Any], validation_result: Dict[str, Any]):
        """Store result in simulation ledger database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS simulation_results (
                    job_id TEXT PRIMARY KEY,
                    generation INTEGER,
                    config_hash TEXT,
                    config_json TEXT,
                    result_json TEXT,
                    validation_json TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            # Insert or update result record
            cursor.execute('''
                INSERT OR REPLACE INTO simulation_results
                (job_id, generation, config_hash, config_json, result_json, validation_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
            ''', (
                result_data['job_id'],
                result_data['generation'],
                result_data['config_hash'],
                json.dumps(result_data.get('config', {})),
                json.dumps(result_data),
                json.dumps(validation_result)
            ))

            conn.commit()
            conn.close()

        except Exception as e:
            self.logger.error(f"Database error: {e}")
            raise

    def _persist_hunter_state(self, result_data: Dict[str, Any]):
        """Persist hunter state if required."""
        # Implementation depends on hunter specifics
        # For now, just log
        self.logger.info(f"Persisting hunter state for job {result_data['job_id']}")