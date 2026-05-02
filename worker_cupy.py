#!/usr/bin/env python3

"""
worker_cupy.py
CLASSIFICATION: ASTE-Compliant ETDRK4 GPU Solver
GOAL: High-performance pseudo-spectral integrator for the Sourced Non-Local Complex Ginzburg-Landau equation.
      Implements rigorous mathematical compliance with IRER algebraic geometry rules.
    Uses FP64/complex128 in geometry and nonlinear operator paths to preserve curvature fidelity.
"""

import numpy as np
import cupy as cp
import cupyx.scipy.fft as cufft
from cupyx.scipy.fftpack import get_fft_plan
import h5py
import json
import os
import sys
import argparse
import time
import logging
from orchestrator.contracts import SOLVER_CONTRACT_VERSION

# --- Emergent Gravity Bridge ---
sys.path.append(os.path.join(os.path.dirname(__file__), 'gravity'))
from orchestrator.diagnostics.runtime_audit import log_lifecycle_event
try:
    from unified_omega import (
        derive_stable_conformal_factor,
        derive_stable_conformal_factor_with_gradient,
    )
except ImportError:
    # Mandatory Fix 1: Hard failure to prevent flat-space physics fallback and preserve PDE class
    raise RuntimeError("unified_omega module required")

# =============================================================================
# GPU Fused Kernels (Rule 7: Minimizing Memory Passes)
# =============================================================================

def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)

@cp.fuse()
def calculate_cov_laplacian_fused(psi, dx, dy, dz, lap_flat, omega, omega_sq, d_omega_d_rho, D_spatial):
    # Dynamically resolve gradient of density from complex fields
    psi_conj = cp.conj(psi)
    gx = 2.0 * cp.real(psi_conj * dx)
    gy = 2.0 * cp.real(psi_conj * dy)
    gz = 2.0 * cp.real(psi_conj * dz)
    
    # Resolve gradient of conformal factor
    g_om_x = d_omega_d_rho * gx
    g_om_y = d_omega_d_rho * gy
    g_om_z = d_omega_d_rho * gz
    
    grad_omega_dot_grad_psi = g_om_x*dx + g_om_y*dy + g_om_z*dz
    cov_term = (D_spatial - 2.0) * grad_omega_dot_grad_psi / omega
    return (lap_flat + cov_term) / omega_sq

@cp.fuse()
def calculate_nonlinear_rhs(psi, rho, lap_cov, lap_flat, D_diff, a, s, f):
    nonlin = a * psi * rho + s * psi * (rho**2) + f * psi * (rho**3)
    # -Dk² is now in L_k (exponentiated by ETDRK4), so N carries only the geometry correction.
    return D_diff * (lap_cov - lap_flat) + nonlin

@cp.fuse()
def fused_compute_rho(psi, epsilon):
    re = cp.real(psi)
    im = cp.imag(psi)
    return cp.maximum((re * re) + (im * im), epsilon)

@cp.fuse()
def fused_process_omega(omega_sq_tmp, min_val, max_val):
    tiny = cp.float64(1e-30)
    omega_safe = cp.maximum(omega_sq_tmp, tiny)
    log_omega = cp.log(omega_safe)
    log_lo = cp.log(cp.maximum(min_val, tiny))
    log_hi = cp.log(cp.maximum(max_val, cp.maximum(min_val, tiny) + tiny))
    center = 0.5 * (log_lo + log_hi)
    half = 0.5 * (log_hi - log_lo)
    z = (log_omega - center) / (half + cp.float64(1e-12))
    omega_sq_soft = cp.exp(center + half * cp.tanh(z))
    omega = cp.sqrt(omega_sq_soft)
    return omega_sq_soft, omega

@cp.fuse()
def fused_scale_derivative(omega_sq, d_omega_d_rho, min_val, max_val):
    # Preserve nonzero geometric feedback at conformal boundaries with smooth inverse-square decay.
    tiny = cp.float64(1e-12)
    log_lo = cp.log(cp.maximum(min_val, tiny))
    log_hi = cp.log(cp.maximum(max_val, cp.maximum(min_val, tiny) + tiny))
    log_omega = cp.log(cp.maximum(omega_sq, tiny))
    span = (log_hi - log_lo) + tiny
    xi = (log_omega - log_lo) / span
    d_low = xi + cp.float64(1e-6)
    d_high = (cp.float64(1.0) - xi) + cp.float64(1e-6)
    soft_decay = cp.float64(1.0) / (
        cp.float64(1.0)
        + cp.float64(1.0) / (d_low * d_low)
        + cp.float64(1.0) / (d_high * d_high)
    )
    return d_omega_d_rho * soft_decay

@cp.fuse()
def compute_kt_stage_base(E2, psi_k, Q, N_k):
    return E2 * psi_k + Q * N_k

@cp.fuse()
def compute_kt_stage_c(E2, a_k, Q, N_b, N_a):
    return E2 * a_k + Q * (2.0 * N_b - N_a)

@cp.fuse()
def combine_kt_etdrk4(psi_k, N_n, N_a, N_b, N_c, E, f1, f2, f3):
    return E * psi_k + f1 * N_n + 2.0 * f2 * (N_a + N_b) + f3 * N_c

# =============================================================================
# ETDRK4 Solver Architecture (Rules 3, 4, 8, 9, 13)
# =============================================================================

class ETDRK4Solver:
    def __init__(self, N_grid, L_domain, dt, params):
        self.N = N_grid
        self.L = L_domain
        self.dt = dt
        self.D_spatial = 3.0
        self.params = params
        self._geometry_params = dict(params)
        # Simulation geometry always uses local-density-only path: fixed bounds, no global-stats cap.
        self._simulation_geometry_params = dict(params)
        self._simulation_geometry_params['param_skip_topology_cap'] = True
        self._global_stats_eps = float(params.get("global_stats_epsilon", 1e-16))
        self._dist_backend = "none"
        self._dist_rank = 0
        self._dist_world_size = 1
        self._cupyx_dist = None
        self._mpi_module = None
        self._mpi_comm = None
        self.distributed_enabled = False
        self._init_distributed_backend()
        if self.distributed_enabled:
            self._geometry_params["global_stats_enabled"] = True
            self._geometry_params["use_global_stats"] = True
            self._geometry_params["distributed_enabled"] = True

        self.D_diff = params.get('param_D', 1.0)
        self.eta = params.get('param_eta', 0.1)
        self.rho_vac = params.get('param_rho_vac', 0.0)
        # Accept both canonical names and hunt-config alias names so that
        # param_splash_coupling / param_splash_fraction from hunt manifests map
        # correctly to the s and f nonlinear coefficients.
        self.a = params.get('param_a', 0.0)
        self.s = params.get('param_s', params.get('param_splash_coupling', 0.0))
        self.f = params.get('param_f', params.get('param_splash_fraction', 0.0))

        k = cp.fft.fftfreq(N_grid, d=L_domain / N_grid).astype(cp.float64) * (2.0 * np.float64(np.pi))
        self.kx, self.ky, self.kz = cp.meshgrid(k, k, k, indexing='ij')
        self.k_sq = self.kx**2 + self.ky**2 + self.kz**2

        self.ikx = 1j * self.kx
        self.iky = 1j * self.ky
        self.ikz = 1j * self.kz
        self.minus_k_sq = -self.k_sq

        self.c_affect = cp.float64(params.get('param_c_affect', 1.0))
        self.c_sq_k_sq = (self.c_affect ** 2) * self.k_sq

        # [ALETHEIA V4.4] Directive 6: Remove Artificial Damping
        self.derivative_filter = cp.ones_like(self.k_sq, dtype=cp.float64)
        self.ikx_filtered = self.ikx.copy()
        self.iky_filtered = self.iky.copy()
        self.ikz_filtered = self.ikz.copy()
        self.minus_k_sq_filtered = self.minus_k_sq.copy()
        self._rho_has_state = False
        self._entropy_link = 0.0 # Disable dynamic entropy filter

        # Stiff flat Laplacian belongs in L_k so ETDRK4 exponentiates it.
        # N_op carries only the geometry correction D(Δ_g - Δ)ψ plus the polynomial nonlinearity.
        self.L_k = (-self.D_diff * self.k_sq + (-self.eta + 1j * self.rho_vac)).astype(cp.complex128)

        # [ALETHEIA V4.4] Directive 4: Adaptive ETDRK4 Contour (M >= 64)
        M = 64
        theta = cp.exp(1j * cp.pi * (cp.arange(1, M + 1, dtype=cp.float64) - 0.5) / M).astype(cp.complex128)
        r = cp.float64(1.0)

        w = (self.L_k * dt).astype(cp.complex128, copy=False)

        Q_acc = cp.zeros_like(w, dtype=cp.complex128)
        f1_acc = cp.zeros_like(w, dtype=cp.complex128)
        f2_acc = cp.zeros_like(w, dtype=cp.complex128)
        f3_acc = cp.zeros_like(w, dtype=cp.complex128)

        for i in range(M):
            z = r * theta[i]
            w_exp = w + z
            Q_acc += (cp.exp(w_exp / 2.0) - 1.0) / w_exp
            exp_w = cp.exp(w_exp)
            f1_acc += (-4.0 - w_exp + exp_w * (4.0 - 3.0 * w_exp + w_exp**2)) / (w_exp**3)
            f2_acc += (2.0 + w_exp + exp_w * (w_exp - 2.0)) / (w_exp**3)
            f3_acc += (-4.0 - 3.0 * w_exp - w_exp**2 + exp_w * (4.0 - w_exp)) / (w_exp**3)

        self.Q = dt * cp.real(Q_acc / M)
        self.f1 = dt * cp.real(f1_acc / M)
        self.f2 = dt * cp.real(f2_acc / M)
        self.f3 = dt * cp.real(f3_acc / M)

        self.E = cp.exp(w)
        self.E2 = cp.exp(w / 2.0)

        # param_dealias_fraction lets the refinement ladder vary the anti-aliasing cutoff
        # without touching the solver physics.  Default 0.5 preserves existing behaviour.
        _dealias_frac = float(params.get('param_dealias_fraction', 0.5))
        self.dealias_mask = (cp.sqrt(self.k_sq) <= (_dealias_frac * cp.max(cp.sqrt(self.k_sq)))).astype(cp.float64)

        shape = (N_grid, N_grid, N_grid)
        self.N_real_buf = cp.empty(shape, dtype=cp.complex128)
        self.batch_k = cp.empty((5, N_grid, N_grid, N_grid), dtype=cp.complex128)
        self.batch_real = cp.empty((5, N_grid, N_grid, N_grid), dtype=cp.complex128)
        self.rho = cp.empty(shape, dtype=cp.float64)
        self.omega = cp.empty(shape, dtype=cp.float64)
        self.omega_sq = cp.empty(shape, dtype=cp.float64)
        self.A_real = cp.zeros(shape, dtype=cp.float64)
        self.A_k = cp.zeros(shape, dtype=cp.complex128)
        self.A_dot_k = cp.zeros(shape, dtype=cp.complex128)
        self.rho_floor = cp.float64(1e-7)
        self.omega_sq_min = cp.float64(1e-9)
        self.omega_sq_max = cp.float64(1e6)
        self._rho_has_state = False
        self.last_N_a = None
        self.last_N_b = None
        self.last_N_c = None

        self.single_plan = get_fft_plan(self.N_real_buf, axes=(0,1,2))
        self.batch_plan = get_fft_plan(self.batch_k, axes=(1,2,3))

    def _init_distributed_backend(self):
        distributed_requested = _as_bool(self.params.get('distributed_enabled', False)) or _as_bool(
            self.params.get('domain_decomposed', False)
        )
        self.distributed_enabled = distributed_requested
        if not distributed_requested:
            return

        backend_pref = str(self.params.get("distributed_backend", "auto")).strip().lower()

        if backend_pref in {"auto", "cupyx", "nccl"}:
            try:
                import cupyx.distributed as cupyx_dist

                has_all_reduce = hasattr(cupyx_dist, "all_reduce") and callable(getattr(cupyx_dist, "all_reduce"))
                has_rank = hasattr(cupyx_dist, "get_rank") and callable(getattr(cupyx_dist, "get_rank"))
                has_world = hasattr(cupyx_dist, "get_world_size") and callable(getattr(cupyx_dist, "get_world_size"))
                has_init = hasattr(cupyx_dist, "init_process_group") and callable(getattr(cupyx_dist, "init_process_group"))

                if has_all_reduce and has_rank and has_world and has_init:
                    if hasattr(cupyx_dist, "is_initialized") and callable(getattr(cupyx_dist, "is_initialized")):
                        if not cupyx_dist.is_initialized():
                            cupyx_dist.init_process_group(backend="nccl")
                    else:
                        cupyx_dist.init_process_group(backend="nccl")

                    self._cupyx_dist = cupyx_dist
                    self._dist_backend = "cupyx"
                    self._dist_rank = int(cupyx_dist.get_rank())
                    self._dist_world_size = int(cupyx_dist.get_world_size())
                    logging.info(
                        f"Distributed backend initialized: cupyx(rank={self._dist_rank}, world={self._dist_world_size})"
                    )
                    return

                logging.warning(
                    "cupyx.distributed detected but required process-group collectives are unavailable; "
                    "falling back to mpi4py."
                )
            except Exception as exc:
                logging.warning(f"cupyx.distributed initialization failed ({exc}); falling back to mpi4py.")

        if backend_pref in {"auto", "mpi", "mpi4py", "cupyx", "nccl"}:
            try:
                from mpi4py import MPI

                self._mpi_module = MPI
                self._mpi_comm = MPI.COMM_WORLD
                self._dist_backend = "mpi4py"
                self._dist_rank = int(self._mpi_comm.Get_rank())
                self._dist_world_size = int(self._mpi_comm.Get_size())
                logging.info(
                    f"Distributed backend initialized: mpi4py(rank={self._dist_rank}, world={self._dist_world_size})"
                )
                return
            except Exception as exc:
                raise RuntimeError(
                    "Distributed mode requested but no collective backend initialized. "
                    "Install/configure cupyx.distributed (NCCL) or mpi4py."
                ) from exc

        raise RuntimeError(
            f"Unsupported distributed_backend='{backend_pref}'. Use 'auto', 'cupyx', 'nccl', or 'mpi4py'."
        )

    def _compute_global_mu_sigma(self, rho_field):
        local_sum = cp.sum(rho_field, dtype=cp.float64)
        local_sq_sum = cp.sum(rho_field * rho_field, dtype=cp.float64)
        local_count = cp.asarray(rho_field.size, dtype=cp.float64)

        if not self.distributed_enabled or self._dist_world_size <= 1:
            global_sum = local_sum
            global_sq_sum = local_sq_sum
            global_count = local_count
        elif self._dist_backend == "cupyx":
            payload = cp.stack((local_sum, local_sq_sum, local_count)).astype(cp.float64, copy=False)
            reduced = None
            try:
                reduced = self._cupyx_dist.all_reduce(payload)
            except TypeError:
                try:
                    reduced = self._cupyx_dist.all_reduce(payload, op="sum")
                except TypeError:
                    self._cupyx_dist.all_reduce(payload, "sum")
                    reduced = payload

            if reduced is None:
                reduced = payload
            global_sum = reduced[0]
            global_sq_sum = reduced[1]
            global_count = reduced[2]
        elif self._dist_backend == "mpi4py":
            local_arr = cp.asnumpy(cp.stack((local_sum, local_sq_sum, local_count)).astype(cp.float64, copy=False))
            global_arr = np.empty_like(local_arr)
            self._mpi_comm.Allreduce(local_arr, global_arr, op=self._mpi_module.SUM)
            global_sum = cp.asarray(global_arr[0], dtype=cp.float64)
            global_sq_sum = cp.asarray(global_arr[1], dtype=cp.float64)
            global_count = cp.asarray(global_arr[2], dtype=cp.float64)
        else:
            raise RuntimeError("Distributed mode active but no collective backend is available.")

        global_count = cp.maximum(global_count, cp.asarray(1.0, dtype=cp.float64))
        global_mu = global_sum / global_count
        variance = cp.maximum(
            (global_sq_sum / global_count) - (global_mu * global_mu),
            cp.asarray(self._global_stats_eps, dtype=cp.float64),
        )
        global_sigma = cp.sqrt(variance)
        return global_mu, global_sigma

    def fft_single(self, x):
        x_safe = x.astype(self.N_real_buf.dtype, copy=False)
        return cufft.fftn(x_safe, axes=(0,1,2), plan=self.single_plan)

    def ifft_single(self, x_k):
        x_k_safe = x_k.astype(self.batch_k.dtype, copy=False)
        return cufft.ifftn(x_k_safe, axes=(0,1,2), plan=self.single_plan)

    def ifft_batch(self, stack_k):
        return cufft.ifftn(stack_k, axes=(1,2,3), plan=self.batch_plan)

    def _update_derivative_filter(self, alpha_eff):
        alpha_eff = cp.float64(alpha_eff)
        cp.exp(-alpha_eff * self._filter_exp_base, out=self.derivative_filter)
        cp.multiply(self.ikx, self.derivative_filter, out=self.ikx_filtered)
        cp.multiply(self.iky, self.derivative_filter, out=self.iky_filtered)
        cp.multiply(self.ikz, self.derivative_filter, out=self.ikz_filtered)
        cp.multiply(self.minus_k_sq, self.derivative_filter, out=self.minus_k_sq_filtered)

    def update_dynamic_filters(self):
        # Called from outer simulation cadence only; never from N_op/step hot loop.
        if self._entropy_link == 0.0 or not self._rho_has_state:
            return

        rho_sum = cp.sum(self.rho, dtype=cp.float64)
        rho_sum_val = float(rho_sum)
        if not np.isfinite(rho_sum_val) or rho_sum_val <= 0.0:
            return

        rho_prob = self.rho / rho_sum_val
        entropy = -cp.sum(rho_prob * cp.log(rho_prob + self._entropy_eps), dtype=cp.float64)
        entropy_val = float(entropy)
        if not np.isfinite(entropy_val):
            return
        entropy_max = np.log(float(self.rho.size))
        if entropy_max <= 0.0:
            return

        entropy_norm = float(np.clip(entropy_val / entropy_max, 0.0, 1.0))
        span = self._entropy_alpha_max - self._entropy_alpha_min
        alpha_eff = self._entropy_alpha_min + (self._entropy_link * entropy_norm * span)
        alpha_eff = float(np.clip(alpha_eff, self._entropy_alpha_min, self._entropy_alpha_max))

        if self._last_alpha_eff is not None and abs(alpha_eff - self._last_alpha_eff) < self._filter_update_tol:
            return

        self._update_derivative_filter(alpha_eff)
        self._last_alpha_eff = alpha_eff

    def update_field_of_affect(self, rho_k, dt):
        """
        Integrate the auxiliary wave equation in spectral space:
        d2(A_k)/dt2 = -c^2 * k^2 * A_k + rho_k
        """
        dt64 = cp.float64(dt)
        rho_k_safe = rho_k.astype(cp.complex128, copy=False)

        acceleration_k = -self.c_sq_k_sq * self.A_k + rho_k_safe
        self.A_dot_k += acceleration_k * dt64
        self.A_k += self.A_dot_k * dt64
        self.A_k *= self.dealias_mask
        self.A_real[:] = self.ifft_single(self.A_k).real.astype(cp.float64, copy=False)
        return self.A_k

    def N_op(self, psi_k):
        """
        Calculates N(psi) directly from the spectral state.
        Uses batched cuFFT transforms and single fused kernels to decimate overhead.
        """
        # 1. Build derivative spectra in-place
        cp.copyto(self.batch_k[0], psi_k)
        cp.multiply(self.ikx_filtered, psi_k, out=self.batch_k[1])
        cp.multiply(self.iky_filtered, psi_k, out=self.batch_k[2])
        cp.multiply(self.ikz_filtered, psi_k, out=self.batch_k[3])
        cp.multiply(self.minus_k_sq_filtered, psi_k, out=self.batch_k[4])

        # 2. Batched Transform (1 invocation produces all 5 real-space arrays)
        self.batch_real[:] = self.ifft_batch(self.batch_k)
        
        psi = self.batch_real[0]
        grad_x = self.batch_real[1]
        grad_y = self.batch_real[2]
        grad_z = self.batch_real[3]
        lap_flat = self.batch_real[4]

        # 3. Algebraic Geometry Sub-Pipeline with Preallocated Buffers
        self.rho[:] = fused_compute_rho(psi, self.rho_floor)
        self._rho_has_state = True

        # Geometry is derived from local stage density ρ = |ψ|² only.
        # _simulation_geometry_params disables the global μ+3σ topology cap.
        omega_sq_tmp, d_omega_sq_d_rho_tmp = derive_stable_conformal_factor_with_gradient(
            self.rho, self._simulation_geometry_params
        )
        self.omega_sq[:], self.omega[:] = fused_process_omega(
            omega_sq_tmp,
            self.omega_sq_min,
            self.omega_sq_max,
        )

        # Apply smooth conformal boundary window to ∂Ω²/∂ρ, then convert to ∂Ω/∂ρ.
        # unified_omega returns ∂Ω²/∂ρ; the conformal Laplacian needs ∂Ω/∂ρ = (1/2Ω) ∂Ω²/∂ρ.
        d_omega_sq_d_rho = fused_scale_derivative(
            self.omega_sq,
            d_omega_sq_d_rho_tmp,
            self.omega_sq_min,
            self.omega_sq_max,
        )
        d_omega_d_rho = d_omega_sq_d_rho / (2.0 * cp.maximum(self.omega, cp.float64(1e-15)))

        # 4. Covariant Laplacian (Fully Fused)
        lap_cov = calculate_cov_laplacian_fused(
            psi, grad_x, grad_y, grad_z, lap_flat, 
            self.omega, self.omega_sq, d_omega_d_rho, self.D_spatial
        )

        # 5. Synthesize Non-linear Field Operator
        self.N_real_buf[:] = calculate_nonlinear_rhs(
            psi, self.rho, lap_cov, lap_flat,
            self.D_diff, self.a, self.s, self.f
        ).astype(self.N_real_buf.dtype, copy=False)

        # 6. Single Spectral Transform & Dealiasing
        N_k = self.fft_single(self.N_real_buf)
        N_k *= self.dealias_mask
        
        return N_k

    def step(self, psi_k):
        """Kassam-Trefethen ETDRK4 Integrator operating natively in Spectral Space"""
        
        # --- Stage A (n) ---
        N_n = self.N_op(psi_k)
        
        # --- Stage B (a) ---
        a_k = compute_kt_stage_base(self.E2, psi_k, self.Q, N_n)
        N_a = self.N_op(a_k)
        self.last_N_a = N_a  # zero-copy reference: no device copy in hot loop
        
        # --- Stage C (b) ---
        b_k = compute_kt_stage_base(self.E2, psi_k, self.Q, N_a)
        N_b = self.N_op(b_k)
        self.last_N_b = N_b  # zero-copy reference
        
        # --- Stage D (c) ---
        c_k = compute_kt_stage_c(self.E2, a_k, self.Q, N_b, N_a)
        N_c = self.N_op(c_k)
        self.last_N_c = N_c  # zero-copy reference

        # --- Recombination ---
        psi_next_k = combine_kt_etdrk4(psi_k, N_n, N_a, N_b, N_c, self.E, self.f1, self.f2, self.f3)
        psi_next_k *= self.dealias_mask

        return psi_next_k.astype(self.batch_k.dtype, copy=False)

# =============================================================================
# Worker Orchestration & Telemetry 
# =============================================================================

def initialize_psi(N, L, seed):
    """Initializes standard Gaussian packet bound to domain."""
    cp.random.seed(seed)
    x = cp.linspace(-L/2, L/2, N, endpoint=False, dtype=cp.float64)
    X, Y, Z = cp.meshgrid(x, x, x, indexing='ij')
    R2 = X**2 + Y**2 + Z**2
    psi = cp.exp(-R2 / 2.0).astype(cp.complex128)
    noise = (cp.random.randn(*psi.shape) + 1j * cp.random.randn(*psi.shape)).astype(cp.complex128)
    return psi + 0.01 * noise

def run_simulation(
    N_grid,
    L_domain,
    T_steps,
    dt,
    seed,
    psi_params,
    output_path,
    config_hash=None,
    generation=None,
):
    solver = ETDRK4Solver(N_grid, L_domain, dt, psi_params)
    psi = initialize_psi(N_grid, L_domain, seed)
    
    # State is permanently held in Spectral Space
    psi_k = solver.fft_single(psi) * solver.dealias_mask
    
    collapse_threshold = psi_params.get('collapse_threshold', 1e10)
    force_nan_step_raw = os.environ.get("ASTE_FORCE_NAN_STEP", "").strip()
    force_nan_step = None
    if force_nan_step_raw:
        try:
            force_nan_step = int(force_nan_step_raw)
        except ValueError:
            logging.warning(f"Ignoring invalid ASTE_FORCE_NAN_STEP={force_nan_step_raw!r}")
    
    # Pre-allocate telemetry
    dV = (L_domain / N_grid)**3
    history = []
    extended_telemetry = []
    final_step = -1
    fail_open_reason = None
    sentinel_code = -1.0
    
    start_time = time.time()
    

    for step in range(T_steps):
        final_step = step
        # 1. Causal field update (must run once per dt step)
        psi_real_step = solver.ifft_single(psi_k)
        rho_real = cp.maximum(cp.abs(psi_real_step)**2, cp.float64(1e-7))
        rho_k = solver.fft_single(rho_real)
        rho_k *= solver.dealias_mask
        solver.update_field_of_affect(rho_k, dt)

        # --- [ALETHEIA V4.4] Update Lagged Global Stats ONCE per timestep ---
        if getattr(solver, 'distributed_enabled', False):
            solver._lagged_global_mu, solver._lagged_global_sigma = solver._compute_global_mu_sigma(solver.rho)

        # 2. Core Evolution (in Spectral Space)
        psi_k = solver.step(psi_k)

        # Test hook: deterministic NaN injection for sentinel validation.
        if force_nan_step is not None and step >= force_nan_step:
            psi_k[0, 0, 0] = cp.complex128(cp.nan + 0j)

        # 1.5 Dynamic filter update on telemetry cadence
        if step % 10 == 0 or step == T_steps - 1:
            solver.update_dynamic_filters()
        
        # 3. Spectral Phase Centering (Zero FFT cost)
        if step % 50 == 0:
            mean_psi = psi_k[0, 0, 0] / (N_grid**3)
            mean_phase = cp.angle(mean_psi)
            psi_k *= cp.exp(-1j * mean_phase)
        
        # 4. Lightweight Telemetry & Pure Math Termination Guards
        if step % 10 == 0 or step == T_steps - 1:
            psi_real = solver.ifft_single(psi_k)

            # Terminate purely on mathematical overflow (NaN/Inf)
            if not cp.isfinite(psi_real).all():
                logging.error(f"Worker Terminated: Mathematical overflow (NaN/Inf) detected at step {step}.")
                fail_open_reason = "math_explosion"
                sentinel_code = 1002.0
                break

            # Terminate on absolute amplitude threshold (Hardware/FP32 limit)
            max_amp = float(cp.max(cp.abs(psi_real)))
            if max_amp > collapse_threshold:
                logging.error(f"Worker Terminated: Explosive amplitude ({max_amp:.2e}) exceeded threshold at step {step}.")
                fail_open_reason = "math_explosion"
                sentinel_code = 1002.0
                break

            rho = cp.maximum(cp.abs(psi_real)**2, cp.float64(1e-7))

            # --- Invariant Monitoring: Amortized to step % 50, No asnumpy! ---
            if step > 0 and step % 50 == 0:
                mean_rho = float(cp.mean(rho))
                mean_phase = float(cp.mean(cp.angle(psi_real))) # [ALETHEIA V4.4] Phase Extraction
                if mean_rho < 1e-5:
                    logging.error(f"Silent Physics Drift: Rho Collapse detected at step {step}.")
                    fail_open_reason = "physics_drift"
                    sentinel_code = 1003.0
                    break

                mean_omega = float(cp.mean(solver.omega_sq))
                range_omega = float(cp.max(solver.omega_sq) - cp.min(solver.omega_sq))
                if not (0.1 < mean_omega < 1e6) or range_omega < 1e-8:
                    logging.error(f"Geometry Sanity Check Failed: omega_sq out of expected range at step {step}.")
                    fail_open_reason = "geometry_sanity"
                    sentinel_code = 1004.0
                    break

            energy = float(cp.sum(rho, dtype=cp.float64)) * dV
            c_invariant = float(cp.sum(rho * rho, dtype=cp.float64)) * dV
            history.append({
                'step': step,
                'energy': energy,
                'C_invariant': c_invariant,
                'mean_phase': mean_phase if 'mean_phase' in locals() else 0.0 # Telemetry upgrade
            })

    total_time = time.time() - start_time
    logging.info(f"Evolution complete in {total_time:.2f}s")

    if sentinel_code != -1.0:
        psi_snapshot = solver.ifft_single(psi_k)
        temp_path = f"{output_path}.tmp"
        f = h5py.File(temp_path, 'w')
        try:
            f.create_dataset(
                'psi_final',
                data=cp.asnumpy(psi_snapshot),
                chunks=True,
                compression='gzip',
                compression_opts=4,
            )
            f.create_dataset(
                'sentinel_code',
                data=np.array([sentinel_code], dtype=np.float64),
            )
            f.create_dataset(
                'sentinel_reason',
                data=np.array([fail_open_reason], dtype='S64'),
            )
            hist_grp = f.create_group('telemetry')
            hist_grp.create_dataset(
                'step',
                data=np.array([t['step'] for t in history], dtype=np.int64),
                chunks=True,
                compression='gzip',
                compression_opts=4,
            )
            hist_grp.create_dataset(
                'energy',
                data=np.array([t['energy'] for t in history], dtype=np.float64),
                chunks=True,
                compression='gzip',
                compression_opts=4,
            )
            hist_grp.create_dataset(
                'C_invariant',
                data=np.array([t['C_invariant'] for t in history], dtype=np.float64),
                chunks=True,
                compression='gzip',
                compression_opts=4,
            )
            f.flush()
        finally:
            f.close()

        os.replace(temp_path, output_path)

        if hasattr(os, 'sync'):
            os.sync()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        log_lifecycle_event(
            stage="h5_write",
            config_hash=config_hash,
            generation=generation if isinstance(generation, int) else None,
            details={"artifact_url": output_path, "sentinel": sentinel_code, "reason": fail_open_reason},
        )
        return {
            "status": "FAIL",
            "reason": fail_open_reason,
            "sentinel": sentinel_code,
            "artifact_url": output_path,
            "final_step": final_step,
        }
    
    # 4. Final Disk I/O 
    psi_final = solver.ifft_single(psi_k)
    rho_final = cp.abs(psi_final)**2
    A_final = solver.A_real
    A_dot_final = solver.A_dot_k
    
    # ASTE D.5: Explicitly derive final geometry for validation ingestion
    final_geometry_params = psi_params
    if solver.distributed_enabled:
        global_mu, global_sigma = solver._compute_global_mu_sigma(cp.maximum(rho_final, 1e-12))
        final_geometry_params = dict(psi_params)
        final_geometry_params["global_stats_enabled"] = True
        final_geometry_params["use_global_stats"] = True
        final_geometry_params["distributed_enabled"] = True
        final_geometry_params["global_mu"] = global_mu
        final_geometry_params["global_sigma"] = global_sigma

    omega_sq_final = derive_stable_conformal_factor(rho_final, final_geometry_params)

    energy_history = np.array([t['energy'] for t in history], dtype=np.float64)
    if energy_history.size == 0:
        energy_sparkline = np.zeros(100, dtype=np.float64)
    elif energy_history.size == 1:
        energy_sparkline = np.full(100, float(energy_history[0]), dtype=np.float64)
    else:
        src_idx = np.linspace(0.0, float(energy_history.size - 1), num=energy_history.size, dtype=np.float64)
        dst_idx = np.linspace(0.0, float(energy_history.size - 1), num=100, dtype=np.float64)
        energy_sparkline = np.interp(dst_idx, src_idx, energy_history).astype(np.float64)

    temp_path = f"{output_path}.tmp"
    f = h5py.File(temp_path, 'w')
    try:
        f.create_dataset(
            'psi_final',
            data=cp.asnumpy(psi_final),
            chunks=True,
            compression='gzip',
            compression_opts=4,
        )
        f.create_dataset(
            'omega_sq_final',
            data=cp.asnumpy(omega_sq_final),
            chunks=True,
            compression='gzip',
            compression_opts=4,
        )
        f.create_dataset(
            'A_final',
            data=cp.asnumpy(A_final),
            chunks=True,
            compression='gzip',
            compression_opts=4,
        )
        f.create_dataset(
            'A_dot_final',
            data=cp.asnumpy(A_dot_final),
            chunks=True,
            compression='gzip',
            compression_opts=4,
        )
        if solver.last_N_a is not None:
            f.create_dataset(
                'N_a_stage',
                data=cp.asnumpy(solver.last_N_a),
                chunks=True,
                compression='gzip',
                compression_opts=4,
            )
            f.create_dataset(
                'N_b_stage',
                data=cp.asnumpy(solver.last_N_b),
                chunks=True,
                compression='gzip',
                compression_opts=4,
            )
            f.create_dataset(
                'N_c_stage',
                data=cp.asnumpy(solver.last_N_c),
                chunks=True,
                compression='gzip',
                compression_opts=4,
            )

        hist_grp = f.create_group('telemetry')
        hist_grp.create_dataset(
            'step',
            data=np.array([t['step'] for t in history], dtype=np.int64),
            chunks=True,
            compression='gzip',
            compression_opts=4,
        )
        hist_grp.create_dataset(
            'energy',
            data=np.array([t['energy'] for t in history], dtype=np.float64),
            chunks=True,
            compression='gzip',
            compression_opts=4,
        )
        hist_grp.create_dataset(
            'energy_sparkline',
            data=energy_sparkline,
            chunks=True,
            compression='gzip',
            compression_opts=4,
        )
        hist_grp.create_dataset(
            'C_invariant',
            data=np.array([t['C_invariant'] for t in history], dtype=np.float64),
            chunks=True,
            compression='gzip',
            compression_opts=4,
        )

        ext_grp = f.create_group('extended_telemetry')
        if extended_telemetry:
            step_values = np.array([t['step'] for t in extended_telemetry], dtype=np.int64)
            time_values = np.array([t['sim_time'] for t in extended_telemetry], dtype=np.float64)
            dt_values = np.array([t['dt'] for t in extended_telemetry], dtype=np.float64)
            grid_values = np.array([t['grid_shape'] for t in extended_telemetry], dtype=np.int32)
            hash_values = np.array([str(t['params_hash'] or "") for t in extended_telemetry], dtype='S128')
        else:
            step_values = np.array([final_step], dtype=np.int64)
            time_values = np.array([total_time], dtype=np.float64)
            dt_values = np.array([dt], dtype=np.float64)
            grid_values = np.array([N_grid], dtype=np.int32)
            hash_values = np.array([config_hash or ""], dtype='S128')

        ext_grp.create_dataset('step_count', data=step_values, chunks=True, compression='gzip', compression_opts=4)
        ext_grp.create_dataset('sim_time', data=time_values, chunks=True, compression='gzip', compression_opts=4)
        ext_grp.create_dataset('dt', data=dt_values, chunks=True, compression='gzip', compression_opts=4)
        ext_grp.create_dataset('grid_shape', data=grid_values, chunks=True, compression='gzip', compression_opts=4)
        ext_grp.create_dataset('params_hash', data=hash_values, chunks=True, compression='gzip', compression_opts=4)

        solver_contract = {
            "solver_contract_version": SOLVER_CONTRACT_VERSION,
            "geometry_source": "local_stage_rho",
            "auxiliary_geometry": False,
            "topology_cap_in_simulation": False,
            "linear_operator": "-D*k^2 - eta + i*rho_vac",
        }
        f.create_dataset(
            'solver_contract',
            data=np.array([json.dumps(solver_contract)], dtype='S512'),
        )
        f.flush()
    finally:
        f.close()


    os.replace(temp_path, output_path)

    # ASTE D.6: Force NFS metadata sync and explicitly release VRAM for daemon safety
    if hasattr(os, 'sync'):
        os.sync()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    log_lifecycle_event(
        stage="h5_write",
        config_hash=config_hash,
        generation=generation if isinstance(generation, int) else None,
        details={"artifact_url": output_path},
    )
    return {
        "status": "PENDING_VALIDATION",
        "artifact_url": output_path,
        "final_step": final_step,
    }

# =============================================================================
# Interface Entry Point
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ASTE ETDRK4 GPU Solver")
    parser.add_argument("--params", required=False, help="Path to raw parameters JSON")
    parser.add_argument("--manifest", required=False, help="Path to distributed job manifest JSON")
    parser.add_argument("--output", required=False, help="Path to output HDF5 artifact")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')

    if not args.params and not args.manifest:
        parser.error("Must provide either --params or --manifest")

    params = {}
    manifest_config_hash = None
    manifest_generation = None


    output_path = args.output

    # 1. Distributed Manifest Parsing
    if args.manifest:
        with open(args.manifest, 'r') as f:
            manifest_data = json.load(f)
        params = manifest_data.get('params', {})
        manifest_config_hash = manifest_data.get("config_hash")
        manifest_generation = manifest_data.get("generation")
        config_hash = manifest_data.get("config_hash")
        if not config_hash:
            parser.error("Manifest is missing config_hash")
        if not output_path:
            output_path = f"rho_history_{config_hash}.h5"
            
    # 2. Legacy Raw Params Parsing
    elif args.params:
        with open(args.params, 'r') as f:
            params = json.load(f)
        config_hash = params.get("config_hash")
        if not config_hash:
            parser.error("Params missing config_hash")
        if not output_path:
            output_path = f"rho_history_{config_hash}.h5"
    
    # Ensure output directory exists
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Extract simulation geometry & time parameters from manifest/config payload.
    # Aggressive key extraction to prevent casing drift
    sim_params = params.get('simulation', {})
    n_grid = sim_params.get('n_grid') or sim_params.get('N_grid', 64)
    t_steps = sim_params.get('t_steps') or sim_params.get('T_steps', 250)
    dt = sim_params.get('dt', 0.001)
    l_domain = sim_params.get('l_domain') or sim_params.get('L_domain', 10.0)
    GLOBAL_SEED = int(params.get('global_seed', 42))

    N_GRID = int(n_grid)
    L_DOMAIN = float(l_domain)
    T_STEPS = int(t_steps)
    DT = float(dt)

    # Flatten nested physics parameters into a flat dictionary
    psi_params_clean = {}
    invalid_param_keys = []

    def extract_params(source_dict):
        for k, v in source_dict.items():
            if isinstance(v, dict): 
                extract_params(v)
            elif k.startswith('param_') or k == 'collapse_threshold':
                if v is None:
                    continue
                if isinstance(v, str) and not v.strip():
                    continue
                try:
                    psi_params_clean[k] = float(v)
                except (TypeError, ValueError):
                    invalid_param_keys.append(str(k))

    extract_params(params)

    if invalid_param_keys:
        parser.error(
            "Invalid numeric value(s) for physics parameters: " + ", ".join(sorted(set(invalid_param_keys)))
        )
    
    logging.info(f"Initializing ETDRK4 Worker -> Grid: {N_GRID}^3, Steps: {T_STEPS}")
    
    # Launch Mathematical Core
    result_payload = run_simulation(
        N_GRID,
        L_DOMAIN,
        T_STEPS,
        DT,
        GLOBAL_SEED,
        psi_params_clean,
        output_path,
        config_hash=manifest_config_hash,
        generation=manifest_generation,
    )
    logging.info(f"Worker result payload: {json.dumps(result_payload, sort_keys=True)}")
