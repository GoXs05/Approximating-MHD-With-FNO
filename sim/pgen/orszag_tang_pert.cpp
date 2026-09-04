//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file orszag_tang_pert.cpp
//! \brief Orszag-Tang vortex with runtime parameters and a seeded perturbation.
//!
//! Derived from Athena++'s orszag_tang.cpp, which hardcodes every constant and so can
//! only ever produce one trajectory. A surrogate trained on a single trajectory has
//! nothing to generalize across, so this generator exposes the base state to the input
//! file and adds a reproducible perturbation controlled by <problem>/pert_seed.
//!
//! The magnetic perturbation is applied to the vector potential az, and b is taken as
//! its curl exactly as upstream does, so the face-centered field constrained transport
//! evolves is solenoidal to machine zero for any perturbation. The velocity
//! perturbation comes from a stream function, so it is divergence-free in the plane.
//!
//! Output holds Bcc, not the face field, and a cell-centered difference of Bcc is not
//! the same quantity. Upstream reads as machine zero there only because its az is
//! separable, az = f(x) + g(y), which makes each directional derivative vanish on its
//! own. The perturbation is not separable, so cell-centered div(B) starts near 6e-3
//! instead. That is discretization error, not a broken field. The unperturbed vortex
//! passes the same figure by t~0.6 on its own once the flow steepens.
//!
//! Every field depends on x and y only, so the run stays invariant along z, matching
//! the upstream generator.
//!
//! Parameters are read once in InitUserMeshData rather than per MeshBlock. See the
//! note above the file-scope copies for why that distinction matters.
//!
//! <problem> parameters (all optional, defaults reproduce upstream bit for bit):
//!   b0, d0, v0, p0   base field, density, velocity and pressure
//!   pert_amp_v       velocity perturbation amplitude, relative to v0
//!   pert_amp_b       vector potential perturbation amplitude, relative to b0
//!   pert_modes       number of Fourier modes in the perturbation
//!   pert_kmax        largest wavenumber used
//!   pert_seed        RNG seed, the only thing that needs to change between runs
//========================================================================================

// C headers

// C++ headers
#include <cmath>      // sqrt(), sin(), cos()
#include <random>     // mt19937, uniform_real_distribution
#include <vector>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

#if !MAGNETIC_FIELDS_ENABLED
#error "This problem generator requires magnetic fields"
#endif

namespace {
struct Modes {
  std::vector<Real> kx, ky, amp, phase;
};

// Read once in InitUserMeshData, not per MeshBlock. GetOrAddReal writes a missing
// default back as a 6-digit string, so the first caller gets the exact double and
// every later one re-parses the truncated text. Per-block reads therefore gave
// neighbouring blocks base states differing by ~1e-6, a grid-aligned seam in the
// initial condition.
Real B0, d0, v0, p0, amp_v, amp_b;
Modes mv, mb;

Modes DrawModes(int nmodes, int kmax, int seed, int stream) {
  std::mt19937 rng(static_cast<unsigned int>(seed * 1000 + stream));
  std::uniform_real_distribution<Real> phase(0.0, 2.0 * PI);
  std::uniform_real_distribution<Real> sign(-1.0, 1.0);
  std::uniform_int_distribution<int> wave(-kmax, kmax);

  Modes m;
  int drawn = 0;
  while (drawn < nmodes) {
    int kx = wave(rng);
    int ky = wave(rng);
    if (kx == 0 && ky == 0) continue;  // a constant mode adds nothing
    m.kx.push_back(static_cast<Real>(kx));
    m.ky.push_back(static_cast<Real>(ky));
    // 1/k falloff puts most of the power at large scales, as in the base vortex
    Real k = std::sqrt(static_cast<Real>(kx * kx + ky * ky));
    m.amp.push_back(sign(rng) / k);
    m.phase.push_back(phase(rng));
    drawn++;
  }
  return m;
}

Real Psi(const Modes &m, Real x, Real y) {
  Real s = 0.0;
  for (std::size_t n = 0; n < m.kx.size(); ++n)
    s += m.amp[n] * std::sin(TWO_PI * (m.kx[n] * x + m.ky[n] * y) + m.phase[n]);
  return s;
}

// d(Psi)/dy and -d(Psi)/dx, giving a divergence-free planar field
Real dPsiDy(const Modes &m, Real x, Real y) {
  Real s = 0.0;
  for (std::size_t n = 0; n < m.kx.size(); ++n)
    s += m.amp[n] * TWO_PI * m.ky[n] *
         std::cos(TWO_PI * (m.kx[n] * x + m.ky[n] * y) + m.phase[n]);
  return s;
}

Real dPsiDx(const Modes &m, Real x, Real y) {
  Real s = 0.0;
  for (std::size_t n = 0; n < m.kx.size(); ++n)
    s += m.amp[n] * TWO_PI * m.kx[n] *
         std::cos(TWO_PI * (m.kx[n] * x + m.ky[n] * y) + m.phase[n]);
  return s;
}
}  // namespace

void Mesh::InitUserMeshData(ParameterInput *pin) {
  B0 = pin->GetOrAddReal("problem", "b0", 1.0 / std::sqrt(4.0 * PI));
  d0 = pin->GetOrAddReal("problem", "d0", 25.0 / (36.0 * PI));
  v0 = pin->GetOrAddReal("problem", "v0", 1.0);
  p0 = pin->GetOrAddReal("problem", "p0", 5.0 / (12.0 * PI));

  amp_v = pin->GetOrAddReal("problem", "pert_amp_v", 0.0);
  amp_b = pin->GetOrAddReal("problem", "pert_amp_b", 0.0);
  int nmodes = pin->GetOrAddInteger("problem", "pert_modes", 6);
  int kmax = pin->GetOrAddInteger("problem", "pert_kmax", 4);
  int seed = pin->GetOrAddInteger("problem", "pert_seed", 0);

  mv = DrawModes(nmodes, kmax, seed, 1);
  mb = DrawModes(nmodes, kmax, seed, 2);
  return;
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  Real gm1 = peos->GetGamma() - 1.0;

  AthenaArray<Real> az;
  az.NewAthenaArray(ncells2, ncells1);

  for (int j = js; j <= je + 1; ++j) {
    for (int i = is; i <= ie + 1; ++i) {
      Real x = pcoord->x1f(i), y = pcoord->x2f(j);
      az(j, i) = B0 / (4.0 * PI) * (std::cos(4.0 * PI * x) - 2.0 * std::cos(TWO_PI * y));
      az(j, i) += amp_b * B0 * Psi(mb, x, y);
    }
  }

  for (int k = ks; k <= ke; k++) {
    for (int j = js; j <= je; j++) {
      for (int i = is; i <= ie; i++) {
        Real x = pcoord->x1v(i), y = pcoord->x2v(j);
        Real vx = v0 * std::sin(TWO_PI * y) + amp_v * v0 * dPsiDy(mv, x, y);
        Real vy = -v0 * std::sin(TWO_PI * x) - amp_v * v0 * dPsiDx(mv, x, y);
        phydro->u(IDN, k, j, i) = d0;
        phydro->u(IM1, k, j, i) = d0 * vx;
        phydro->u(IM2, k, j, i) = d0 * vy;
        phydro->u(IM3, k, j, i) = 0.0;
      }
    }
  }

  // b as the curl of az, which is what keeps div(B) at machine zero
  for (int k = ks; k <= ke; k++) {
    for (int j = js; j <= je; j++) {
      for (int i = is; i <= ie + 1; i++) {
        pfield->b.x1f(k, j, i) = (az(j + 1, i) - az(j, i)) / pcoord->dx2f(j);
      }
    }
  }
  for (int k = ks; k <= ke; k++) {
    for (int j = js; j <= je + 1; j++) {
      for (int i = is; i <= ie; i++) {
        pfield->b.x2f(k, j, i) = (az(j, i) - az(j, i + 1)) / pcoord->dx1f(i);
      }
    }
  }
  for (int k = ks; k <= ke + 1; k++) {
    for (int j = js; j <= je; j++) {
      for (int i = is; i <= ie; i++) {
        pfield->b.x3f(k, j, i) = 0.0;
      }
    }
  }

  if (NON_BAROTROPIC_EOS) {
    for (int k = ks; k <= ke; k++) {
      for (int j = js; j <= je; j++) {
        for (int i = is; i <= ie; i++) {
          phydro->u(IEN, k, j, i) =
              p0 / gm1 +
              0.5 * (SQR(0.5 * (pfield->b.x1f(k, j, i) + pfield->b.x1f(k, j, i + 1))) +
                     SQR(0.5 * (pfield->b.x2f(k, j, i) + pfield->b.x2f(k, j + 1, i))) +
                     SQR(0.5 * (pfield->b.x3f(k, j, i) + pfield->b.x3f(k + 1, j, i)))) +
              (0.5) * (SQR(phydro->u(IM1, k, j, i)) + SQR(phydro->u(IM2, k, j, i)) +
                       SQR(phydro->u(IM3, k, j, i))) / phydro->u(IDN, k, j, i);
        }
      }
    }
  }

  return;
}
