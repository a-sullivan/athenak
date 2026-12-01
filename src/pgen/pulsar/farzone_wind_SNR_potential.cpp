//========================================================================================
// AthenaK pgen: Pgen for sin^2theta or sin^4 theta PWN (Cartesian SR MHD)
//
// Magnetic field:
//   Toroidal field with equatorial current sheet of width chi
//      - wind advected outward radially by pulsar motion
//      - collides with external nebula
//  
//
//   Properties:
//     Equatorial current sheet with width 2*chi
//     Outside -chi < theta-pi/2 < chi, 
//          constant B with positive sign in northern hemisphere and negative sign in south 
//     
//
// 
//
// Parameters (<problem>):
//   x0, y0, z0      center (default 0)
//   r_star           neutron star radius (default 1.0)
//  sigma0           initial  magnetization (default 10)
// theta0           regularization parameter for poles to ensure no numerical issues
//   rho0            SNR density (set by choosing L_pw, Me, L_phys, and ell)
//   p0              SNR pressure

//
// Notes:
//   - Primitives in SR MHD: w(IVX/IVY/IVZ) = 4-velocity u^i = gamma*v^i.
//   - w(IEN) = internal energy density rho*eps = P/(gamma_ad - 1).
//   - u(IEN) = E - D  (AthenaK evolves total energy minus rest-mass density).
//   - All device kernels capture host params as scalars (no namespace static reads).
//   - CT seeding uses midpoint-rule A evaluations (second-order face fields).
//   - Parameters are read on both fresh start and restart so user_srcs_func works.
//========================================================================================

#include <cmath>
#include <cstdlib>
#include <iostream>
#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "eos/ideal_c2p_mhd.hpp"
#include "mhd/mhd.hpp"
#include "coordinates/cell_locations.hpp"
#include "pgen/pgen.hpp"
#include <cmath>

namespace pw {
// ------ Parameters ------- //
struct Params {
    //Geometry
    Real x0, y0, z0; // center of the simulation domain

    // Pulsar 
    Real r_star; 
    Real chi;
    Real r_blend;

    // Magnetosphere
    Real sigma0;
    Real beta0;
    Real L_pw;
    Real L_0;
    Real rho_surf;
    Real B0;
    Real gamma_wind;
    Real v_r_wind;
    bool sin4; 
    bool cold_sheet;
    bool reset_b;
    bool blend_b;
    bool cubic;
    bool scalpotential;

    //Regularization
    Real b;
    Real theta0;
    Real frac_star;
    Real r_interior;
    Real epsilon;
    Real edge_width;


    //track floors
    Real gamma_max;
    Real sigma_max;
    Real beta_min;
    Real dfloor;
    Real pfloor;

    // scalars
    int nscalars;

    // Supernova remnant
    Real rho0;  // density in the SNR
    Real p0;     // presure inside SNR
    Real r_i;   // radius which denotes boundary between SNR and PWN
    Real v_i;   // the initial SNR velocity at the boundary between SNR and PWN
    Real r_e;   // the external radius of the SNR

    // physical values
    Real Me; // Mass of SNR ejecta in grams
    Real L_phys; // physical luminosity of the pulsar wind in erg/s
    Real ell; // physical length scale of the grid in cm

    // vacuum region
    Real r_vac; // radius within which to fill the pulsar wind in volume
    Real vac_smooth; // the smoothness of the exponential drop in magnetic field from pulsar wind region to vacuum region

    // AMR
    Real amr_r_lmax;
    int amr_lmax;
    Real amr_ratio;
    bool ts_refine;
    int ts_level;
    Real ts_gam_hi, ts_gam_lo; // above ts_gam_hi, treat a cell as upstream, and below ts_gam_lo treat as downstream pw
    Real ts_rmin, ts_rmax; // minimum and maximum radius to refine to the ts_level if the termination shock is between these radiuu
    Real ts_tstart; //turn on termination shock tracking
    bool pw_shock_refine;
    int pw_shock_level;
    Real pw_scal_thresh;



};
static Params P;

// ---- potential for the masked EMF:  E = -grad Phi,  Phi(theta) = -v B0 r_star int_0^theta A ----
constexpr int NPHI_TAB = 8192;
static DvceArray1D<Real> *phi_tab = nullptr;

// scalar potential function calculated from table value
KOKKOS_INLINE_FUNCTION
Real Phi_at(const DvceArray1D<Real> &tab, Real x, Real y, Real z) {
  const Real th = atan2(sqrt(x*x + y*y), z);          // accurate near the axis (unlike acos)
  const Real u  = th*(NPHI_TAB/M_PI);
  int k = static_cast<int>(u);
  k = (k < 0) ? 0 : ((k >= NPHI_TAB) ? NPHI_TAB - 1 : k);
  const Real w = u - k;
  return (1.0 - w)*tab(k) + w*tab(k + 1);
}



// Release the device table before Kokkos::finalize (avoids a deallocation-after-finalize error).
void FreePhiTable(ParameterInput *pin, Mesh *pm) {
  delete phi_tab;          // runs before Kokkos::finalize on a normal finish
  phi_tab = nullptr;
}


// define the "Hubble" velocity profile for the radially outflowing supernova remnant
// vr = v_i (r/t_i)
KOKKOS_INLINE_FUNCTION
void Hubble_velocity(Real x, Real y, Real z, 
                    Real x0, Real y0, Real z0, 
                    Real r_i, Real v_i,
                    Real &vx, Real &vy, Real &vz){

    const Real x_r = x - x0, y_r = y - y0, z_r = z - z0;
    const Real r = sqrt(x_r*x_r+y_r*y_r+z_r*z_r);
    const Real vr = v_i * (r/r_i);

    vx = vr * x_r / r;
    vy = vr * y_r / r;
    vz = vr * z_r / r;

}

// |A_theta| inside the polar cap.  Linear + quadratic or linear + cubic in sin(theta), with the two
// coefficients chosen so that BOTH the value and the slope match sqrt(sin^2+b) at
// theta0 -- a C1 join instead of C0, which cuts the CT residual there ~4x.  Still
// vanishes linearly on the axis, so B_phi ~ r_cyl and J_z stays finite.
// Divides by sin(theta0): only call from the cap branches, which are unreachable
// when theta0 == 0.
KOKKOS_INLINE_FUNCTION
Real A_cap(Real sintheta, Real s2, Real b, Real sin_theta0, Real sin2_theta0, bool cubic) {
  const Real rt = sqrt(sin2_theta0 + b);
  if (cubic){
    const Real a  = (2.0*sin2_theta0 + 3.0*b)/(2.0*sin_theta0*rt);
    const Real c  = -b/(2.0*sin_theta0*sin2_theta0*rt);
    return sintheta*(a + c*s2);
  } else{
    return sintheta*(sin2_theta0 + 2.0*b)/(sin_theta0*rt) - s2*b/(sin2_theta0*rt);
  }
  
}

// C1 join for the pulsar cap of sin^4 theta wind
KOKKOS_INLINE_FUNCTION
Real A_cap_sin4(Real sintheta, Real s2, Real b, Real sin_theta0, Real sin2_theta0, Real sin4_theta0, bool cubic) {
  const Real rt = sqrt(sin4_theta0 + b);
  if (cubic){
    const Real a  = (sin4_theta0 + 3.0*b)/(2.0*sin_theta0*rt);
    const Real c  = (sin4_theta0 - b)/(2.0*sin_theta0*sin2_theta0*rt);
    return sintheta*(a + c*s2);
  } else{
    return sintheta*(2.0*b)/(sin_theta0*rt) + s2*(sin4_theta0-b)/(sin2_theta0*rt);
  }
}


// Function given to me by claude to smooth the striped wind wedge
// verified with desmos that for different values of w this works. Small chi requires the first branch
//large  chi requires the second branch
KOKKOS_INLINE_FUNCTION
Real wedge_factor(Real costheta, Real sintheta, Real chi, Real edge_width) {
    if (sintheta < 1.0e-12) return (costheta >= 0.0) ? 1.0 : -1.0;  // on axis: cot(theta) -> ±inf
    const Real X = costheta/sintheta;                    // cot(theta)
    if (edge_width <= 0.0) {                             // original sharp profile
        if (chi <= 0.0) return (costheta >= 0.0) ? 1.0 : -1.0;
        return (2.0/M_PI)*asin(fmax(-1.0, fmin(1.0, X/tan(chi))));
    }
    const Real w = edge_width;
    const Real s = tan(chi);
    Real sc;
    if (s < 2.0*w) {          // small tilt: atanh form is accurate here, handles chi -> 0
        const Real u = 0.5*X/w, h = 0.5*s/w;
        sc = (h < 1.0e-8) ? tanh(u) : atanh(tanh(u)*tanh(h))/h;
    } else {                  // larger tilt / sharp edges: soft-|z| form, no precision loss
        const Real zp = fabs(X + s), zm = fabs(X - s);
        sc = (zp - zm + 2.0*w*(log1p(exp(-zp/w)) - log1p(exp(-zm/w)))) / (2.0*s);
    }

    if (sc >= 1.0) return 1.0; if (sc <=-1.0) return -1.0;
    return (2.0/M_PI)*asin(fmax(-1.0, fmin(1.0, sc)));
}


// Angular shape of A_theta (dimensionless).  B_phi = B0*r_star*A_theta/r.
KOKKOS_INLINE_FUNCTION
Real A_theta_shape(Real costheta, Real sintheta, Real chi, Real b, Real theta0, Real edge_width, bool sin4, bool cubic) {
    const Real sin_chi     = sin(chi);
    const Real cos_chi     = cos(chi);
    const Real cos_theta0  = cos(theta0);
    const Real sin_theta0  = sin(theta0);
    const Real sin2_theta0 = SQR(sin_theta0);
    const Real sin4_theta0 = SQR(sin2_theta0);
    const Real s2          = fmax(1.0 - costheta*costheta, 0.0);
    

    if (costheta > cos_theta0) {   // north polar cap
        if (sin4) {
            return A_cap_sin4(sintheta, s2, b, sin_theta0, sin2_theta0, sin4_theta0, cubic)*wedge_factor(costheta, sintheta, chi, edge_width);
        } else {
            return A_cap(sintheta, s2, b, sin_theta0, sin2_theta0, cubic)*wedge_factor(costheta, sintheta, chi, edge_width);
        }
        
    } else if (costheta >= -cos_theta0) {             // current-sheet wedge
        if (sin4){
            return wedge_factor(costheta, sintheta, chi, edge_width)*sqrt(SQR(s2) + b);
        } else {
            return wedge_factor(costheta, sintheta, chi, edge_width)*sqrt(s2 + b);
        }
        
    } else {                                           // south polar cap
        if (sin4) {
            return A_cap_sin4(sintheta, s2, b, sin_theta0, sin2_theta0, sin4_theta0, cubic)*wedge_factor(costheta, sintheta, chi, edge_width);
        } else {
            return A_cap(sintheta, s2, b, sin_theta0, sin2_theta0, cubic)*wedge_factor(costheta, sintheta, chi, edge_width);
        }
    }
}

// Build once on the host (fresh start AND restart); needs B0, v_r_wind, chi, b, theta0,
// edge_width, sin4 already set.
void BuildPhiTable() {
  if (phi_tab == nullptr) phi_tab = new DvceArray1D<Real>("phi_tab", NPHI_TAB + 1);
  auto h = Kokkos::create_mirror_view(*phi_tab);

  const int nsub = 16;                                  // Simpson sub-steps per table interval
  const Real dth = M_PI/NPHI_TAB, hs = dth/nsub;
  const Real amp = -P.v_r_wind*P.B0*P.r_star;
  auto A = [&](Real th) {
    return A_theta_shape(cos(th), sin(th), P.chi, P.b, P.theta0, P.edge_width, P.sin4, P.cubic);
  };
  h(0) = 0.0;
  for (int k = 0; k < NPHI_TAB; ++k) {
    Real s = 0.0;
    for (int j = 0; j < nsub; ++j) {
      const Real a0 = k*dth + j*hs;
      s += hs/6.0*(A(a0) + 4.0*A(a0 + 0.5*hs) + A(a0 + hs)); // doing Simpson's rule to integrate A numerically
    }
    h(k + 1) = h(k) + amp*s;
  }
  Kokkos::deep_copy(*phi_tab, h);
}

KOKKOS_INLINE_FUNCTION 
void E_analytic(Real x, Real y, Real z,
           Real x0, Real y0, Real z0, 
           Real chi, Real B0, Real v_r_wind,
           Real r_star, Real r_interior, Real epsilon,
           Real b, Real theta0, Real edge_width, bool sin4, bool cubic,
           Real &Ex, Real &Ey, Real &Ez) {
    const Real x_r = x - x0, y_r = y - y0, z_r = z - z0;

    const Real r_min = epsilon*r_interior;
    const Real r = sqrt(fmax(x_r*x_r+y_r*y_r+z_r*z_r, r_min*r_min));



    const Real costheta = fmax(-1.0, fmin(1.0, z_r/r));
    const Real sintheta = sqrt(fmax(1.0-costheta*costheta, 0.0));
    
    const Real r_cyl = sqrt(fmax(x_r*x_r+y_r*y_r, r_min*r_min));
    // Now let me define the polar shape g(theta)
    // first define some helper variables



    const Real g = 1.0;

    Real A_theta = A_theta_shape(costheta, sintheta, chi, b, theta0, edge_width, sin4, cubic);

    Ex = A_theta*costheta*x_r/r_cyl*g*B0*r_star/r*v_r_wind;
    Ey = A_theta*costheta*y_r/r_cyl*g*B0*r_star/r*v_r_wind;
    Ez = -A_theta*sintheta*g*B0*r_star/r*v_r_wind;

    }

KOKKOS_INLINE_FUNCTION
Real f_b(Real v_r, Real B_theta){
    return v_r*B_theta*B_theta;
}

// this is the total sin^2theta momentum flux
KOKKOS_INLINE_FUNCTION
Real f_tot_func(Real x, Real y, Real z,
           Real x0, Real y0, Real z0, 
           Real sigma, Real B0, Real v_r,
           Real r_star, Real r_interior, Real epsilon, Real b, bool sin4){
        const Real x_r = x - x0, y_r = y - y0, z_r = z - z0;

        const Real r_min = epsilon*r_interior;
        const Real r = sqrt(fmax(x_r*x_r+y_r*y_r+z_r*z_r, r_min*r_min));



        const Real costheta = fmax(-1.0, fmin(1.0, z_r/r));
        const Real sintheta = sqrt(fmax(1.0-costheta*costheta, 0.0));
        const Real sin2theta = fmax(1.0-costheta*costheta, 0.0);
        const Real f_b_0 = f_b(v_r, B0);
        
        const Real g = 1.0;
        
        Real flux;
        if (sin4){
            flux = (1.0+sigma)/sigma*f_b_0*(SQR(sin2theta)+b)*SQR(r_star/r)*g*g;
        } else {
            flux = (1.0+sigma)/sigma*f_b_0*(sin2theta+b)*SQR(r_star/r)*g*g;
        }
        

        return flux;
    }


KOKKOS_INLINE_FUNCTION
Real f_k(Real x, Real y, Real z,
           Real x0, Real y0, Real z0, 
           Real B_theta,
           Real sigma, Real B0, Real v_r,
           Real r_star, Real r_interior, Real epsilon, Real b, bool sin4){
            
           const Real f_tot_num = f_tot_func(x, y, z, x0, y0, z0, sigma, B0, v_r, r_star, r_interior, epsilon, b, sin4);
           const Real f_b_num = f_b(v_r, B_theta);

           return f_tot_num - f_b_num;
           }


KOKKOS_INLINE_FUNCTION
Real f_k_analytic(Real x, Real y, Real z,
           Real x0, Real y0, Real z0, 
           Real B_theta, 
           Real sigma, Real B0, Real v_r,
           Real r_star, Real r_interior, Real epsilon, 
           Real b, Real chi, Real theta0, Real edge_width, bool sin4, bool cubic) {

            const Real x_r = x - x0, y_r = y - y0, z_r = z - z0;

            const Real r_min = epsilon*r_interior;
            const Real r = sqrt(fmax(x_r*x_r+y_r*y_r+z_r*z_r, r_min*r_min));



            const Real costheta = fmax(-1.0, fmin(1.0, z_r/r));
            const Real sintheta = sqrt(fmax(1.0-costheta*costheta, 0.0));

            const Real A_th = A_theta_shape(costheta, sintheta, chi, b, theta0, edge_width, sin4, cubic);

            const Real f_b_num = f_b(v_r, B0);

            const Real f_tot_num = f_tot_func(x, y, z, x0, y0, z0, sigma, B0, v_r, r_star, r_interior, epsilon, b, sin4);

            return f_tot_num - f_b_num*SQR(r_star/r)*SQR(A_th);


           }

KOKKOS_INLINE_FUNCTION
Real fermi_R(Real r, Real r_vac, Real vac_smooth) {
  return fmin(r, r_vac) - vac_smooth*log1p(exp(-fabs(r - r_vac)/vac_smooth));
}


KOKKOS_INLINE_FUNCTION
void A_vec_toroidal(Real x, Real y, Real z,
           Real x0, Real y0, Real z0, 
           Real chi, Real B0,  Real r_star, Real r_interior, Real epsilon, 
           Real b, Real theta0, Real edge_width, Real r_vac, Real vac_smooth, bool sin4, bool cubic,
           Real &Ax, Real &Ay, Real &Az){
    const Real x_r = x - x0, y_r = y - y0, z_r = z - z0;

    const Real r_min = epsilon*r_interior;
    const Real r = sqrt(fmax(x_r*x_r+y_r*y_r+z_r*z_r, r_min*r_min));



    const Real costheta = fmax(-1.0, fmin(1.0, z_r/r));
    const Real sintheta = sqrt(fmax(1.0-costheta*costheta, 0.0));
    


    const Real r_cyl = sqrt(fmax(x_r*x_r+y_r*y_r, r_min*r_min));
    // Now let me define the polar shape g(theta)
    // first define some helper variables

    

    const Real g=1.0;

    Real A_theta = A_theta_shape(costheta, sintheta, chi, b, theta0, edge_width, sin4, cubic);


    Ax = A_theta*costheta*x_r/r_cyl*g*B0*r_star*fermi_R(r, r_vac, vac_smooth)/r;
    Ay = A_theta*costheta*y_r/r_cyl*g*B0*r_star*fermi_R(r, r_vac, vac_smooth)/r;
    Az = -A_theta*sintheta*g*B0*r_star*fermi_R(r, r_vac, vac_smooth)/r;
    }

// Discrete face-centered curl (uniform Cartesian)
KOKKOS_INLINE_FUNCTION
Real Bx_from_A(Real Az_yP, Real Az_yM, Real Ay_zP, Real Ay_zM, Real dy, Real dz) {
  return (Az_yP - Az_yM)/dy - (Ay_zP - Ay_zM)/dz;
}
KOKKOS_INLINE_FUNCTION
Real By_from_A(Real Ax_zP, Real Ax_zM, Real Az_xP, Real Az_xM, Real dz, Real dx) {
  return (Ax_zP - Ax_zM)/dz - (Az_xP - Az_xM)/dx;
}
KOKKOS_INLINE_FUNCTION
Real Bz_from_A(Real Ay_xP, Real Ay_xM, Real Ax_yP, Real Ax_yM, Real dx, Real dy) {
  return (Ay_xP - Ay_xM)/dx - (Ax_yP - Ax_yM)/dy;
}

void Source(Mesh *pm, const Real dt) {
  auto *pack = pm->pmb_pack;
  if (!pack || !pack->pmhd) return;

  auto &w        = pack->pmhd->w0;
  auto &u        = pack->pmhd->u0;
  auto &size_src = pack->pmb->mb_size;
  auto &bf   = pack->pmhd->b0;
  auto &bcc0 = pack->pmhd->bcc0;
  auto &size = pack->pmb->mb_size; 

  const auto &ind = pm->mb_indcs;
  const int is=ind.is, ie=ind.ie, js=ind.js, je=ind.je, ks=ind.ks, ke=ind.ke;
  const int nx1=ind.nx1, nx2=ind.nx2, nx3=ind.nx3;

  // Capture all params as device scalars
  const Real x0        = P.x0, y0 = P.y0, z0 = P.z0;

  const Real r_star     = P.r_star;
  const Real r_blend    = P.r_blend;
  const Real r_interior = P.r_interior;
  const Real chi        = P.chi;
  const Real epsilon = P.epsilon;
  const Real rho0       = P.rho0;
  const Real p0         = P.p0;
  const Real edge_width = P.edge_width;

  const Real b     = P.b;
  const Real theta0     = P.theta0;
  const Real B0 = P.B0;
  const Real sigma0 = P.sigma0;
  const Real beta0 = P.beta0;
  const Real gamma_ad = pack->pmhd->peos->eos_data.gamma;
  const Real e_0 = p0 / (gamma_ad - 1.0);

  const Real sigma_max = P.sigma_max;
  const Real beta_min = P.beta_min;
  const Real dfloor_original = P.dfloor;
  const Real pfloor_original = P.pfloor;
  const Real v_r_wind = pw::P.v_r_wind;
  const Real gamma_wind = pw::P.gamma_wind;
  const bool cold_sheet = pw::P.cold_sheet;
  const bool sin4 = pw::P.sin4;
  const bool cubic = pw::P.cubic;

  const int nscalars = P.nscalars;
  const Real gamma_max = P.gamma_max;
  const bool reset_b = P.reset_b;
  const bool blend_b = P.blend_b;

  const Real r_vac = pw::P.r_vac;
  const Real vac_smooth = pw::P.vac_smooth;

  if (reset_b){

  par_for("pgen_b_x1", DevExeSpace(), 0,(pack->nmb_thispack-1), ks,ke, js,je, is,(ie+1),
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int ifc) {
            const auto sz = size.d_view(m);
            const auto dx1 = (sz.x1max-sz.x1min)/nx1;
            const auto dx2 = (sz.x2max-sz.x2min)/nx2;
            const auto dx3 = (sz.x3max-sz.x3min)/nx3;

            const Real xf = sz.x1min + (ifc - is)*dx1; // x faces
            const Real yc = sz.x2min + ((j - js) +0.5)*dx2; // y centers
            const Real zc = sz.x3min + ((k - ks) +0.5)*dx3; // z centers

            Real dx = xf - x0, dy = yc - y0, dz = zc -z0;

            Real r = sqrt(dx*dx + dy*dy + dz*dz);

            Real r_blend_b;
            if (blend_b) {
                r_blend_b = r_blend;
            } else {
                r_blend_b = r_star;
            }
            if(r < r_blend_b){ 
                Real Ax, Ay, Az, Ay_zP, Ay_zM, Az_yP, Az_yM;

                pw::A_vec_toroidal(xf, yc + 0.5*dx2, zc, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Az_yP = Az;
                pw::A_vec_toroidal(xf, yc - 0.5*dx2, zc, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Az_yM = Az;
                pw::A_vec_toroidal(xf, yc, zc + 0.5*dx3, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ay_zP = Ay;
                pw::A_vec_toroidal(xf, yc, zc - 0.5*dx3, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ay_zM = Ay;
                
                Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
                Real blend_smooth = blend*blend*(3.0-2.0*blend);
                bf.x1f(m, k, j, ifc) = blend_smooth*pw::Bx_from_A(Az_yP, Az_yM, Ay_zP, Ay_zM, dx2, dx3)+(1.0-blend_smooth)*bf.x1f(m, k, j, ifc);
            }   
   

    });

        // now y 
    par_for("pgen_b_x2", DevExeSpace(), 0,(pack->nmb_thispack-1), ks,ke, js,(je+1), is,ie,
    KOKKOS_LAMBDA(const int m, const int k, const int jfc, const int i) {
            const auto sz = size.d_view(m);
            const auto dx1 = (sz.x1max-sz.x1min)/nx1;
            const auto dx2 = (sz.x2max-sz.x2min)/nx2;
            const auto dx3 = (sz.x3max-sz.x3min)/nx3;

            const Real xc = sz.x1min + ((i - is) +0.5)*dx1; // x centers
            const Real yf = sz.x2min + (jfc - js)*dx2; // y centers
            const Real zc = sz.x3min + ((k - ks) +0.5)*dx3; // z centers

            Real dx = xc - x0, dy = yf - y0, dz = zc -z0;

            Real r = sqrt(dx*dx + dy*dy + dz*dz);

            Real r_blend_b;
            if (blend_b) {
                r_blend_b = r_blend;
            } else {
                r_blend_b = r_star;
            }

            if (r < r_blend_b){
                Real Ax, Ay, Az, Ax_zP, Ax_zM, Az_xP, Az_xM;

                pw::A_vec_toroidal(xc + 0.5*dx1, yf, zc, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Az_xP = Az;
                pw::A_vec_toroidal(xc - 0.5*dx1, yf, zc, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Az_xM = Az;
                pw::A_vec_toroidal(xc, yf, zc + 0.5*dx3, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ax_zP = Ax;
                pw::A_vec_toroidal(xc, yf, zc - 0.5*dx3, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ax_zM = Ax;

                Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
                Real blend_smooth = blend*blend*(3.0-2.0*blend);
                bf.x2f(m, k, jfc, i) = blend_smooth*pw::By_from_A(Ax_zP, Ax_zM, Az_xP, Az_xM, dx3, dx1)+(1.0-blend_smooth)*bf.x2f(m, k, jfc, i);
            }       
        

    });

    // now z 
    par_for("pgen_b_x3", DevExeSpace(), 0,(pack->nmb_thispack-1), ks,(ke+1), js,je, is,ie,
        KOKKOS_LAMBDA(const int m, const int kfc, const int j, const int i) {
            const auto sz = size.d_view(m);
            const auto dx1 = (sz.x1max-sz.x1min)/nx1;
            const auto dx2 = (sz.x2max-sz.x2min)/nx2;
            const auto dx3 = (sz.x3max-sz.x3min)/nx3;

            const Real xc = sz.x1min + ((i - is) +0.5)*dx1; // x centers
            const Real yc = sz.x2min + ((j - js) +0.5)*dx2; // y centers
            const Real zf = sz.x3min + ((kfc - ks))*dx3; // z centers

            Real dx = xc - x0, dy = yc - y0, dz = zf -z0;

            Real r = sqrt(dx*dx + dy*dy + dz*dz);

            Real r_blend_b;
            if (blend_b) {
                r_blend_b = r_blend;
            } else {
                r_blend_b = r_star;
            }

            if (r<r_blend_b){
                Real Ax, Ay, Az, Ax_yP, Ax_yM, Ay_xP, Ay_xM;

                pw::A_vec_toroidal(xc + 0.5*dx1, yc, zf, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ay_xP = Ay;
                pw::A_vec_toroidal(xc - 0.5*dx1, yc, zf, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ay_xM = Ay;
                pw::A_vec_toroidal(xc, yc + 0.5*dx2, zf , x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ax_yP = Ax;
                pw::A_vec_toroidal(xc, yc - 0.5*dx2, zf , x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ax_yM = Ax;

                Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
                Real blend_smooth = blend*blend*(3.0-2.0*blend);
                bf.x3f(m, kfc, j, i)  = blend_smooth*pw::Bz_from_A(Ay_xP, Ay_xM, Ax_yP, Ax_yM, dx1, dx2)+(1.0-blend_smooth)*bf.x3f(m, kfc, j, i);
            } 
            
     

        });
        par_for("reset_flds", DevExeSpace(),
                0, pack->nmb_thispack-1, ks,ke, js,je, is,ie,
            KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
            // cell-centered B from the just-reset face fields
            const auto sz = size.d_view(m);
            Real xc = CellCenterX(i - is, nx1, sz.x1min, sz.x1max);
            Real yc = CellCenterX(j - js, nx2, sz.x2min, sz.x2max);
            Real zc = CellCenterX(k - ks, nx3, sz.x3min, sz.x3max);

            Real dx = xc - x0, dy = yc - y0, dz = zc - z0;
            Real r = sqrt(dx*dx + dy*dy + dz*dz);
            if (r > r_blend) return;  
            Real bx = 0.5*(bf.x1f(m,k,j,i) + bf.x1f(m,k,j,i+1));
            Real by = 0.5*(bf.x2f(m,k,j,i) + bf.x2f(m,k,j+1,i));
            Real bz = 0.5*(bf.x3f(m,k,j,i) + bf.x3f(m,k+1,j,i));
            bcc0(m,IBX,k,j,i) = bx;
            bcc0(m,IBY,k,j,i) = by;
            bcc0(m,IBZ,k,j,i) = bz;
        });

  }
  par_for("reset_src", DevExeSpace(),
          0, pack->nmb_thispack-1, ks,ke, js,je, is,ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
            const auto sz = size.d_view(m);
            Real xc = CellCenterX(i - is, nx1, sz.x1min, sz.x1max);
            Real yc = CellCenterX(j - js, nx2, sz.x2min, sz.x2max);
            Real zc = CellCenterX(k - ks, nx3, sz.x3min, sz.x3max);

            Real dx = xc - x0, dy = yc - y0, dz = zc -z0;

            Real rmin = epsilon*r_interior;
            Real r = sqrt(fmax(dx*dx + dy*dy + dz*dz, rmin*rmin));
            const Real costheta = fmax(-1.0, fmin(1.0, dz/r));
            const Real sin2_theta = fmax(1.0-costheta*costheta, 0.0);
            const Real sintheta = sqrt(sin2_theta);
            // assign SNR properties
            if (r > r_blend) return;
            // assign the floor based on the sigma floor, not on the actual density floor
            // B0 is normalized by the chosen surface density rho_surf and sigma0 
            Real B_sqr_loc = bcc0(m,IBX,k,j,i)*bcc0(m,IBX,k,j,i)+bcc0(m,IBY,k,j,i)*bcc0(m,IBY,k,j,i)+bcc0(m,IBZ,k,j,i)*bcc0(m,IBZ,k,j,i);
            Real B_loc = sqrt(B_sqr_loc);
            Real B_sqr = B_sqr_loc;
            Real dfloor = fmax(dfloor_original, B_sqr/(sigma_max*gamma_wind*gamma_wind));
            Real pfloor = fmax(pfloor_original, B_sqr/(2*gamma_wind*gamma_wind)*beta_min);


            Real f_k = pw::f_k_analytic(xc, yc, zc, x0, y0, z0, B_loc, sigma0, B0, v_r_wind, r_star, r_interior, epsilon, b, chi, theta0, edge_width, sin4, cubic);
            Real gamma_wind_set = gamma_wind;

            Real h =1.0;
            Real B_sqr_env;
            if (sin4){
                B_sqr_env = SQR(B0*r_star*h/r)*(SQR(sin2_theta)+b);
            } else {
                B_sqr_env = SQR(B0*r_star*h/r)*(sin2_theta+b);
            }
   
            Real gam2      = gamma_wind_set*gamma_wind_set;
            Real b2_env    = B_sqr_env/gam2;                      // comoving
            Real b2_loc    = B_sqr_loc/gam2;

            Real p_set;
            if (cold_sheet){
                p_set = fmax(pfloor, 0.5*beta0*b2_env);
            } else {
                p_set = fmax(pfloor, 0.5*(b2_env - b2_loc) + 0.5*beta0*b2_env);
            }

            Real d_set = fmax(dfloor, f_k/(gamma_wind_set*gamma_wind_set*v_r_wind));



            Real dens = d_set;
            Real pgas = p_set;
            Real egas = pgas/(gamma_ad-1.0);


                
            Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
            Real blend_smooth = blend*blend*(3.0-2.0*blend);
            w(m,IDN,k,j,i) = dens*blend_smooth+w(m,IDN,k,j,i)*(1.0-blend_smooth);
            w(m,IVX,k,j,i) = v_r_wind*gamma_wind_set*dx/r*blend_smooth + w(m,IVX,k,j,i)*(1.0-blend_smooth);
            w(m,IVY,k,j,i) = v_r_wind*gamma_wind_set*dy/r*blend_smooth + w(m,IVY,k,j,i)*(1.0-blend_smooth);
            w(m,IVZ,k,j,i) = v_r_wind*gamma_wind_set*dz/r*blend_smooth + w(m,IVZ,k,j,i)*(1.0-blend_smooth);
            w(m,IEN,k,j,i) = egas*blend_smooth + w(m,IEN,k,j,i)*(1.0-blend_smooth);
            if (nscalars > 0) {
                w(m,IYF,k,j,i) = 1.0*blend_smooth + w(m,IYF,k,j,i)*(1.0-blend_smooth);
            }

            
            
  }); 
  

        // ---- Reset cell-centered B and conserved vars, INSIDE THE STAR ONLY ----
        // Must run after the three face-field loops.  Cannot use the array-wide
        // PrimToCons(): u0 already carries this stage's flux divergence (see the note
        // on MHD::MHDSrcTerms), so an ungated call would discard the update over the
        // whole block and freeze the fluid everywhere.
        par_for("monopole_reset_cons", DevExeSpace(),
                0, pack->nmb_thispack-1, ks,ke, js,je, is,ie,
            KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
            const auto sz = size.d_view(m);
            Real xc = CellCenterX(i - is, nx1, sz.x1min, sz.x1max);
            Real yc = CellCenterX(j - js, nx2, sz.x2min, sz.x2max);
            Real zc = CellCenterX(k - ks, nx3, sz.x3min, sz.x3max);

            Real dx = xc - x0, dy = yc - y0, dz = zc - z0;
            Real r = sqrt(dx*dx + dy*dy + dz*dz);
            if (r > r_blend) return;          // leave the exterior entirely to the solver

            

            // read back the primitives the fluid loop just pinned, so there is a single
            // source of truth for the interior state
            MHDPrim1D w_cell;
            w_cell.d  = w(m,IDN,k,j,i);
            w_cell.vx = w(m,IVX,k,j,i);
            w_cell.vy = w(m,IVY,k,j,i);
            w_cell.vz = w(m,IVZ,k,j,i);
            w_cell.e  = w(m,IEN,k,j,i);
            w_cell.bx = bcc0(m,IBX,k,j,i);
            w_cell.by = bcc0(m,IBY,k,j,i);
            w_cell.bz = bcc0(m,IBZ,k,j,i);

            HydCons1D u_cell;
            SingleP2C_IdealSRMHD(w_cell, gamma_ad, u_cell);

            u(m,IDN,k,j,i) = u_cell.d;
            u(m,IM1,k,j,i) = u_cell.mx;
            u(m,IM2,k,j,i) = u_cell.my;
            u(m,IM3,k,j,i) = u_cell.mz;
            u(m,IEN,k,j,i) = u_cell.e;   // SR: E - D, handled inside SingleP2C
            if (nscalars > 0) {
                u(m,IYF,k,j,i) = u_cell.d * w(m,IYF,k,j,i);
            }
        });

  
    }

void EfieldMask(Mesh *pm){
        auto *pack = pm->pmb_pack;
        if (!pack || !pack->pmhd) return;

        const auto &ind = pm->mb_indcs;
        const int is=ind.is, ie=ind.ie, js=ind.js, je=ind.je, ks=ind.ks, ke=ind.ke;
        const int nx1=ind.nx1, nx2=ind.nx2, nx3=ind.nx3;

        auto &size = pack->pmb->mb_size;
        auto e1 = pack->pmhd->efld.x1e;
        auto e2 = pack->pmhd->efld.x2e;
        auto e3 = pack->pmhd->efld.x3e;
        auto &b0 = pack->pmhd->b0;

        const Real x0=P.x0, y0=P.y0, z0=P.z0, r_star=P.r_star;

        const Real r_blend    = P.r_blend;



        
        const Real r_interior = P.r_interior;
        const Real chi        = P.chi;
        const Real epsilon = P.epsilon;
        const Real rho0       = P.rho0;
        const Real p0         = P.p0;

        const Real b = pw::P.b;
        const Real theta0     = P.theta0;
        const Real edge_width = P.edge_width;
        const Real B0 = P.B0;
        const Real sigma0 = P.sigma0;
        const Real beta0 = P.beta0;
        const Real gamma_ad = pack->pmhd->peos->eos_data.gamma;
        const Real e_0 = p0 / (gamma_ad - 1.0);

        const Real sigma_max = P.sigma_max;
        const Real beta_min = P.beta_min;
        const Real dfloor_original = P.dfloor;
        const Real pfloor_original = P.pfloor;
        const Real v_r_wind = pw::P.v_r_wind;
        const Real gamma_wind = pw::P.gamma_wind;
        const bool sin4 = pw::P.sin4;
        const bool cubic = pw::P.cubic;
        //if (Om_t == 0.0) return;
        par_for("emf_e1", DevExeSpace(), 0,pack->nmb_thispack-1, ks,ke+1, js,je+1, is,ie,
            KOKKOS_LAMBDA(int m, int k, int j, int i) {
                const auto sz = size.d_view(m);
                const Real dx = CellCenterX(i-is, nx1, sz.x1min, sz.x1max) - x0;
                const Real dy = LeftEdgeX  (j-js, nx2, sz.x2min, sz.x2max) - y0;
                const Real dz = LeftEdgeX  (k-ks, nx3, sz.x3min, sz.x3max) - z0;
                const Real r = sqrt(dx*dx + dy*dy + dz*dz); 
                if (r > r_blend) return;
                Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
                Real blend_smooth = blend*blend*(3.0-2.0*blend);
                //const Real bz = 0.5*(b0.x3f(m,k,j-1,i) + b0.x3f(m,k,j,i));
                Real E1, E2, E3;
                E_analytic(dx, dy, dz, 0.0, 0.0, 0.0, chi, B0, v_r_wind, r_star, r_interior, epsilon, b, theta0, edge_width, sin4, cubic, E1, E2, E3);
                e1(m,k,j,i) = E1*blend_smooth+(1.0-blend_smooth)*e1(m,k,j,i);
        });

        par_for("emf_e2", DevExeSpace(), 0,pack->nmb_thispack-1, ks,ke+1, js,je, is,ie+1,
            KOKKOS_LAMBDA(int m, int k, int j, int i) {
                const auto sz = size.d_view(m);
                const Real dx = LeftEdgeX(i-is, nx1, sz.x1min, sz.x1max) - x0;
                const Real dy = CellCenterX(j-js, nx2, sz.x2min, sz.x2max) - y0;
                const Real dz = LeftEdgeX  (k-ks, nx3, sz.x3min, sz.x3max) - z0;
                const Real r = sqrt(dx*dx + dy*dy + dz*dz); 
                if (r > r_blend) return;
                Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
                Real blend_smooth = blend*blend*(3.0-2.0*blend);
                Real E1, E2, E3;
                E_analytic(dx, dy, dz, 0.0, 0.0, 0.0, chi, B0, v_r_wind, r_star, r_interior, epsilon, b, theta0, edge_width, sin4, cubic, E1, E2, E3);
                e2(m,k,j,i) = E2*blend_smooth+(1.0-blend_smooth)*e2(m,k,j,i);
        });

        par_for("emf_e3", DevExeSpace(), 0,pack->nmb_thispack-1, ks,ke, js,je+1, is,ie+1,
            KOKKOS_LAMBDA(int m, int k, int j, int i) {
                const auto sz = size.d_view(m);
                const Real dx = LeftEdgeX (i-is, nx1, sz.x1min, sz.x1max) - x0;
                const Real dy = LeftEdgeX  (j-js, nx2, sz.x2min, sz.x2max) - y0;
                const Real dz = CellCenterX(k-ks, nx3, sz.x3min, sz.x3max) - z0;
                const Real r = sqrt(dx*dx + dy*dy + dz*dz); 
                if (r > r_blend) return;
                Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
                Real blend_smooth = blend*blend*(3.0-2.0*blend);
                Real E1, E2, E3;
                E_analytic(dx, dy, dz, 0.0, 0.0, 0.0, chi, B0, v_r_wind, r_star, r_interior, epsilon, b, theta0, edge_width, sin4, cubic, E1, E2, E3);
                e3(m,k,j,i) = E3*blend_smooth+(1.0-blend_smooth)*e3(m,k,j,i);
        });

    }

    void EfieldMask_Potential(Mesh *pm){
        auto *pack = pm->pmb_pack;
        if (!pack || !pack->pmhd) return;

        const auto &ind = pm->mb_indcs;
        const int is=ind.is, ie=ind.ie, js=ind.js, je=ind.je, ks=ind.ks, ke=ind.ke;
        const int nx1=ind.nx1, nx2=ind.nx2, nx3=ind.nx3;

        auto &size = pack->pmb->mb_size;
        auto e1 = pack->pmhd->efld.x1e;
        auto e2 = pack->pmhd->efld.x2e;
        auto e3 = pack->pmhd->efld.x3e;
        auto &b0 = pack->pmhd->b0;

        const Real x0=P.x0, y0=P.y0, z0=P.z0, r_star=P.r_star;

        const Real r_blend    = P.r_blend;



        
        const Real r_interior = P.r_interior;
        const Real chi        = P.chi;
        const Real epsilon = P.epsilon;
        const Real rho0       = P.rho0;
        const Real p0         = P.p0;

        const Real b = pw::P.b;
        const Real theta0     = P.theta0;
        const Real edge_width = P.edge_width;
        const Real B0 = P.B0;
        const Real sigma0 = P.sigma0;
        const Real beta0 = P.beta0;
        const Real gamma_ad = pack->pmhd->peos->eos_data.gamma;
        const Real e_0 = p0 / (gamma_ad - 1.0);

        const Real sigma_max = P.sigma_max;
        const Real beta_min = P.beta_min;
        const Real dfloor_original = P.dfloor;
        const Real pfloor_original = P.pfloor;
        const Real v_r_wind = pw::P.v_r_wind;
        const Real gamma_wind = pw::P.gamma_wind;
        const bool sin4 = pw::P.sin4;
        const bool cubic = pw::P.cubic;
        auto tab = *pw::phi_tab;
        //if (Om_t == 0.0) return;

        par_for("emf_e1", DevExeSpace(), 0,pack->nmb_thispack-1, ks,ke+1, js,je+1, is,ie,
            KOKKOS_LAMBDA(int m, int k, int j, int i) {
                const auto sz = size.d_view(m);
                const Real dx = CellCenterX(i-is, nx1, sz.x1min, sz.x1max) - x0;
                const Real dy = LeftEdgeX  (j-js, nx2, sz.x2min, sz.x2max) - y0;
                const Real dz = LeftEdgeX  (k-ks, nx3, sz.x3min, sz.x3max) - z0;
                const Real r = sqrt(dx*dx + dy*dy + dz*dz); 
                if (r > r_blend) return;
                Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
                Real blend_smooth = blend*blend*(3.0-2.0*blend);
                //const Real bz = 0.5*(b0.x3f(m,k,j-1,i) + b0.x3f(m,k,j,i));
                //Real E1, E2, E3;
                const Real h1 = (sz.x1max - sz.x1min)/nx1;
                const Real E1 = -(pw::Phi_at(tab, dx + 0.5*h1, dy, dz) - pw::Phi_at(tab, dx - 0.5*h1, dy, dz))/h1;
                //E_analytic(dx, dy, dz, 0.0, 0.0, 0.0, chi, B0, v_r_wind, r_star, r_interior, epsilon, b, theta0, edge_width, sin4, cubic, E1, E2, E3);
                e1(m,k,j,i) = E1*blend_smooth+(1.0-blend_smooth)*e1(m,k,j,i);
                
        });

        par_for("emf_e2", DevExeSpace(), 0,pack->nmb_thispack-1, ks,ke+1, js,je, is,ie+1,
            KOKKOS_LAMBDA(int m, int k, int j, int i) {
                const auto sz = size.d_view(m);
                const Real dx = LeftEdgeX(i-is, nx1, sz.x1min, sz.x1max) - x0;
                const Real dy = CellCenterX(j-js, nx2, sz.x2min, sz.x2max) - y0;
                const Real dz = LeftEdgeX  (k-ks, nx3, sz.x3min, sz.x3max) - z0;
                const Real r = sqrt(dx*dx + dy*dy + dz*dz); 
                if (r > r_blend) return;
                Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
                Real blend_smooth = blend*blend*(3.0-2.0*blend);
                //Real E1, E2, E3;
                const Real h2 = (sz.x2max - sz.x2min)/nx2;
                const Real E2 = -(pw::Phi_at(tab, dx , dy+ 0.5*h2, dz) - pw::Phi_at(tab, dx, dy  - 0.5*h2, dz))/h2;
                //E_analytic(dx, dy, dz, 0.0, 0.0, 0.0, chi, B0, v_r_wind, r_star, r_interior, epsilon, b, theta0, edge_width, sin4, cubic, E1, E2, E3);
                e2(m,k,j,i) = E2*blend_smooth+(1.0-blend_smooth)*e2(m,k,j,i);
        });

        par_for("emf_e3", DevExeSpace(), 0,pack->nmb_thispack-1, ks,ke, js,je+1, is,ie+1,
            KOKKOS_LAMBDA(int m, int k, int j, int i) {
                const auto sz = size.d_view(m);
                const Real dx = LeftEdgeX (i-is, nx1, sz.x1min, sz.x1max) - x0;
                const Real dy = LeftEdgeX  (j-js, nx2, sz.x2min, sz.x2max) - y0;
                const Real dz = CellCenterX(k-ks, nx3, sz.x3min, sz.x3max) - z0;
                const Real r = sqrt(dx*dx + dy*dy + dz*dz); 
                if (r > r_blend) return;
                Real blend = (r_blend - r_star > 0.0) ? fmin((r_blend-r)/(r_blend-r_star),1.0) : 1.0;
                Real blend_smooth = blend*blend*(3.0-2.0*blend);
                //Real E1, E2, E3;
                const Real h3 = (sz.x3max - sz.x3min)/nx3;
                const Real E3 = -(pw::Phi_at(tab, dx , dy, dz+ 0.5*h3) - pw::Phi_at(tab, dx, dy  , dz- 0.5*h3))/h3;
                //E_analytic(dx, dy, dz, 0.0, 0.0, 0.0, chi, B0, v_r_wind, r_star, r_interior, epsilon, b, theta0, edge_width, sin4, cubic, E1, E2, E3);
                e3(m,k,j,i) = E3*blend_smooth+(1.0-blend_smooth)*e3(m,k,j,i);
        });

    }


    // Clamp passive scalars to [0,1] and keep cons consistent with D.
    // Runs right after ConToPrim (via EnforceReset), so equivalent to clamping in the EOS.
    void ClampScalars(Mesh *pm) {
        auto *pack = pm->pmb_pack;
        if (!pack || !pack->pmhd) return;
        const int nmhd  = pack->pmhd->nmhd;
        const int nscal = pack->pmhd->nscalars;
        if (nscal == 0) return;

        auto &w = pack->pmhd->w0;
        auto &u = pack->pmhd->u0;
        auto &indcs = pm->mb_indcs;
        const int n1m1 = indcs.nx1 + 2*indcs.ng - 1;
        const int n2m1 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng - 1) : 0;
        const int n3m1 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng - 1) : 0;

        par_for("clamp_scalars", DevExeSpace(), 0, pack->nmb_thispack-1,
                0, n3m1, 0, n2m1, 0, n1m1,
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
            for (int n = nmhd; n < nmhd + nscal; ++n) {
                Real s = w(m,n,k,j,i);
                s = (s == s) ? fmin(fmax(s, 0.0), 1.0) : 0.0;  // NaN -> 0
                w(m,n,k,j,i) = s;
                u(m,n,k,j,i) = u(m,IDN,k,j,i)*s;
            }
        });
    }

void ResetMask(Mesh *pm, const Real dt){
    Source(pm, dt);
    ClampScalars(pm);
}

// refinement condition
void RefinementCondition(MeshBlockPack* pmbp) {
    auto &refine_flag = pmbp->pmesh->pmr->refine_flag;
    int nmb           = pmbp->nmb_thispack;
    auto &indcs       = pmbp->pmesh->mb_indcs;
    int &is = indcs.is, nx1 = indcs.nx1;
    int &js = indcs.js, nx2 = indcs.nx2;
    int &ks = indcs.ks, nx3 = indcs.nx3;
    int ng = indcs.ng;
    // loop over interior + ghost zones: ghosts give a ~4-cell margin, so a block is
    // tagged slightly before the shock actually enters it
    const int n1 = nx1 + 2*ng, n2 = nx2 + 2*ng, n3 = nx3 + 2*ng;
    const int nji = n2*n1, nkji = n3*nji;
    int mbs       = pmbp->pmesh->gids_eachrank[global_variable::my_rank];
    auto &w0     = pmbp->pmhd->w0;
    auto &size = pmbp->pmb->mb_size;
    auto &mblev   = pmbp->pmb->mb_lev;
    const Real x0=P.x0, y0=P.y0, z0=P.z0, 
    const int  root   = pmbp->pmesh->root_level;
    const Real amr_r_lmax = P.amr_r_lmax;
    const int amr_lmax = P.amr_lmax;
    const Real ratio = P.amr_ratio;

    const bool ts_on = P.ts_refine && ( pmbp->pmesh->time>=P.ts_tstart);
    const int ts_level = P.ts_level;
    const Real u2_hi = SQR(P.ts_gam_hi) -1.0; // sqr of 4 velocity
    const Real u2_lo = SQR(P.ts_gam_lo) -1.0;
    const Real ts_rmax = P.ts_rmax;
    const Real ts_rmin = P.ts_rmin;
    const bool pw_shock_refine = P.pw_shock_refine;
    const int pw_shock_level = P.pw_shock_level;
    const Real pw_scal_thresh = P.pw_scal_thresh;

    par_for_outer("farzone_ref", DevExeSpace(), 0, 0, 0, (nmb-1),
    KOKKOS_LAMBDA(TeamMember_t tmember, const int m) {
        const auto sz = size.d_view(m);
        // distance from the pulsar to the nearest point of this block (point-to-AABB):
        const Real dx = fmax(fmax(x0 - sz.x1max, sz.x1min - x0), 0.0);
        const Real dy = fmax(fmax(y0 - sz.x2max, sz.x2min - y0), 0.0);
        const Real dz = fmax(fmax(z0 - sz.x3max, sz.x3min - z0), 0.0);
        const Real dmin = sqrt(dx*dx + dy*dy + dz*dz);
        // distance from pulsar to the farthest point of this bloack
        const Real dx_f = fmax(fabs(sz.x1min - x0), fabs(x0 - sz.x1max));
        const Real dy_f = fmax(fabs(sz.x2min - y0), fabs(y0 - sz.x2max));
        const Real dz_f = fmax(fabs(sz.x3min - z0), fabs(z0 - sz.x3max));
        const Real dmax = sqrt(dx_f*dx_f + dy_f*dy_f + dz_f*dz_f);


        // first do spherical ladder
        int tgt = 0;
        Real r_l = amr_r_lmax;
        for (int l = amr_lmax; l>=1; --l){
            if (dmin < r_l){ tgt = l; break;}
            r_l *= ratio;
                
        }

        // next to shocked pulsar wind
        if (pw_shock_refine) {
            Real scal_max;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
            [=](const int idx, Real &scalmax) {
                const int k = idx/nji;
                const int j = (idx-k*nji)/n1;
                const int i = idx-k*nji-j*n1;
                const Real scal = w0(m, IYF, k, j, i);
                scalmax = fmax(scalmax, scal);
            }, Kokkos::Max<Real>(scal_max));
            if (scal_max > pw_scal_thresh && pw_shock_level > tgt) tgt =  pw_shock_level;

        }

        // next do termination shock tracking
        if (ts_on && (tgt < ts_level) && (dmax >ts_rmin) && (dmin < ts_rmax)){
            Real u2max, u2min;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
            [=](const int idx, Real &umax) {
                const int k = idx/nji;
                const int j = (idx-k*nji)/n1;
                const int i = idx-k*nji-j*n1;
                const Real x = CellCenterX(i-is, nx1, sz.x1min, sz.x1max) - x0;
                const Real y = CellCenterX(j-js, nx2, sz.x2min, sz.x2max) - y0;
                const Real z = CellCenterX(k-ks, nx3, sz.x3min, sz.x3max) - z0;
                const Real r = sqrt(x*x + y*y + z*z);
                if (r > ts_rmin && r <ts_rmax){
                    const Real u2 = SQR(w0(m, IVX, k, j, i)) + SQR(w0(m,IVY,k,j,i))
                        + SQR(w0(m,IVZ,k,j,i));
                    umax = fmax(umax, u2);
                }
            }, Kokkos::Max<Real>(u2max));
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
            [=](const int idx, Real &umin) {
                const int k = idx/nji;
                const int j = (idx-k*nji)/n1;
                const int i = idx-k*nji-j*n1;
                const Real x = CellCenterX(i-is, nx1, sz.x1min, sz.x1max) - x0;
                const Real y = CellCenterX(j-js, nx2, sz.x2min, sz.x2max) - y0;
                const Real z = CellCenterX(k-ks, nx3, sz.x3min, sz.x3max) - z0;
                const Real r = sqrt(x*x + y*y + z*z);
                if (r > ts_rmin && r <ts_rmax){
                    const Real u2 = SQR(w0(m, IVX, k, j, i)) + SQR(w0(m,IVY,k,j,i))
                        + SQR(w0(m,IVZ,k,j,i));
                    umin = fmin(umin, u2);
                }
            }, Kokkos::Min<Real>(u2min));
            if ((u2max > u2_hi) && (u2min < u2_lo) && (tgt < ts_level)) tgt =ts_level;
        }

        
        

        const int lev = mblev.d_view(m) - root;
        int &flag = refine_flag.d_view(m + mbs);
        if (lev < tgt) {
        flag = 1;                      // climb to the target
        } else if (lev > tgt) {
        flag = -1;                      // de-refine
        } else {
        flag = 0; 
        }
  });

  // sync host and device
  refine_flag.template modify<DevExeSpace>();
  refine_flag.template sync<HostMemSpace>();
}





} //namespace pw

// define the problem generator
void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart){

    user_srcs = pin->GetOrAddBoolean("problem", "user_srcs", false);
    user_esrcs = pin->GetOrAddBoolean("problem","user_esrcs", true); 
    user_reset_srcs = pin->GetOrAddBoolean("problem","user_reset_srcs", true); 
    // read the parameters from inside the input file

    // neutron star parameters
    pw::P.r_star = pin->GetOrAddReal("problem", "r_star", 1.0);
    pw::P.chi = pin->GetOrAddReal("problem", "chi", 0.0);
    //pw::P.Omega = pin->GetOrAddReal("problem", "Omega", 0.0);
    //pw::P.t_ramp = pin->GetOrAddReal("problem", "t_ramp", 20.0);
    pw::P.r_blend = pin->GetOrAddReal("problem", "r_blend", 1.5);

    pw::P.cold_sheet = pin->GetOrAddBoolean("problem", "cold_sheet", true);

    // resets b inside the reset_srcs mask
    pw::P.reset_b = pin->GetOrAddBoolean("problem", "reset_b", true);

    pw::P.blend_b = pin->GetOrAddBoolean("problem", "blend_b", false);
    

    if (pw::P.r_blend < pw::P.r_star) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
            << "r_blend= " << pw::P.r_blend
            << " < r_star: blended surface is within the star" << std::endl;
        std::exit(EXIT_FAILURE);
    }

    

    //Regularization
    pw::P.b = pin->GetOrAddReal("problem", "b", 0.03);
    pw::P.theta0 = pin->GetOrAddReal("problem", "theta0", 0.174532925199);
    pw::P.frac_star = pin->GetOrAddReal("problem", "frac_star", 0.5);
    pw::P.epsilon = pin->GetOrAddReal("problem", "epsilon", 1e-8);
    pw::P.r_interior = pw::P.frac_star * pw::P.r_star;
    pw::P.edge_width = pin->GetOrAddReal("problem", "edge_width", 0.0);
    // want w << tan chi roughly
    pw::P.cubic = pin->GetOrAddBoolean("problem", "cubic", false); // whether the A_cap profile is cubic in sintheta or squared

    //geometry
    pw::P.x0 = pin->GetOrAddReal("problem", "x0", 0.0);
    pw::P.y0 = pin->GetOrAddReal("problem", "y0", 0.0);
    pw::P.z0 = pin->GetOrAddReal("problem", "z0", 0.0);

    // mhd floors
    pw::P.dfloor        = pin->GetOrAddReal("mhd", "dfloor",    1.0e-08);
    pw::P.pfloor        = pin->GetOrAddReal("mhd", "pfloor",    1.0e-15);
    pw::P.beta_min      = pin->GetOrAddReal("mhd", "beta_min",  1.0e-05);
    pw::P.sigma_max     = pin->GetOrAddReal("mhd", "sigma_max", 1000.0);
    pw::P.gamma_max     = pin->GetOrAddReal("mhd", "gamma_max", 1000.0);
    pw::P.nscalars = pin->GetOrAddInteger("mhd", "nscalars", 0);

    // magnetosphere
    pw::P.gamma_wind =  fmin(pin->GetOrAddReal("problem","gamma_wind",10.0), pw::P.gamma_max);
    pw::P.v_r_wind = sqrt(1.0-1.0/(pw::P.gamma_wind*pw::P.gamma_wind));
    pw::P.sigma0 = pin->GetOrAddReal("problem", "sigma0", 10.0);
    pw::P.beta0      = pin->GetOrAddReal("problem", "beta0",  1.0e-03);
    pw::P.L_pw  = pin->GetOrAddReal("problem", "L_pw",  10.0); // set the power in the pulsar wind - this will set density at injection region
    pw::P.sin4 = pin->GetOrAddBoolean("problem", "sin4", false);
    if (pw::P.sin4){
        pw::P.L_0 = (16.0/15.0 + 2.0*pw::P.b)*(2.0*M_PI);
    } else {
        pw::P.L_0 = (4.0/3.0 + 2.0*pw::P.b)*(2.0*M_PI);
    }
    
     
    pw::P.rho_surf = pw::P.L_pw/(pw::P.L_0*(1.0+pw::P.sigma0)*SQR(pw::P.gamma_wind)*pw::P.v_r_wind *SQR(pw::P.r_star)); // set the density at the surface of neutron star  

    pw::P.B0 = pw::P.gamma_wind*sqrt(pw::P.rho_surf*pw::P.sigma0);
    pw::P.scalpotential = pin->GetOrAddBoolean("problem", "scalpotential", false);
    if (pw::P.scalpotential){
        pw::BuildPhiTable();
    }
    



    // SNR parameters 
    // right now these are not needed, will become relevant when SNR is created
    // rho0 is not longer defined in input file but set from ejecta mass, pulsar luminosity, the grid size, and code value of L_pw
    //pw::P.rho0 = pin->GetOrAddReal("problem", "rho0", 1.0);
    pw::P.p0 = pin->GetOrAddReal("problem", "p0", 1.e-4);
    pw::P.r_i = pin->GetOrAddReal("problem", "r_i", 10.0);
    pw::P.v_i = pin->GetOrAddReal("problem", "v_i", 0.003);
    pw::P.r_e = pin->GetOrAddReal("problem", "r_e", 50.0);

    // physical values
    Real Msun = 1.989e33; // grams
    Real c_cgs = 2.99792458e10; // cm/s
    pw::P.ell =  pin->GetOrAddReal("problem", "ell", 1.0e17); // physical length scale of grid
    pw::P.Me = pin->GetOrAddReal("problem", "Me", 3.0)*Msun; // mass of the ejecta in solar masses
    pw::P.L_phys = pin->GetOrAddReal("problem", "L_phys", 5.0e38); // physical luminosity of the pulsar wind in erg/s
    pw::P.rho0 = 3.0/4.0/M_PI*pw::P.L_pw/(pow(pw::P.r_e, 3.0)-pow(pw::P.r_i, 3.0))*(pw::P.Me*pow(c_cgs, 3.0)/(pw::P.L_phys*pw::P.ell));

    // vacuum region (extending from r_vac to r_i)
    pw::P.r_vac = pin->GetOrAddReal("problem", "r_vac", pw::P.r_i);
    pw::P.vac_smooth = pin->GetOrAddReal("problem", "vac_smooth", 0.1);
    if (pw::P.r_i < pw::P.r_vac) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
            << "r_vac= " << pw::P.r_vac
            << " > r_i: vacuum region includes inner edge of SNR" << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (pw::P.r_vac < pw::P.r_blend) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
            << "r_vac= " << pw::P.r_vac
            << " < r_blend: vacuum region is within the star blending region" << std::endl;
        std::exit(EXIT_FAILURE);
    }

    //if (pw::P.scalpotential) {
    //    if (pw::P.reset_b){
    //     std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
    //        << "Both reset_b =True and scalpotential= True" << std::endl;
    //     std::cout <<  "Setting reset_b = false while scalpotential= True" << std::endl; 
    //    pw::P.reset_b = false;
    //    }
    //}

    //manual AMR 
    // user AMR: active when <amr_criterion0> method = user
    const bool user_amr = pin->DoesBlockExist("amr_criterion0") &&
        (pin->GetString("amr_criterion0", "method").compare("user") == 0);
    if (user_amr){
        pw::P.amr_r_lmax = pin->GetOrAddReal("amr_criterion0", "amr_r_lmax", 0.02);
        pw::P.amr_lmax = pin->GetOrAddInteger("amr_criterion0", "amr_lmax", 8);
        pw::P.amr_ratio = pin->GetOrAddReal("amr_criterion0", "amr_ratio", 2.0);
        pw::P.ts_refine =pin->GetOrAddBoolean("amr_criterion0", "ts_refine", true);
        pw::P.ts_level = pin->GetOrAddInteger("amr_criterion0", "ts_level", 6);
        pw::P.ts_gam_hi = pin->GetOrAddReal("amr_criterion0", "ts_gam_hi", 5.0);
        pw::P.ts_gam_lo = pin->GetOrAddReal("amr_criterion0", "ts_gam_lo", 2.0);
        pw::P.ts_rmin = pin->GetOrAddReal("amr_criterion0", "ts_rmin", 0.08);
        pw::P.ts_rmax = pin->GetOrAddReal("amr_criterion0", "ts_rmax", 0.4);
        pw::P.ts_tstart = pin->GetOrAddReal("amr_criterion0", "ts_tstart", 2.0);
        pw::P.pw_shock_refine = pin->GetOrAddBoolean("amr_criterion0", "pw_shock_refine", true);
        if (pw::P.nscalars==0 && pw::P.pw_shock_refine) {
            std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
            << "pw_shock_refine set to true while nscalars = 0" << std::endl;
            std::cout <<  "Overriding and setting pw_shock_refine = false while nscalars=0" << std::endl; 
            pw::P.pw_shock_refine = false;
        }



        
        pw::P.pw_shock_level = pin->GetOrAddInteger("amr_criterion0", "pw_shock_level", 4);
        pw::P.pw_scal_thresh = pin->GetOrAddReal("amr_criterion0", "pw_scal_thresh", 1.e-3);

        const int nlev = pmy_mesh_->max_level - pmy_mesh_->root_level;
        if (pw::P.amr_lmax > nlev || pw::P.ts_level > nlev || pw::P.pw_shock_level > nlev) {
            std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "amr_lmax/ts_level/pw_shock_level exceed num_levels-1 = " << nlev
                  << std::endl;
            std::exit(EXIT_FAILURE);
        }

        
        
    }

    auto *pmbp = pmy_mesh_->pmb_pack;
    if (!pmbp || !pmbp->pmhd) return; //i.e. do not go any further if class variables are not defined

    // may want to use rhd first when setting this up, we shall see

    if (!restart){
        auto &w0 = pmbp->pmhd->w0;
        auto &u0 = pmbp->pmhd->u0;
        auto &bf = pmbp->pmhd->b0; // fields defined at the faces
        auto &bcc0 = pmbp->pmhd->bcc0; // fields at cell centers
        auto &size = pmbp->pmb->mb_size; 

        const auto &ind = pmy_mesh_->mb_indcs;
        const int is = ind.is, ie=ind.ie, js=ind.js, je=ind.je, ks=ind.ks, ke=ind.ke;
        const int nx1=ind.nx1, nx2 = ind.nx2, nx3 = ind.nx3;

        const Real gamma_ad = pmbp->pmhd->peos->eos_data.gamma;

        const Real x0 = pw::P.x0, y0 = pw::P.y0, z0 = pw::P.z0;
        const Real rho0 = pw::P.rho0; 
        const Real p0 = pw::P.p0;
        const Real r_i = pw::P.r_i;
        const Real v_i = pw::P.v_i;
        const Real e_0 = p0 / (gamma_ad - 1.0);
        const Real r_e = pw::P.r_e; 

        const Real r_vac = pw::P.r_vac;
        const Real vac_smooth = pw::P.vac_smooth;

        const Real r_star = pw::P.r_star;
        const Real r_blend = pw::P.r_blend;
        const int nscalars = pw::P.nscalars;
        
        
        const Real b = pw::P.b;
        const Real theta0 = pw::P.theta0;
        const Real sigma0 = pw::P.sigma0;
        const Real beta0 = pw::P.beta0;
        const Real edge_width = pw::P.edge_width;
        const bool cold_sheet = pw::P.cold_sheet;
        const bool sin4 = pw::P.sin4;
        const bool cubic = pw::P.cubic;


        const Real chi = pw::P.chi;
        const Real B0 = pw::P.B0;
        const Real rho_surf = pw::P.rho_surf;
        const Real r_interior = pw::P.r_interior;
        const Real epsilon = pw::P.epsilon;

        const Real v_r_wind = pw::P.v_r_wind;
        const Real gamma_wind = pw::P.gamma_wind;

        const Real sigma_max = pw::P.sigma_max;
        const Real beta_min = pw::P.beta_min;
        const Real dfloor_original = pw::P.dfloor;
        const Real pfloor_original = pw::P.pfloor;
        
        // Now do a set of loops for the magnetic field quantities
        // start with x fields
        par_for("pgen_b_x1", DevExeSpace(), 0,(pmbp->nmb_thispack-1), ks,ke, js,je, is,(ie+1),
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int ifc) {
            const auto sz = size.d_view(m);
            const auto dx1 = (sz.x1max-sz.x1min)/nx1;
            const auto dx2 = (sz.x2max-sz.x2min)/nx2;
            const auto dx3 = (sz.x3max-sz.x3min)/nx3;

            const Real xf = sz.x1min + (ifc - is)*dx1; // x faces
            const Real yc = sz.x2min + ((j - js) +0.5)*dx2; // y centers
            const Real zc = sz.x3min + ((k - ks) +0.5)*dx3; // z centers

            Real dx = xf - x0, dy = yc - y0, dz = zc -z0;

            Real r = sqrt(dx*dx + dy*dy + dz*dz);

            if(r >= r_star){
            }
            Real Ax, Ay, Az, Ay_zP, Ay_zM, Az_yP, Az_yM;
            pw::A_vec_toroidal(xf, yc + 0.5*dx2, zc, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Az_yP = Az;
            pw::A_vec_toroidal(xf, yc - 0.5*dx2, zc, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Az_yM = Az;
            pw::A_vec_toroidal(xf, yc, zc + 0.5*dx3, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ay_zP = Ay;
            pw::A_vec_toroidal(xf, yc, zc - 0.5*dx3, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ay_zM = Ay;

            bf.x1f(m, k, j, ifc) = pw::Bx_from_A(Az_yP, Az_yM, Ay_zP, Ay_zM, dx2, dx3);   

            
   

        });

        // now y 
        par_for("pgen_b_x2", DevExeSpace(), 0,(pmbp->nmb_thispack-1), ks,ke, js,(je+1), is,ie,
        KOKKOS_LAMBDA(const int m, const int k, const int jfc, const int i) {
            const auto sz = size.d_view(m);
            const auto dx1 = (sz.x1max-sz.x1min)/nx1;
            const auto dx2 = (sz.x2max-sz.x2min)/nx2;
            const auto dx3 = (sz.x3max-sz.x3min)/nx3;

            const Real xc = sz.x1min + ((i - is) +0.5)*dx1; // x centers
            const Real yf = sz.x2min + (jfc - js)*dx2; // y centers
            const Real zc = sz.x3min + ((k - ks) +0.5)*dx3; // z centers

            Real dx = xc - x0, dy = yf - y0, dz = zc -z0;

            Real r = sqrt(dx*dx + dy*dy + dz*dz);

            if(r > r_star){
            }

            Real Ax, Ay, Az, Ax_zP, Ax_zM, Az_xP, Az_xM;




            pw::A_vec_toroidal(xc + 0.5*dx1, yf, zc, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Az_xP = Az;
            pw::A_vec_toroidal(xc - 0.5*dx1, yf, zc, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Az_xM = Az;
            pw::A_vec_toroidal(xc, yf, zc + 0.5*dx3, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ax_zP = Ax;
            pw::A_vec_toroidal(xc, yf, zc - 0.5*dx3, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ax_zM = Ax;
            bf.x2f(m, k, jfc, i) = pw::By_from_A(Ax_zP, Ax_zM, Az_xP, Az_xM, dx3, dx1);


        });

        // now z 
        par_for("pgen_b_x3", DevExeSpace(), 0,(pmbp->nmb_thispack-1), ks,(ke+1), js,je, is,ie,
        KOKKOS_LAMBDA(const int m, const int kfc, const int j, const int i) {
            const auto sz = size.d_view(m);
            const auto dx1 = (sz.x1max-sz.x1min)/nx1;
            const auto dx2 = (sz.x2max-sz.x2min)/nx2;
            const auto dx3 = (sz.x3max-sz.x3min)/nx3;

            const Real xc = sz.x1min + ((i - is) +0.5)*dx1; // x centers
            const Real yc = sz.x2min + ((j - js) +0.5)*dx2; // y centers
            const Real zf = sz.x3min + ((kfc - ks))*dx3; // z centers

            Real dx = xc - x0, dy = yc - y0, dz = zf -z0;

            Real r = sqrt(dx*dx + dy*dy + dz*dz);



            Real Ax, Ay, Az, Ax_yP, Ax_yM, Ay_xP, Ay_xM;

            pw::A_vec_toroidal(xc + 0.5*dx1, yc, zf, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ay_xP = Ay;
            pw::A_vec_toroidal(xc - 0.5*dx1, yc, zf, x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ay_xM = Ay;
            pw::A_vec_toroidal(xc, yc + 0.5*dx2, zf , x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ax_yP = Ax;
            pw::A_vec_toroidal(xc, yc - 0.5*dx2, zf , x0, y0, z0, chi, B0,  r_star, r_interior, epsilon, b, theta0, edge_width, r_vac, vac_smooth, sin4, cubic, Ax, Ay, Az); Ax_yM = Ax;

            bf.x3f(m, kfc, j, i)  = pw::Bz_from_A(Ay_xP, Ay_xM, Ax_yP, Ax_yM, dx1, dx2);

            
     

        });

        // ---- Cell-centered B (average of faces) ----
        par_for("bcc", DevExeSpace(), 0,(pmbp->nmb_thispack-1), ks,ke, js,je, is,ie,
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
            bcc0(m,IBX,k,j,i) = 0.5*(bf.x1f(m,k,j,i) + bf.x1f(m,k,j,i+1));
            bcc0(m,IBY,k,j,i) = 0.5*(bf.x2f(m,k,j,i) + bf.x2f(m,k,j+1,i));
            bcc0(m,IBZ,k,j,i) = 0.5*(bf.x3f(m,k,j,i) + bf.x3f(m,k+1,j,i));
        }); 
        
        // Now do loop for fluid quantities
        par_for("pgen_fluid",DevExeSpace(),0,(pmbp->nmb_thispack-1),ks,ke,js,je,is,ie,
        KOKKOS_LAMBDA(int m,int k,int j,int i) {
            const auto sz = size.d_view(m);
            Real xc = CellCenterX(i - is, nx1, sz.x1min, sz.x1max);
            Real yc = CellCenterX(j - js, nx2, sz.x2min, sz.x2max);
            Real zc = CellCenterX(k - ks, nx3, sz.x3min, sz.x3max);

            Real dx = xc - x0, dy = yc - y0, dz = zc -z0;
            Real rmin = epsilon*r_interior;
            Real r = sqrt(fmax(dx*dx + dy*dy + dz*dz, rmin*rmin));
            if (r < r_vac){
                const Real costheta = fmax(-1.0, fmin(1.0, dz/r));
                const Real sin2_theta = fmax(1.0-costheta*costheta, 0.0);
                const Real sintheta = sqrt(sin2_theta);
                // assign SNR properties

                // assign the floor based on the sigma floor, not on the actual density floor
                // B0 is normalized by the chosen surface density rho_surf and sigma0 
                //Real emag_star = SQR(B0*r_star*r_star);
                Real B_sqr_loc = bcc0(m,IBX,k,j,i)*bcc0(m,IBX,k,j,i)+bcc0(m,IBY,k,j,i)*bcc0(m,IBY,k,j,i)+bcc0(m,IBZ,k,j,i)*bcc0(m,IBZ,k,j,i);
                Real B_loc = sqrt(B_sqr_loc);
                Real B_sqr = B_sqr_loc;
                Real dfloor = fmax(dfloor_original, B_sqr/(gamma_wind*gamma_wind*sigma_max));
                Real pfloor = fmax(pfloor_original, B_sqr/(2.0*gamma_wind*gamma_wind)*beta_min);


                Real f_k = pw::f_k_analytic(xc, yc, zc, x0, y0, z0, B_loc, sigma0, B0, v_r_wind, r_star, r_interior, epsilon, b, chi, theta0, edge_width, sin4, cubic);
                Real gamma_wind_set = gamma_wind;

                const Real h = 1.0;

                Real B_sqr_env;
                if (sin4){
                    B_sqr_env = SQR(B0*r_star*h/r)*(SQR(sin2_theta)+b);
                } else {
                    B_sqr_env = SQR(B0*r_star*h/r)*(sin2_theta+b);
                }       // unstriped envelope
                Real gam2      = gamma_wind_set*gamma_wind_set;
                Real b2_env    = B_sqr_env/gam2;                      // comoving
                Real b2_loc    = B_sqr_loc/gam2;
                Real p_set;
                if (cold_sheet){
                    p_set = fmax(pfloor, 0.5*beta0*b2_env);
                } else {
                    p_set = fmax(pfloor, 0.5*(b2_env - b2_loc) + 0.5*beta0*b2_env);
                }
                

                Real d_set = fmax(dfloor, f_k/(gamma_wind_set*gamma_wind_set*v_r_wind));

                //std::cout << "sigma = "<< B_sqr/(gamma_wind*gamma_wind*d_set) << std::endl;


                


                Real dens = d_set;
                Real pgas = p_set;
                Real egas = pgas/(gamma_ad-1.0);


                
                w0(m,IDN,k,j,i) = dens;
                w0(m,IVX,k,j,i) = v_r_wind*gamma_wind_set*dx/r;
                w0(m,IVY,k,j,i) = v_r_wind*gamma_wind_set*dy/r;
                w0(m,IVZ,k,j,i) = v_r_wind*gamma_wind_set*dz/r;
                w0(m,IEN,k,j,i) = egas;
                if (nscalars > 0) {
                    w0(m, IYF, k, j, i) = 1.0;
                }
            } else if (r < r_i) {
                w0(m,IDN,k,j,i) = dfloor_original;
                w0(m,IVX,k,j,i) = 0.0;
                w0(m,IVY,k,j,i) = 0.0;
                w0(m,IVZ,k,j,i) = 0.0;
                w0(m,IEN,k,j,i) = pfloor_original/(gamma_ad-1.0);
                if (nscalars > 0) {
                    w0(m, IYF, k, j, i) = 0.0;
                }
            } else if (r < r_e) {
                Real vx, vy, vz;
                pw::Hubble_velocity(xc, yc, zc, x0, y0, z0, r_i, v_i, vx, vy, vz);
                const Real gamma_SNR = 1.0/sqrt(1.0-(SQR(vx)+SQR(vy)+SQR(vz)));
                w0(m,IDN,k,j,i) = rho0;
                w0(m,IVX,k,j,i) = gamma_SNR*vx;
                w0(m,IVY,k,j,i) = gamma_SNR*vy;
                w0(m,IVZ,k,j,i) = gamma_SNR*vz;
                w0(m,IEN,k,j,i) = e_0;
                if (nscalars > 0) {
                    w0(m, IYF, k, j, i) = 0.0;
                }
            } else  { // for ISM outside SNR
                w0(m,IDN,k,j,i) = dfloor_original;
                w0(m,IVX,k,j,i) = 0.0;
                w0(m,IVY,k,j,i) = 0.0;
                w0(m,IVZ,k,j,i) = 0.0;
                w0(m,IEN,k,j,i) = pfloor_original/(gamma_ad-1.0);
                if (nscalars > 0) {
                    w0(m, IYF, k, j, i) = 0.0;
                }
            }

        });
        
        // now let us convert the ptimitives to conservative variables
        pmbp->pmhd->peos->PrimToCons(w0, bcc0, u0, is, ie, js, je, ks, ke);


    }

    if (pw::P.scalpotential) pgen_final_func = &pw::FreePhiTable;
    
    if (user_amr) user_ref_func = &pw::RefinementCondition;
    if (user_srcs) user_srcs_func = &pw::Source;

    if (user_esrcs) {
        if (pw::P.scalpotential) {
            user_esrcs_func = &pw::EfieldMask_Potential;

        } else{
            user_esrcs_func = &pw::EfieldMask;
        }
        
    }

    if (user_reset_srcs) user_reset_srcs_func = &pw::ResetMask;
} 