// Stateful batch version of step.cc for the fixed 5 ms closed-loop interface.
// Each environment owns its mjData. The model is read-only during integration.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <omp.h>

extern "C" int advance(const mjModel* m, mjData** data, int n, double* states,
    const double* targets, const double* previous, const double* kp, const double* kd,
    const double* limit, const double* p, double* paths, double* ball) {
  if (mj_version()!=mjVERSION_HEADER || m->nv!=12 || m->nq!=13 || m->nu!=6) return -1;
  const double h=m->opt.timestep;
  const int threads=std::min({n, 8, omp_get_max_threads()});
  int bad=0;
  #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:bad)
  for (int i=0; i<n; ++i) {
    mjData* d=data[i];
    double* x=states+24*i;
    const double start=d->time;
    for (int k=0; k<10; ++k) {
      const double fraction=std::clamp((p[9]*.001-k*h)/h, 0., 1.);
      for (int j=0; j<6; ++j) {
        const bool drive=j>=1 && j<=2 && p[8+2*j]>0.;
        const double pos=drive ? x[j] : d->qpos[j];
        const double vel=drive ? x[6+j] : d->qvel[j];
        const double visc=kd[j]*vel;
        auto effort=[&](const double* u) {
          return std::clamp(kp[j]*(u[6*i+j]-pos)-visc, -limit[j], limit[j]);
        };
        double motor=effort(targets);
        if (j>=1 && j<=3 && fraction>0.)
          motor=fraction==1. ? effort(previous) : motor+fraction*(effort(previous)-motor);
        if (drive) {
          const double load=p[8+2*j]*(pos-d->qpos[j])+p[9+2*j]*(vel-d->qvel[j]);
          x[6+j]+=h*(motor-load)/p[j-1];
          x[j]+=h*x[6+j];
          d->ctrl[j]=load;
        } else {
          // Rigid-axis Kd is already present in the implicit damping.
          d->ctrl[j]=motor+visc;
        }
      }
      mj_step(m,d);
      const int a=(10*i+k)*6;
      std::copy_n(d->qpos,6,paths+a);
      std::copy_n(d->qpos+6,3,ball+a);
      std::copy_n(d->qvel+6,3,ball+a+3);
    }
    for (int j=0; j<6; ++j) {
      x[12+j]=d->qpos[j];
      x[18+j]=d->qvel[j];
      if (!(j>=1 && j<=2 && p[8+2*j]>0.)) {
        x[j]=d->qpos[j];
        x[6+j]=d->qvel[j];
      }
    }
    if (std::abs(d->time-start-.005)>1.e-10) ++bad;
  }
  return bad;
}
