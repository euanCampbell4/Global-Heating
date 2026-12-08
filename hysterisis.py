import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["xtick.labelsize"] = 20
plt.rcParams["ytick.labelsize"] = 20
plt.rcParams["legend.fontsize"] = 20
plt.rcParams["axes.labelsize"] = 24

# =============================================================================
# STOMMEL TWO-BOX MODEL: HYSTERESIS, AND WHAT WARMING DOES TO IT
#
# BACKGROUND
#
# Stommel (1961) pictured two containers of water joined by one pipe near the
# top and another near the bottom: one container is the polar ocean, the other
# the equatorial ocean. When their temperatures and salinities differ, water
# circulates round the loop. He found the system can settle into two different
# stable states, with the flow going opposite ways, plus an unstable state in
# between. Today we would call that unstable state a tipping point: a fairly
# small push can send the system from one stable state to the other.
#
# The paper was slow to catch on. In its first 25 years it was cited only about
# eight times and was treated as a theoretical curiosity. Interest took off in
# the mid-1980s, once full ocean circulation models were shown to have multiple
# equilibria too, and it is now seen as a foundation of AMOC stability research.
# Jochem Marotzke (Max Planck Institute for Meteorology), whose own research
# career began with this paper, rates the box model as an outstanding way to
# teach dynamical systems.
#   - MPI-M news item, 13 July 2026:
#     https://mpimet.mpg.de/en/communication/detail-view-news-homepage/a-journey-through-the-reception-history-of-a-key-oceanographic-publication
#   - Marotzke (2026), Tellus 79(1), 126-135, doi:10.16993/tellus.4175
#
# How the field built on it (full references at the bottom):
#   - Bryan (1986), Manabe & Stouffer (1988): the same two states in 3D models
#   - Rahmstorf et al. (2005): eleven climate models given this exact ramp
#     experiment. All show a hysteresis loop, but they disagree on its width
#     and on how close today's climate is to the cliff.
#   - Wood et al. (2019): a five-box version calibrated to a full climate model
#   - van Westen et al. (2024), Baker et al. (2025), Drijfhout et al. (2025):
#     the current argument about whether, and when, the real AMOC could tip
#
# THE PICTURE
#   Box 1 = equatorial ocean (warm, salty)
#   Box 2 = polar ocean (cold, fresher)
#   Water sinks at the pole, flows back along the bottom, rises at the equator,
#   and returns along the surface. The strength of that loop is q (m^3/s).
#
#   The polar box is denser because it is COLD (this drives q),
#   but less dense because it is FRESH (this fights q).
#   The atmosphere carries freshwater F from the equator to the pole,
#   which keeps making the pole fresher.
#
# Simplification: the temperature difference dT is held FIXED during a run
# (the atmosphere restores it quickly). Only the salinity difference
# dS = S1 - S2 changes with time. So the whole model is ONE variable: dS.
#
# LOGICAL FLOW
#   1.  Parameters, each with the reason for its value
#   2.  overturning(dS, dT)          -> q from the density difference
#   3.  dS_tendency(dS, F, dT)       -> how fast dS changes (the salt budget)
#   4.  Steady states on paper, then calibrate_k() from observations
#   5.  equilibrium_branches(dT)     -> the curves for the hysteresis diagram
#   6.  make_ramp(), run_model()     -> step dS forward while F changes
#   7.  The hysteresis experiment    -> ramp F up, then down
#   8.  find_flip()                  -> where did q change sign?
#   9.  Plots
#   10. Linking dT to warming, Greenland melt, and early warning signals
#   11. Limitations
#   12. References
# =============================================================================


# =============================================================================
# 1. PARAMETERS, AND WHY THESE VALUES
#
# How sure to be of each: alpha, beta, S0 and V are physical properties you can
# look up. dT0 is a reasonable round number. q_obs and F_obs are measurements.
# k is not measured at all: you calculate it in step 4b so that the model
# matches the measurements.
# =============================================================================

Sv = 1e6            # 1 Sverdrup = 1e6 m^3/s
year = 3.156e7      # seconds in a year

alpha = 2e-4
# Thermal expansion coefficient (1/K): how much lighter seawater gets per degree
# of warming. 2e-4 is the default in the linear equation of state of E3SM's
# Omega ocean model: a density change of -0.2 kg/m^3 per K, divided by a
# reference density of 1000 kg/m^3.
# Caveat: the real value depends strongly on temperature and is several times
# smaller in near-freezing polar water (see Limitations).

beta = 8e-4
# Haline contraction coefficient (1/psu): how much denser seawater gets per unit
# of salinity. Same source: 0.8 kg/m^3 per g/kg, divided by 1000 kg/m^3.
# It varies much less than alpha does.

S0 = 35.0
# Reference salinity (psu). 35 is the standard value for seawater (TEOS-10's
# "normal salinity" is 35.165 g/kg). It appears because evaporation
# concentrates the salt that is already there, so the salt flux is F * S0.

dT0 = 20.0
# Equator - pole temperature difference today (K). The warm subtropical and the
# cold subpolar North Atlantic differ at the surface by roughly this much, and
# 20 degrees is the background value used for two-box models of this type
# (Cessi 1994, as used by Noory 2025). Strictly, in this fixed-dT version it is
# the contrast the ATMOSPHERE imposes on the two boxes. Step 10 lets it change.

V = 3.104e17 / 2
# Volume of each box (m^3): half the Atlantic each. The Atlantic including its
# marginal seas holds about 310 million km^3 = 3.1e17 m^3 (CIA World Factbook).
# V never appears in the steady state, only in how FAST things change, so a
# rough value is fine. (You'll see why in step 4.)

q_obs = 17.2 * Sv
# Observed AMOC strength: 17.2 Sv, the mean measured by the RAPID array at
# 26.5N from April 2004 to October 2012 (McCarthy et al. 2015). Since 2004 it
# has been weakening by about 1 Sv per decade (McCarthy et al. 2025), so
# "today's" value depends on which years you average.

F_obs = 0.37 * Sv
# Observed freshwater input to the polar box: the ocean north of 26.5N gains
# about 0.37 Sv of freshwater, because precipitation and runoff beat
# evaporation there. This is estimated from RAPID data (McDonagh et al. 2015).
# That is the role F plays for box 2.

H_greenland = 268e12 / 1000 / year
# Greenland meltwater today (m^3/s): the ice sheet lost on average 268 Gt of ice
# per year over 2002-2021 (satellite gravity measurements, see References).
# 268e12 kg / 1000 kg/m^3 / seconds per year = about 0.0085 Sv.
# All land ice draining to the Arctic and North Atlantic (Greenland plus Arctic
# glaciers) gives about 0.04 Sv since 2010 (Bamber et al. 2018).
# Note: today's melt is already partly inside F_obs, so in the model the
# meltwater H means EXTRA freshwater on top of today's.

H_land_ice = 0.04 * Sv

k = 5.06e9
# Hydraulic constant (m^3/s): how strongly a density difference drives flow.
# Nobody measures this. It is CALIBRATED: chosen so that the model's steady
# state gives q_obs when F = F_obs. You calculate it yourself in step 4b.
# This temporary value lets you test steps 2 and 3 first.


# =============================================================================
# 2. THE FLOW
# =============================================================================

def overturning(dS, dT=dT0):
    """
    Return the overturning q (m^3/s) for a salinity difference dS (psu) and a
    temperature difference dT (K).
    """

    q = k * (alpha * dT - beta * dS)
    return q


# =============================================================================
# 3. THE SALT BUDGET
# =============================================================================

def dS_tendency(dS, F, dT=dT0, H=0.0):
    """
    Return d(dS)/dt in psu per second, for salinity difference dS, freshwater
    flux F (m^3/s), temperature difference dT, and extra meltwater H (m^3/s).

    F moves water from box 1 to box 2, so it changes BOTH boxes: it counts twice.
    Meltwater H only freshens box 2, so it counts once:
        V * dS2/dt gets an extra  - H * S0   ->   d(dS)/dt gets  + H * S0 / V
    That makes H worth half as much as the same amount of F.
    """
    q = overturning(dS, dT)
    dS_dt = (2 * (F * S0 - abs(q) * dS) + H * S0) / V
    return dS_dt


# =============================================================================
# 4. STEADY STATES (do this on paper first!)
#
# Set d(dS)/dt = 0 in your equation from step 3. You get a balance between the
# freshwater forcing and the flow flushing the contrast away.
#
# Now substitute q from step 2 and define a dimensionless salinity
#       x = beta * dS / (alpha * dT)
# (x = 0: no salinity effect; x = 1: salinity exactly cancels temperature).
#
# You should end up with F = (a constant) * x * |1 - x|.
# Call that constant F_scale. Does V appear in it?
#
# CHECKPOINT: F_scale / Sv should be about 2.89
#
# Questions to answer on paper:
#   a) Sketch F against x for x from -0.2 to 1.5. For a given F, how many x
#      values balance? (The answer depends on F, and that is the key result.)
#   b) Which x values have q > 0 ("on") and which have q < 0 ("off")?
#   c) STABILITY: imagine an equilibrium, then nudge x a tiny bit higher. Does
#      the tendency push it back, or further away? Work out which stretches of
#      your sketch are stable. Hint: look at the slope of F against x.
#   d) What is the largest F the "on" state can survive? That is F_crit.
#
# CHECKPOINTS: F_crit / Sv should be about 0.723
#              q at F_crit should be about 10.1 Sv


def critical_F(dT=dT0):
    """
    Return F_crit (m^3/s) for a given dT, using your answer to question (d).
    Step 10 calls this with different dT values.
    """
    F_scale = k * (alpha * dT)**2 / (S0 * beta)
    return F_scale / 4


def critical_melt(dT=dT0, F=F_obs):
    """
    Return the extra meltwater H (m^3/s) that would push the "on" state over
    the edge, for a given dT and F. H counts half as much as F, so the
    steady state sees F + H/2, and collapse needs F + H/2 > F_crit.
    """
    return 2 * (critical_F(dT) - F)


def calibrate_k(q_obs, F_obs, dT=dT0):
    """
    Return (k, x_now): the k that makes the "on" steady state give q_obs when
    the forcing is F_obs, and where today sits on the curve.
    Dividing the steady-state F by q cancels k, which gives x_now directly.
    """
    x_now = (S0 * beta / (alpha * dT)) * F_obs / q_obs

    if x_now >= 0.5:
        print("Warning: x_now =", round(x_now, 3), "is past the peak at 1/2,")
        print("so today would be on the unstable branch. Check the parameters.")

    q0 = q_obs / (1 - x_now)        # flow with no salinity contrast
    k_cal = q0 / (alpha * dT)       # from q0 = k * alpha * dT
    return k_cal, x_now

k, x_now = calibrate_k(q_obs, F_obs)
print("x_now:", round(x_now, 3))
print("k:", k)
print("F_crit:", round(critical_F() / Sv, 3), "Sv")
print("Gap to the cliff:", round((critical_F() - F_obs) / Sv, 3), "Sv")

# =============================================================================
# 5. EQUILIBRIUM BRANCHES
# =============================================================================

def equilibrium_branches(dT=dT0):
    """
    Return the equilibria as curves you can plot, q against F.

    Trick: do NOT solve for x given F (that needs the quadratic formula and
    gets messy at the turning point). Go the other way: pick an array of x
    values, then compute F and q from them. Every point you get is
    automatically an equilibrium.

    Do this separately for each stretch you found in question (c), so you can
    draw the stable branches as solid lines and the unstable one dashed.

    Return whatever structure you like, e.g. three (F, q) pairs:
        (F_on, q_on), (F_unstable, q_unstable), (F_off, q_off)
    """
    F_scale = k * (alpha * dT)**2 / (S0 * beta)
    q0 = k * alpha * dT

    x_on = np.linspace(-0.2, 0.5, 500)         # stable, q > 0
    x_unstable = np.linspace(0.5, 1.0, 500)    # unstable
    x_off = np.linspace(1.0, 1.45, 500)        # stable, q < 0

    branches = []
    for x in [x_on, x_unstable, x_off]:
        F = F_scale * x * np.abs(1 - x)
        q = q0 * (1 - x)
        branches.append((F, q))

    return branches


# =============================================================================
# 6. TIME STEPPING
# =============================================================================

def make_ramp(F_min, F_max, n_years):

    F_up = np.linspace(F_min, F_max, n_years)
    F_down = np.linspace(F_max, F_min, n_years)
    return np.concatenate([F_up, F_down])


def run_model(dS_start, F_series, dt, dT=dT0, H=0.0):
    
    n = len(F_series)

    # If dT is a single number, make it a series of the same length as F_series.
    if np.isscalar(dT): 
        dT_series = np.full(n, dT)
    else:
        dT_series = dT

    # Same for the meltwater H: one number, or one value per step.
    if np.isscalar(H):
        H_series = np.full(n, H)
    else:
        H_series = H

    # Preallocate arrays for the overturning and salinity difference at each time step.
    q_series = np.zeros(n)
    dS_series = np.zeros(n)
    dS = dS_start

    # Step forward in time, using the current dS to get q and the current F rate to get the tendency.

    for i in range(n):
        q_series[i] = overturning(dS, dT_series[i])
        dS_series[i] = dS
        dS = dS + dt * dS_tendency(dS, F_series[i], dT_series[i], H_series[i])

    return q_series, dS_series


# =============================================================================
# 7. THE HYSTERESIS EXPERIMENT
#
#   F_series = make_ramp(-0.2 * Sv, 1.0 * Sv, 20000)
#   q_series, dS_series = run_model(dS_start, F_series, 1.0 * year)
#
# The code that runs this step is just below step 8, because it needs
# find_flip() to exist first.
#
# CHECKPOINT: q at the start of the ramp should be about 21.6 Sv
#
# Why so slow (20,000 years each way)? If F changes faster than the ocean can
# adjust, you are no longer tracing equilibria. Once everything works, try
# 2,000 years each way. Where does it collapse now, and on which leg of the
# ramp? What does that tell you about stopping a forcing "in time"?
# =============================================================================


# =============================================================================
# 8. FINDING THE FLIPS
# =============================================================================

def find_flip(q_series, F_series, n_years, label="F"):
    # Return the F values at which q first goes negative (collapse)
    # and then goes positive again (recovery). If there is no collapse, return none
    # If there is a collapse but no recovery, return the collapse F and None for the recovery F. 

    negative = np.where(q_series < 0)[0]
    if len(negative) == 0:
        print("No collapse: q never went negative")
        return None, None
    i_collapse = negative[0]

    positive_after = np.where(q_series[i_collapse:] > 0)[0]
    if len(positive_after) == 0:
        print("Collapse at", label, "=", round(F_series[i_collapse] / Sv, 3), "Sv, but no recovery")
        return F_series[i_collapse], None
    i_recover = i_collapse + positive_after[0]

    for name, i in [("Collapse", i_collapse), ("Recovery", i_recover)]:
        leg = "up" if i < n_years else "down"
        print(name, "at", label, "=", round(F_series[i] / Sv, 3), "Sv, year", i,
              "of the run, on the", leg, "ramp")

    return F_series[i_collapse], F_series[i_recover]


# =============================================================================
# 7 (RUN). THE HYSTERESIS EXPERIMENT
# =============================================================================

dt = 1.0 * year
F_min, F_max, n_years = -0.2 * Sv, 1.0 * Sv, 20000

print("Timescale V/q0:", round(V / (k * alpha * dT0) / year), "years")

# Spin-up: 5000 years at fixed F_min so the run starts on the "on" branch
F_spin = np.full(5000, F_min)
q_spin, dS_spin = run_model(0.0, F_spin, dt)
dS_start = dS_spin[-1]

# Slow ramp: 20,000 years up, 20,000 years down
F_series = make_ramp(F_min, F_max, n_years)
q_series, dS_series = run_model(dS_start, F_series, dt)
print("q at start of ramp:", round(q_series[0] / Sv, 1), "Sv")
print("Slow ramp (20,000 years each way):")
F_collapse, F_recover = find_flip(q_series, F_series, n_years)

# Faster ramps: same range of F, less time (kept for the overshoot figure)
fast_runs = {}
for n_fast in [3000, 2000, 1500, 1000]:
    F_fast = make_ramp(F_min, F_max, n_fast)
    q_fast, dS_fast = run_model(dS_start, F_fast, dt)
    print(n_fast, "years each way:")
    find_flip(q_fast, F_fast, n_fast)
    fast_runs[n_fast] = (F_fast, q_fast)


# =============================================================================
# 9. PLOTS
#
# Figure 1, the hysteresis diagram: q (Sv) against F (Sv)
#   - stable branches as thick solid lines, the unstable one dashed
#   - the model run on top: the up-ramp in one colour, the down-ramp in another
#   - mark F_crit and F = 0, the two tipping points
#   - a vertical line at F_obs: where the real Atlantic is today
#   If your model run follows the stable branches and jumps at the tipping
#   points, everything is working.
#
# Figure 2, time series: q against time (kyr)
#   - F on a second y-axis (axis.twinx()) so you can see the forcing
#
# Figure 3, overshoot: the 2,000- and 1,500-year ramps on the same diagram
# =============================================================================

os.makedirs("figures", exist_ok=True)

(F_on, q_on), (F_mid, q_mid), (F_off, q_off) = equilibrium_branches()
F_crit_now = critical_F()
q0_now = k * alpha * dT0


def draw_branches(axis, branches, color_on="tab:blue", color_off="tab:red", labels=True):
    """Draw the three equilibrium branches on an axis (used by several figures)."""
    (F_a, q_a), (F_b, q_b), (F_c, q_c) = branches
    axis.plot(F_a / Sv, q_a / Sv, color=color_on, lw=10, alpha=0.3,
              label="Stable: thermal (on)" if labels else None)
    axis.plot(F_c / Sv, q_c / Sv, color=color_off, lw=10, alpha=0.3,
              label="Stable: haline (off)" if labels else None)
    axis.plot(F_b / Sv, q_b / Sv, "k--", lw=3, label="Unstable" if labels else None)


# Figure 1: the hysteresis diagram
fig, axis = plt.subplots(figsize=(16, 8))
draw_branches(axis, equilibrium_branches())
n = n_years
axis.plot(F_series[:n] / Sv, q_series[:n] / Sv, color="tab:orange", lw=3, label="Model run, F increasing")
axis.plot(F_series[n:] / Sv, q_series[n:] / Sv, color="tab:green", lw=3, label="Model run, F decreasing")
axis.axhline(0, color="grey", lw=1)
axis.axvline(F_obs / Sv, color="grey", lw=2, ls=":", label="Today (F_obs)")
axis.plot(F_crit_now / Sv, q0_now / 2 / Sv, "ko", ms=14)
axis.plot(0, 0, "ko", ms=14)
axis.annotate("Collapse", (F_crit_now / Sv, q0_now / 2 / Sv), xytext=(15, 10),
              textcoords="offset points", fontsize=20)
axis.annotate("Recovery", (0, 0), xytext=(-125, -35), textcoords="offset points", fontsize=20)
axis.set_xlim(F_min / Sv, F_max / Sv)
axis.set_ylim(-10, 25)
axis.set_xlabel("Freshwater forcing F (Sv)")
axis.set_ylabel("Overturning q (Sv)")
axis.legend(fontsize=16, loc="upper right")
fig.tight_layout()
fig.savefig("figures/stommel_hysteresis.png", dpi=300, bbox_inches="tight")

# Figure 2: time series of the slow ramp
t_kyr = np.arange(len(F_series)) / 1000
fig, axis = plt.subplots(figsize=(16, 8))
axis.plot(t_kyr, q_series / Sv, color="tab:blue", lw=4, label="Overturning q")
axis.axhline(0, color="grey", lw=1)
axis.set_xlabel("Time (kyr)")
axis.set_ylabel("Overturning q (Sv)")
axis.set_ylim(-8, 24)
axis2 = axis.twinx()
axis2.plot(t_kyr, F_series / Sv, color="black", lw=2, ls="--", label="Freshwater forcing F")
axis2.set_ylabel("Freshwater forcing F (Sv)")
axis2.tick_params(labelsize=20)
axis2.set_ylim(-0.3, 1.2)          # F = 0 lines up with q = 0
lines = axis.get_lines()[:1] + axis2.get_lines()
axis.legend(lines, [line.get_label() for line in lines], fontsize=18,
            loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig("figures/stommel_timeseries.png", dpi=300, bbox_inches="tight")

# Figure 3: overshoot. Fast ramps on the hysteresis diagram
fig, axis = plt.subplots(figsize=(16, 8))
draw_branches(axis, equilibrium_branches())
for n_fast, color in [(2000, "tab:purple"), (1500, "tab:olive")]:
    F_fast, q_fast = fast_runs[n_fast]
    axis.plot(F_fast / Sv, q_fast / Sv, color=color, lw=3,
              label=f"{n_fast:,} years each way")
axis.axhline(0, color="grey", lw=1)
axis.axvline(F_crit_now / Sv, color="grey", lw=2, ls=":", label="F_crit")
axis.set_xlim(F_min / Sv, F_max / Sv)
axis.set_ylim(-10, 25)
axis.set_xlabel("Freshwater forcing F (Sv)")
axis.set_ylabel("Overturning q (Sv)")
axis.legend(fontsize=16, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig("figures/stommel_overshoot.png", dpi=300, bbox_inches="tight")


# =============================================================================
# 10. LINKING dT TO WARMING
#
# Warming should change dT. In eleven climate models given rising CO2, the AMOC
# weakened mainly because of changes in surface HEAT flux rather than freshwater
# flux (Gregory et al. 2005). In this box model, that shows up as dT shrinking.
#
# How much warming: each doubling of CO2 adds roughly the same warming, because
# CO2's effect grows with the logarithm of its concentration. The IPCC's best
# estimate is S = 3 K per doubling (likely range 2.5 to 4 K), so
#     global warming from today = S * log2(ppm / 426.10)
#
# The catch: that is ONE global temperature change. Stommel's dT is a
# DIFFERENCE between low and high latitudes. If everywhere warmed by the same amount, dT would not change at
# all. What changes dT is that high latitudes warm faster: polar amplification.
#   - The Arctic has warmed nearly four times faster than the globe since 1979
#     (Rantanen et al. 2022). Earlier estimates said about twice as fast.
#   - Your polar box is the subpolar North Atlantic and Nordic Seas, not the
#     whole Arctic, so the factor there is uncertain. Make it a parameter A:
#     start with A = 2 and test 1.5 to 4.
#
# Simplest link: the tropics warm by about the global amount and the polar box
# by A times it, so the difference shrinks by (A - 1) times the global warming.
#
# Reference point: k, q_obs and F_obs are TODAY's observations, so measure
# warming from today (426.10 ppm), not from 280 ppm.
# =============================================================================

A = 2.0     # polar amplification factor for the polar box (reasons above)

def warming_ipcc(ppm, S=3.0):
    """
    Warming relative to today (K) if every doubling of CO2 gives S degrees.
    S = 3.0 is the IPCC AR6 best estimate (likely range 2.5 to 4).
    Works on a single number or an array.
    280 ppm gives a NEGATIVE value (cooler than today). That's fine.
    """
    return S * np.log2(np.asarray(ppm) / 426.10)


def dT_from_warming(dT_now, warming, A):
    """
    Return the new equator - pole difference after `warming` K of global
    warming, using the simple link above.

    CHECKPOINT: dT_from_warming(20, 1.0, 2) should be 19.0
    """
    return dT_now - (A - 1) * warming


def F_from_warming(F_now, warming):
    """
    OPTIONAL. Warmer air holds about 7% more water vapour per K
    (Clausius-Clapeyron), and when averaged over latitude bands the pattern of
    evaporation minus precipitation strengthens at about that rate
    (Held & Soden 2006). So return F_now * (1 + 0.07 * warming).

    CHECKPOINT: F_from_warming(0.37 * Sv, 1.0) / Sv should be about 0.396
    """
    return F_now * (1 + 0.07 * warming)


# EXPERIMENTS
#   a) For each CO2 level: new dT, then critical_F(new dT). Keep k fixed: it
#      describes the basin, not the climate. Before running it, use your
#      F_scale formula to predict how F_crit depends on dT.
#      CHECKPOINTS (A = 2):  1 K of warming -> dT = 19 K -> F_crit ~ 0.653 Sv
#                            2 K of warming -> dT = 18 K -> F_crit ~ 0.586 Sv
#
#   b) Plot equilibrium_branches(dT) for each CO2 level on one figure, with a
#      vertical line at F_obs (or at F_from_warming). Warming does two things
#      here: it moves the cliff, and (with F_from_warming) it moves you.
#      Watch the gap between them.
#      CHECKPOINT: today the gap is ~0.35 Sv. With A = 2, 2 K of warming and
#      F rising 7% per K, it shrinks to ~0.16 Sv.
#
#   c) Climate sensitivity: run (a) with S = 2.5, 3 and 4 K per doubling, the
#      IPCC likely range. The CO2 levels include 1135 ppm, where the highest
#      emission scenario (SSP5-8.5) reaches by 2100 (Meinshausen et al. 2020).
#
#   d) HARDER: make it time-dependent. A CO2 path -> warming(t) -> dT(t) and
#      F(t) -> run_model with dT changing every step. run_model will need to
#      accept a dT series as well as an F series.
#
#   e) Greenland meltwater: how much EXTRA melt tips the AMOC at each CO2
#      level? Uses critical_melt() and a slow meltwater ramp (code below).
#      CHECKPOINTS (A = 2, 3 K per doubling): about 0.71 Sv today,
#      0.48 Sv at 560 ppm, 0.15 Sv at 850 ppm.


print("Checkpoints: dT_from_warming(20, 1, 2) =", dT_from_warming(20, 1.0, 2),
      "| F_from_warming(0.37 Sv, 1 K) =", round(F_from_warming(0.37 * Sv, 1.0) / Sv, 3), "Sv")


def warming_table(warming, label):
    """Experiments a and c: print dT, F_crit, F and the gap for each CO2 level."""
    print()
    print(label, "(A =", A, ")")
    print(f"{'ppm':>7} {'warming':>8} {'dT':>6} {'F_crit':>7} {'F':>6} {'gap':>7} {'H_crit':>7}")
    for ppm, w in warming.items():
        dT_new = dT_from_warming(dT0, w, A)
        F_c = critical_F(dT_new)
        F_new = F_from_warming(F_obs, w)
        H_c = critical_melt(dT_new, F_new)
        print(f"{ppm:7.1f} {w:8.2f} {dT_new:6.2f} {F_c / Sv:7.3f} {F_new / Sv:6.3f} "
              f"{(F_c - F_new) / Sv:7.3f} {H_c / Sv:7.3f}")


co2_levels = [280.0, 426.10, 560.0, 850.0, 1135.0]

# Experiments a and c: one table per climate sensitivity
for S in [2.5, 3.0, 4.0]:
    warming_S = {ppm: float(warming_ipcc(ppm, S)) for ppm in co2_levels}
    warming_table(warming_S, f"{S} K per doubling")
print("(A negative gap means the 'on' state no longer exists at that CO2 level:")
print(" the circulation collapses even with no extra meltwater.)")

# The figures below use the IPCC best estimate, 3 K per doubling
warming_3K = {ppm: float(warming_ipcc(ppm)) for ppm in co2_levels}

# Experiment b: the equilibrium branches move as CO2 rises (3 K per doubling)
fig, axis = plt.subplots(figsize=(16, 8))
for ppm, color in [(426.10, "tab:blue"), (560.0, "tab:orange"), (850.0, "tab:red")]:
    w = warming_3K[ppm]
    dT_new = dT_from_warming(dT0, w, A)
    (F_a, q_a), (F_b, q_b), (F_c, q_c) = equilibrium_branches(dT_new)
    axis.plot(F_a / Sv, q_a / Sv, color=color, lw=4, label=f"{ppm:.0f} ppm (dT = {dT_new:.1f} K)")
    axis.plot(F_b / Sv, q_b / Sv, color=color, lw=2, ls="--")
    axis.plot(F_c / Sv, q_c / Sv, color=color, lw=4)
    axis.axvline(F_from_warming(F_obs, w) / Sv, color=color, lw=2, ls=":")
axis.axhline(0, color="grey", lw=1)
axis.set_xlim(-0.2, 1.0)
axis.set_ylim(-10, 25)
axis.set_xlabel("Freshwater forcing F (Sv)")
axis.set_ylabel("Overturning q (Sv)")
axis.legend(fontsize=16, loc="upper right", title="Solid: stable, dashed: unstable,\ndotted: F at that CO2",
            title_fontsize=14)
fig.tight_layout()
fig.savefig("figures/stommel_warming_branches.png", dpi=300, bbox_inches="tight")

# Experiment d: time-dependent run. CO2 rises from today to 850 ppm over
# 150 years, then stays there. dT and F follow the warming straight away,
# which is a big simplification: the real ocean takes centuries to warm.
n_run = 3000
ppm_path = np.full(n_run, 850.0)
ppm_path[:150] = np.linspace(426.10, 850.0, 150)
warming_path = warming_ipcc(ppm_path)
F_path = F_from_warming(F_obs, warming_path)
dS_now = x_now * alpha * dT0 / beta

fig, axis = plt.subplots(figsize=(16, 8))
for A_test, color in [(1.0, "tab:blue"), (2.0, "tab:orange"), (3.0, "tab:red")]:
    dT_path = dT_from_warming(dT0, warming_path, A_test)
    q_path, dS_path = run_model(dS_now, F_path, dt, dT=dT_path)
    print(f"Time-dependent run, A = {A_test}: q after {n_run} years = {q_path[-1] / Sv:.1f} Sv")
    axis.plot(np.arange(n_run), q_path / Sv, color=color, lw=4, label=f"A = {A_test:.0f}")
axis.axhline(0, color="grey", lw=1)
axis.set_xlabel("Years from today")
axis.set_ylabel("Overturning q (Sv)")
axis.legend(fontsize=18, title="Polar amplification", title_fontsize=16)
fig.tight_layout()
fig.savefig("figures/stommel_warming_timeseries.png", dpi=300, bbox_inches="tight")

# Experiment e: GREENLAND MELTWATER. At each CO2 level, let the ocean settle in
# that climate, then slowly add extra meltwater H (0 -> 1 Sv over 20,000 years)
# and take it away again. This is the "hosing" experiment climate modellers
# run, done here with meltwater instead of F.
print()
print("Greenland meltwater today: about", round(H_greenland / Sv, 4), "Sv;",
      "all Arctic and North Atlantic land ice: about", round(H_land_ice / Sv, 2), "Sv")

n_hose = 20000
H_ramp = make_ramp(0.0, 1.0 * Sv, n_hose)

fig, axis = plt.subplots(figsize=(16, 8))
for ppm, color in [(426.10, "tab:blue"), (560.0, "tab:orange"), (850.0, "tab:red")]:
    w = warming_3K[ppm]
    dT_new = dT_from_warming(dT0, w, A)
    F_new = F_from_warming(F_obs, w)

    # settle into this climate first (5000 years, no extra melt)
    q_settle, dS_settle = run_model(dS_now, np.full(5000, F_new), dt, dT=dT_new)

    # then the meltwater ramp
    q_hose, dS_hose = run_model(dS_settle[-1], np.full(len(H_ramp), F_new), dt, dT=dT_new, H=H_ramp)

    print(f"{ppm:.0f} ppm: critical extra melt (steady state) = {critical_melt(dT_new, F_new) / Sv:.3f} Sv")
    print("   during the ramp: ", end="")
    find_flip(q_hose, H_ramp, n_hose, label="H")

    axis.plot(H_ramp[:n_hose] / Sv, q_hose[:n_hose] / Sv, color=color, lw=4,
              label=f"{ppm:.0f} ppm, melt increasing")
    axis.plot(H_ramp[n_hose:] / Sv, q_hose[n_hose:] / Sv, color=color, lw=2, ls="--",
              label=f"{ppm:.0f} ppm, melt decreasing")

axis.axvline(H_greenland / Sv, color="black", lw=2, ls=":", label="Greenland melt today")
axis.axvline(H_land_ice / Sv, color="grey", lw=2, ls=":", label="All land ice today")
axis.axhline(0, color="grey", lw=1)
axis.set_xlim(0, 1.0)
axis.set_xlabel("Extra meltwater H (Sv)")
axis.set_ylabel("Overturning q (Sv)")
axis.legend(fontsize=14, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig("figures/stommel_meltwater.png", dpi=300, bbox_inches="tight")


# =============================================================================
# 10f. EARLY WARNING SIGNALS
#
# Ditlevsen & Ditlevsen (2023) predict an AMOC collapse from the WAY the
# circulation fluctuates, not from its physics. As a system nears a tipping
# point it recovers more and more slowly from random knocks ("critical slowing
# down"), so its variance and its year-to-year autocorrelation both rise.
#
# Here we test that idea inside our own model. Add random year-to-year noise to
# F, run the slow ramp towards F_crit, and measure the variance and the
# autocorrelation of q in rolling windows. The model has no noise anywhere else,
# so this is the only experiment where those signals exist.
#
# Why it should work here: near the "on" branch, a small change in x decays at
#     rate r = (2 * q0 / V) * (1 - 2x)
# which is the slope of x(1 - x) from step 4. At the tipping point x = 1/2, so
# r = 0: the circulation stops recovering at all.
#
# The noise size is a choice: 0.1 Sv year to year, well inside the +-0.20 Sv
# spread of the RAPID freshwater measurements (McDonagh et al. 2015).
# =============================================================================

sigma_F = 0.1 * Sv          # size of the year-to-year noise in F
window = 2000               # rolling window (years), many recovery times long
step = 100                  # move the window 100 years at a time
n_runs = 20                 # number of noisy runs (different random noise)

# Why so long a window? A window only holds a few independent "wiggles" if the
# recovery time is a big fraction of it, so short windows underestimate both
# signals, and the shortfall grows as recovery slows down near the tipping
# point. Try window = 1000 and compare with the theory curve.


def rolling_ews(series, window, step):
    """
    Return (centres, variances, autocorrelations) of a time series, measured in
    rolling windows. Each window has its linear trend removed first, so that the
    slow ramp itself doesn't count as variability (as Ditlevsen & Ditlevsen do).
    """
    centres, variances, autocorrs = [], [], []
    for start in range(0, len(series) - window + 1, step):
        chunk = series[start:start + window]
        t = np.arange(window)
        resid = chunk - np.polyval(np.polyfit(t, chunk, 1), t)
        variances.append(np.var(resid))
        autocorrs.append(np.corrcoef(resid[:-1], resid[1:])[0, 1])
        centres.append(start + window // 2)
    return np.array(centres), np.array(variances), np.array(autocorrs)


def ews_theory(F, dT=dT0):
    """
    What the linear theory predicts on the "on" branch at forcing F:
    the recovery time (years) and the variance of q (m^3/s)^2 for noise sigma_F.
    """
    F_scale = k * (alpha * dT)**2 / (S0 * beta)
    q0 = k * alpha * dT
    x = (1 - np.sqrt(1 - 4 * F / F_scale)) / 2      # the "on" equilibrium
    r = (2 * q0 / V) * (1 - 2 * x)                   # recovery rate (1/s)
    rho = np.exp(-r * dt)                            # lag-1 autocorrelation
    kick = k * beta * dt * 2 * S0 * sigma_F / V      # q change from one year's noise
    variance = kick**2 / (1 - rho**2)
    return 1 / r / year, variance


F_up = np.linspace(F_min, F_max, n_years)
q_fold = k * alpha * dT0 / 2          # q at the tipping point (q0/2, about 10 Sv)

# Run the same slow ramp n_runs times, each with different random noise.
# Stop each analysis once q has fallen past q_fold: after that the collapse
# itself is under way.
runs = []
for seed in range(n_runs):
    rng = np.random.default_rng(seed)               # fixed seeds, so it's repeatable
    F_noisy = F_up + rng.normal(0, sigma_F, n_years)
    q_noisy, dS_noisy = run_model(dS_start, F_noisy, dt)
    i_tip = np.argmax(q_noisy < q_fold)
    centres, var_q, ac_q = rolling_ews(q_noisy[:i_tip], window, step)
    recovery_time = -1 / np.log(np.clip(ac_q, 1e-6, 1 - 1e-9))   # years
    runs.append((q_noisy, F_up[centres], var_q, recovery_time))

# Average the runs on a common F grid
F_grid = np.linspace(max(r[1][0] for r in runs), min(r[1][-1] for r in runs), 200)
var_mean = np.mean([np.interp(F_grid, r[1], r[2]) for r in runs], axis=0)
tau_mean = np.mean([np.interp(F_grid, r[1], r[3]) for r in runs], axis=0)
tau_theory_grid, var_theory_grid = ews_theory(F_grid)

q_one, F_one, var_one, tau_one = runs[0]
print()
print("Early warning signals (noise", round(sigma_F / Sv, 2), "Sv,", window, "-year windows):")
print("   one run: variance", f"{var_one[0] / Sv**2:.1e}", "->", f"{var_one[-1] / Sv**2:.1e}", "Sv^2,",
      "recovery time", round(tau_one[0]), "->", round(tau_one[-1]), "years")
print("   average of", n_runs, "runs: variance", f"{var_mean[0] / Sv**2:.1e}", "->",
      f"{var_mean[-1] / Sv**2:.1e}", "Sv^2,", "recovery time", round(tau_mean[0]), "->",
      round(tau_mean[-1]), "years")
print("   measured / theory at the start and end:",
      round(var_mean[0] / var_theory_grid[0], 2), "and", round(var_mean[-1] / var_theory_grid[-1], 2))

F_theory = np.linspace(F_min, 0.999 * critical_F(), 400)
tau_theory, var_theory = ews_theory(F_theory)

fig, axes = plt.subplots(3, 1, figsize=(16, 15), sharex=True)

axes[0].plot(F_up / Sv, q_one / Sv, color="tab:blue", lw=1.5, label="One model run with noise")
axes[0].plot(F_on / Sv, q_on / Sv, color="black", lw=2, ls="--", label="Stable branch (no noise)")
axes[0].set_ylabel("q (Sv)")
axes[0].set_ylim(-8, 25)
axes[0].legend(fontsize=16, loc="lower left")

for i, (q_r, F_r, var_r, tau_r) in enumerate(runs):
    axes[1].plot(F_r / Sv, var_r / Sv**2, color="grey", lw=1, alpha=0.3,
                 label=f"Each of {n_runs} runs" if i == 0 else None)
    axes[2].plot(F_r / Sv, tau_r, color="grey", lw=1, alpha=0.3,
                 label=f"Each of {n_runs} runs" if i == 0 else None)

axes[1].plot(F_one / Sv, var_one / Sv**2, color="tab:red", lw=2, label="The run shown above")
axes[1].plot(F_grid / Sv, var_mean / Sv**2, color="darkred", lw=4, label="Average of all runs")
axes[1].plot(F_theory / Sv, var_theory / Sv**2, color="black", lw=2, ls="--", label="Linear theory")
axes[1].set_ylabel("Variance of q (Sv$^2$)")
axes[1].set_yscale("log")
axes[1].legend(fontsize=14, loc="upper left", ncol=2)

axes[2].plot(F_one / Sv, tau_one, color="tab:purple", lw=2, label="The run shown above")
axes[2].plot(F_grid / Sv, tau_mean, color="indigo", lw=4, label="Average of all runs")
axes[2].plot(F_theory / Sv, tau_theory, color="black", lw=2, ls="--", label="Linear theory")
axes[2].set_ylabel("Recovery time (years)")
axes[2].set_yscale("log")
axes[2].set_xlabel("Freshwater forcing F (Sv)")
axes[2].legend(fontsize=14, loc="upper left", ncol=2)

for a in axes:
    a.axvline(critical_F() / Sv, color="grey", lw=2, ls=":")
axes[0].text(critical_F() / Sv + 0.01, 20, "F_crit", fontsize=18, color="grey")
axes[2].set_xlim(F_min / Sv, F_max / Sv)
fig.tight_layout()
fig.savefig("figures/stommel_early_warning.png", dpi=300, bbox_inches="tight")

plt.show()


# =============================================================================
# 11. LIMITATIONS
#
# Physics the model leaves out
#   - The Southern Ocean and the Pacific. Winds around Antarctica pull deep
#     water up and help drive the overturning (Gnanadesikan 1999). In 34 CMIP6
#     models pushed to extremes, that upwelling kept a weakened AMOC going in
#     every case (Baker et al. 2025). Here, q can fall to zero and reverse with
#     nothing to stop it.
#   - The other hemisphere. Rooth (1982) extended the boxes from pole to pole.
#   - Ocean temperature responding to the flow. Holding dT fixed removes
#     Stommel's thermal feedback: a weaker flow carries less heat north, the
#     pole cools, and that should push the flow back up. The real subpolar
#     North Atlantic has cooled while the globe warmed (the "warming hole"),
#     which is linked to the AMOC slowing. But the cooling also changes how
#     much heat the ocean loses to the air, which can weaken the AMOC further
#     (Li et al. 2025), so even the sign of the net effect is debated.
#     Letting T relax towards an atmospheric target, instead of fixing dT,
#     gives you Stommel's original model.
#   - Salt carried by gyres and eddies, not only by the overturning. How
#     strong the gyres are changes whether two states exist at all
#     (Longworth et al. 2005).
#   - A linear equation of state with constant alpha. Real alpha is much
#     smaller in cold water, and seawater density is not linear.
#   - Meltwater spread evenly over the polar box. Real Greenland melt enters
#     around the coast and much of it is steered towards the Labrador Sea, where
#     deep convection happens, so its effect could be larger or smaller than a
#     box-average suggests. Today's melt is also already partly inside F_obs.
#   - Noise. The real AMOC swings a lot: RAPID has seen 10-day values from
#     about -4 to 32 Sv. Random kicks can cause a flip before the threshold is
#     reached (Timmermann & Lohmann 2000). Only experiment 10f adds noise, and
#     only to F; the real AMOC is also pushed around by winds and eddies.
#
# The early warning signals (step 10f)
#   - They only work if the system really is drifting slowly towards a tipping
#     point of this kind. The rolling windows also need many recovery times of
#     data: here 1000 years, far longer than the real AMOC record.
#   - Turning the signals into a tipping DATE, as Ditlevsen & Ditlevsen do, means
#     assuming the drift continues at a steady rate. Ben-Yami et al. (2024) found
#     the predicted AMOC tipping year moved from 2050 to 8065 depending on the
#     data and fingerprint used.
#
# Things to be careful about with the numbers
#   - The thresholds depend on the parameters. Rahmstorf et al. (2005) found
#     loop widths of 0.2 to 0.5 Sv across eleven models, so treat F_crit as
#     illustrative, not as a prediction.
#   - The ramp is slow (quasi-static). Real forcing is fast, and the rate itself
#     matters (Alkhayuon et al. 2019). Your 2,000-year ramp test shows why.
#   - The calibration uses measurements at 26.5N, while the box model has no
#     latitude. The AMOC is also weakening, so "today" is a moving target.
#
# The warming link (step 10)
#   - Warming comes from a simple formula (S degrees per CO2 doubling) and is
#     applied straight away. The real ocean takes centuries to warm, and S
#     itself is uncertain (likely 2.5 to 4 K).
#   - The polar amplification factor A is assumed, not calculated.
#   - The simple link says warming moves the cliff closer. But in Wood et al.'s
#     (2019) calibrated box model, an EQUILIBRATED doubled-CO2 climate needed
#     MORE freshwater to tip, because other properties of the ocean change too.
#     Changing dT alone may be too simple. That is worth discussing in your
#     write-up.
# =============================================================================


# =============================================================================
# 12. REFERENCES
#
# Background
#   Stommel, H. (1961). Thermohaline convection with two stable regimes of
#     flow. Tellus 13, 224-230.
#   Marotzke, J. (2026). Stommel's 1961 Tellus paper on thermohaline
#     circulation stability: curious early history and lasting legacy.
#     Tellus 79(1), 126-135. doi:10.16993/tellus.4175
#   Max Planck Institute for Meteorology (13 July 2026). A journey through the
#     reception history of a key oceanographic publication. (URL at top)
#
# Parameters
#   E3SM Omega ocean model documentation: linear equation of state defaults
#     (alpha, beta).
#   IOC, SCOR & IAPSO (2010). TEOS-10, the international thermodynamic
#     equation of seawater (reference salinity).
#   CIA World Factbook: ocean volumes (Atlantic volume).
#   Cessi, P. (1994). A simple box model of stochastically forced thermohaline
#     flow. J. Phys. Oceanogr. 24, 1911-1920.
#   Noory, J. (2025). Temperature induced tipping in a two box ocean
#     circulation model. arXiv:2507.07078 (preprint).
#   McCarthy, G. D. et al. (2015). Measuring the Atlantic meridional
#     overturning circulation at 26N. Prog. Oceanogr. 130, 91-111.
#   McCarthy, G. D. et al. (2025). Signal and noise in the Atlantic meridional
#     overturning circulation at 26N. Geophys. Res. Lett. 52,
#     doi:10.1029/2025GL115055
#   McDonagh, E. L. et al. (2015). Continuous estimate of Atlantic oceanic
#     freshwater flux at 26.5N. J. Climate 28, 8888-8906.
#
# Greenland meltwater
#   Increasing freshwater fluxes from the Greenland Ice Sheet observed from
#     space. Oceanography (The Oceanography Society).
#     https://tos.org/oceanography/article/increasing-freshwater-fluxes-from-the-greenland-ice-sheet-observed-from-space
#   Bamber, J. L. et al. (2018). Land ice freshwater budget of the Arctic and
#     North Atlantic Oceans: 1. Data, methods, and results.
#     J. Geophys. Res. Oceans 123, 1827-1837.
#   Yang, Q. et al. (2016). Recent increases in Arctic freshwater flux affects
#     Labrador Sea convection and Atlantic overturning circulation.
#     Nat. Commun. 7, 10525.
#
# Warming link
#   Gregory, J. M. et al. (2005). A model intercomparison of changes in the
#     Atlantic thermohaline circulation in response to increasing atmospheric
#     CO2 concentration. Geophys. Res. Lett. 32, L12703.
#   Rantanen, M. et al. (2022). The Arctic has warmed nearly four times faster
#     than the globe since 1979. Commun. Earth Environ. 3, 168.
#   Held, I. M. & Soden, B. J. (2006). Robust responses of the hydrological
#     cycle to global warming. J. Climate 19, 5686-5699.
#   IPCC (2021). Climate Change 2021: The Physical Science Basis (AR6 WG1).
#   Meinshausen, M. et al. (2020). The shared socio-economic pathway (SSP)
#     greenhouse gas concentrations and their extensions to 2500.
#     Geosci. Model Dev. 13, 3571-3605.
#
# Literature and limitations
#   Rooth, C. (1982). Hydrology and ocean circulation. Prog. Oceanogr. 11,
#     131-149.
#   Bryan, F. (1986). High-latitude salinity effects and interhemispheric
#     thermohaline circulations. Nature 323, 301-304.
#   Manabe, S. & Stouffer, R. J. (1988). Two stable equilibria of a coupled
#     ocean-atmosphere model. J. Climate 1, 841-866.
#   Gnanadesikan, A. (1999). A simple predictive model for the structure of the
#     oceanic pycnocline. Science 283, 2077-2079.
#   Timmermann, A. & Lohmann, G. (2000). Noise-induced transitions in a
#     simplified model of the thermohaline circulation. J. Phys. Oceanogr. 30,
#     1891-1900.
#   Longworth, H., Marotzke, J. & Stocker, T. F. (2005). Ocean gyres and abrupt
#     change in the thermohaline circulation: a conceptual analysis.
#     J. Climate 18, 2403-2416.
#   Rahmstorf, S. et al. (2005). Thermohaline circulation hysteresis: a model
#     intercomparison. Geophys. Res. Lett. 32, L23605.
#   Liu, W. et al. (2017). Overlooked possibility of a collapsed Atlantic
#     Meridional Overturning Circulation in warming climate. Sci. Adv. 3,
#     e1601666.
#   Wood, R. A. et al. (2019). Observable, low-order dynamical controls on
#     thresholds of the Atlantic meridional overturning circulation.
#     Clim. Dyn. 53, 6815-6834.
#   Alkhayuon, H. et al. (2019). Basin bifurcations, oscillatory instability
#     and rate-induced thresholds for AMOC in a global oceanic box model.
#     arXiv:1901.10111
#   Ditlevsen, P. & Ditlevsen, S. (2023, corrected 2025). Warning of a
#     forthcoming collapse of the Atlantic meridional overturning circulation.
#     Nat. Commun. 14, 4254. (Corrected estimate: 2065, 95% range 2037-2109.)
#   Ben-Yami, M., Morr, A., Bathiany, S. & Boers, N. (2024). Uncertainties too
#     large to predict tipping times of major Earth system components from
#     historical data. Sci. Adv. 10, eadl4841.
#   van Westen, R. M., Kliphuis, M. & Dijkstra, H. A. (2024). Physics-based
#     early warning signal shows that AMOC is on tipping course.
#     Sci. Adv. 10, eadk1189.
#   Baker, J. A. et al. (2025). Continued Atlantic overturning circulation even
#     under climate extremes. Nature 638, 987-994.
#   Drijfhout, S. et al. (2025). Shutdown of northern Atlantic overturning
#     after 2100 following deep mixing collapse in CMIP6 projections.
#     Environ. Res. Lett. 20, 094062.
#   Li, Q. et al. (2025). Roles of the atmosphere and ocean in the projected
#     North Atlantic warming hole.
# =============================================================================