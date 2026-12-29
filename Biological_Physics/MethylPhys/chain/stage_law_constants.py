"""IAM's Law for the cell: every derived constant, COMPUTED from the inputs below by the law's own equations.
GENERATED from IAM's private derivation record (its law nodes; fingerprint d7a3a470b8c3c7ce). Do not edit by hand: the chain's physics audit refuses a
module that differs from the database, and any law value typed anywhere else in the chain. Change the database; regenerate.

INPUTS (measured or established, with sources):
  ATLAS_TERM_LAW 1  (band 0.9746-1.0132)  [MEASURED BY ROLE (the atlas laboratory's term on held calls; consistent with 1)] Measured on the atlas laboratory's own libraries, one per cell type (73), each read as its own type on Atlas_IAMCell v3 through the counter's exact expectation on held-only molecules (every call at a CpG the cell holds): counted over expected isolated losses, median 0.9916, 95 % 0.9746 to 1.0132 by bootstrap over types. Consistent with 1, so the law's value 1 is used; this measurement is its check. Other laboratories carry their own measured term on held calls.
  DG_ATP     54000 J/mol (band 53500-61700)  [MEASURED] in-cell free energy of ATP hydrolysis: Nelson and Cox, Lehninger Principles of Biochemistry (2017); band measured in tissue (Front Physiol 2021, 10.3389/fphys.2021.658997; Iotti et al. 2005 BBA); CANON dG_ATP
  KAPPA_POOLED 0.806  (band 0.693-0.943)  [MEASURED BY ROLE (pooled, for cells without their own)] kappa by the chain's recipe, pooled over the atlas cell types with their own bare-side reading (0.693-0.943); used only for a cell absent from the Bare_Side reference, and then flagged
  K_B        1.380649e-23 J/K  [ESTABLISHED] exact SI constant (2019 redefinition); defines the kelvin
  N_A        6.02214076e+23 1/mol  [ESTABLISHED] exact SI constant (2019 redefinition)
  SD_PERSON_LND_BARE 0.08028 ln D  [MEASURED BY ROLE (person-to-person width of ln D, bare side)] within-type sd of ln D over the atlas's purified libraries (purity >= 0.85, cord blood excluded; healthy_bare_side_v1.json): the bare side's part 2 of the operating range, measured once
  SD_PERSON_LN_HELD 0.04 ln (band 0.013-0.079)  [MEASURED BY ROLE] within-type width of ln(law reading) over 49 purity-cleaned libraries in 14 types, one number for every type (per-type 0.013-0.079); person-to-person operating variation, measured once (long form 1e.15)
  SD_PERSON_LN_HELD_ONLY 0.051 ln  [MEASURED BY ROLE] within-type width of ln(held-only maintenance reading) over the atlas laboratory's 173 stored held-only readings (148 libraries in columns of 2 or more, 83 donors); the person's share of it stays the derived 1/6
  T_CELL     310.15 K  [MEASURED] 37 C, mammalian body temperature; CANON T_cell

EQUATIONS (in order; each with its tag and references):
  M            = DG_ATP / (N_A * K_B * T_CELL)          [DERIVED] one ATP's drive in thermal kicks at the cell's temperature (book p1_02 (the M number); record eq:M)
  FLOOR        = 1 / (1 + exp(M))                       [DERIVED] the least error one ATP can buy against thermal kicks: a record held by the landscape alone (book p6_02; record eq:FLOOR)
  W            = 2 * M                                  [DERIVED] the work per restore: one methyl transfer, one SAM, two ATP equivalents (adenylate kinase at equilibrium) (book p6_08 sec:middle_candidate; record eq:W)
  G_OVER_F     = (W / 2) / (1 - (1 - exp(-W)) / W)      [DERIVED] restore-to-loss odds of a driven passage: undriven over driven first-passage time (the slow-write rule) (book p6_08 eq:middle_passage; record eq:G_OVER_F)
  EPS_LAW      = 1 / (1 + G_OVER_F)                     [DERIVED] the law's steady-state maintenance error per site before active demethylation (TET) (book p6_08 sec:middle_candidate; record eq:EPS_LAW)
  E_HOLD       = log(G_OVER_F)                          [DERIVED] energy held per mark, the maintained hold (the reference point) (book p6_08 sec:middle_candidate; record eq:E_HOLD)
  PHI          = E_HOLD / M                             [DERIVED] the share of each ATP delivered as hold (book p6_08 sec:middle_candidate; record eq:PHI)
  PHI_COMPACT  = log(M) / M                             [DERIVED (approximation)] the strong-push compact form of PHI, within 1 %; printed beside PHI, never instead (book p6_08 (the same rule as a slow write); record eq:PHI_COMPACT)
  Q_CELL       = (1 + 1 / G_OVER_F) / 3                 [DERIVED given the IAM identification] the restore balance for one restore, (1 + lost/held)/3 (book p4_15a; record eq:Q_CELL)
  N_TYPICAL    = 2 * PHI                                [NUMERICAL AGREEMENT (Q_CELL (1 - L) at the typical cell)] the domain law's amount at the typical cell, 0.2928 kT per e-fold of looseness. The amount's rule is Q_CELL (1 - L) (derived, met blind); 2 PHI is its value at the typical loose share L = 0.16, a numerical agreement, not an identity. The 2 is not the CpG pair: each strand is restored by its own transfer (book p6_08 (positions); record eq:N_TYPICAL)
  BALANCE_AT_FLOOR = (1 + exp(-M)) / 3                      [DERIVED] the floor in balance units (Q - 1/3 = e^(-E/kT)/3) (book p4_15a; record eq:BALANCE_AT_FLOOR)
  BALANCE_AT_COIN_FLIP = 2 / 3                                  [DERIVED] a sudden write: one restore per loss, the coin flip (book p4_15a; record eq:BALANCE_AT_COIN_FLIP)
  PUMP_CEILING = 1 / 3                                  [DERIVED] a paid pump keeps at most 1/3 of what it pays (book p6_02; record eq:PUMP_CEILING)
  PERSON_SHARE = PUMP_CEILING / 2                       [DERIVED] the share of the person-to-person variance that a person carries across all their cell types (the dyad: half a settled record times the pump's third) (book p6_02; record eq:PERSON_SHARE)
  CEILING_EPS  = 1 / 2                                  [DERIVED] the full surface: every identity site at a coin flip (book p6_06_gauge; record eq:CEILING_EPS)
  DEDW_2M      = 1 / W - ((1 - exp(-W) - W * exp(-W)) / W ** 2) / (1 - (1 - exp(-W)) / W) [DERIVED] how much held energy one more kick of drive buys at the maintained hold (slope of the slow-write rule) (book p6_08 sec:iama_unwritten; record eq:DEDW_2M)
  DE_DC        = M * DEDW_2M                            [DERIVED] held energy per ATP of drive at the maintained hold (0.488 kT per ATP) (book p6_08 sec:iama_unwritten; record eq:DE_DC)
  DRIVE_COEF   = Q_CELL / DE_DC                         [DERIVED given the IAM identification] link 2, ATP equivalents per restore lost per e-fold of domain looseness, per unit of (1 - L); a sample's slope is -DRIVE_COEF (1 - L). The slope of the slow-write rule is taken at the cell's drive w = 2M, so this is the local slope there; a reading far from 2M needs the slope at its own drive (book p6_08 sec:iama_unwritten; record eq:DRIVE_COEF)
  L_STAR       = exp(-1)                                [DERIVED] the domain law's intercept, the stationary point of the looseness term n kT l ln l (E_hold = E_law - n ln(e l_dom)) (book p6_08 sec:iama_positions (intercept) and sec:iama_unwritten; record eq:L_STAR)
  LND_LEVEL    = log(G_OVER_F) + 1                      [DERIVED] the bare level at l* = 1/e less the sample's own bare amount, ln D(l*) - n_b; E_law from M plus the looseness term's gradient d(l ln l)/dl = 1 at a fully loose domain (book p6_08 sec:iama_unwritten; record eq:LND_LEVEL)
"""
from math import exp, log

DATABASE_FINGERPRINT = 'd7a3a470b8c3c7ce'

ATLAS_TERM_LAW = 1.0
DG_ATP = 54000.0
KAPPA_POOLED = 0.806
K_B = 1.380649e-23
N_A = 6.02214076e+23
SD_PERSON_LND_BARE = 0.08028
SD_PERSON_LN_HELD = 0.04
SD_PERSON_LN_HELD_ONLY = 0.051
T_CELL = 310.15
ATLAS_TERM_LAW_BAND = (0.9746, 1.0132)
DG_ATP_BAND = (53500.0, 61700.0)
KAPPA_POOLED_BAND = (0.693, 0.943)
SD_PERSON_LN_HELD_BAND = (0.013, 0.079)
INPUTS = dict(ATLAS_TERM_LAW=ATLAS_TERM_LAW, DG_ATP=DG_ATP, KAPPA_POOLED=KAPPA_POOLED, K_B=K_B, N_A=N_A, SD_PERSON_LND_BARE=SD_PERSON_LND_BARE, SD_PERSON_LN_HELD=SD_PERSON_LN_HELD, SD_PERSON_LN_HELD_ONLY=SD_PERSON_LN_HELD_ONLY, T_CELL=T_CELL)

def law(**inputs):
    """Every derived quantity from the inputs (defaults: the values above). Call with e.g. DG_ATP=57100.0 for another ATP free energy."""
    v = dict(INPUTS); v.update(inputs)
    ATLAS_TERM_LAW, DG_ATP, KAPPA_POOLED, K_B, N_A, SD_PERSON_LND_BARE, SD_PERSON_LN_HELD, SD_PERSON_LN_HELD_ONLY, T_CELL = v['ATLAS_TERM_LAW'], v['DG_ATP'], v['KAPPA_POOLED'], v['K_B'], v['N_A'], v['SD_PERSON_LND_BARE'], v['SD_PERSON_LN_HELD'], v['SD_PERSON_LN_HELD_ONLY'], v['T_CELL']
    M = DG_ATP / (N_A * K_B * T_CELL)
    FLOOR = 1 / (1 + exp(M))
    W = 2 * M
    G_OVER_F = (W / 2) / (1 - (1 - exp(-W)) / W)
    EPS_LAW = 1 / (1 + G_OVER_F)
    E_HOLD = log(G_OVER_F)
    PHI = E_HOLD / M
    PHI_COMPACT = log(M) / M
    Q_CELL = (1 + 1 / G_OVER_F) / 3
    N_TYPICAL = 2 * PHI
    BALANCE_AT_FLOOR = (1 + exp(-M)) / 3
    BALANCE_AT_COIN_FLIP = 2 / 3
    PUMP_CEILING = 1 / 3
    PERSON_SHARE = PUMP_CEILING / 2
    CEILING_EPS = 1 / 2
    DEDW_2M = 1 / W - ((1 - exp(-W) - W * exp(-W)) / W ** 2) / (1 - (1 - exp(-W)) / W)
    DE_DC = M * DEDW_2M
    DRIVE_COEF = Q_CELL / DE_DC
    L_STAR = exp(-1)
    LND_LEVEL = log(G_OVER_F) + 1
    return dict(M=M, FLOOR=FLOOR, W=W, G_OVER_F=G_OVER_F, EPS_LAW=EPS_LAW, E_HOLD=E_HOLD, PHI=PHI, PHI_COMPACT=PHI_COMPACT, Q_CELL=Q_CELL, N_TYPICAL=N_TYPICAL, BALANCE_AT_FLOOR=BALANCE_AT_FLOOR, BALANCE_AT_COIN_FLIP=BALANCE_AT_COIN_FLIP, PUMP_CEILING=PUMP_CEILING, PERSON_SHARE=PERSON_SHARE, CEILING_EPS=CEILING_EPS, DEDW_2M=DEDW_2M, DE_DC=DE_DC, DRIVE_COEF=DRIVE_COEF, L_STAR=L_STAR, LND_LEVEL=LND_LEVEL)

_L = law()
M = _L['M']
FLOOR = _L['FLOOR']
W = _L['W']
G_OVER_F = _L['G_OVER_F']
EPS_LAW = _L['EPS_LAW']
E_HOLD = _L['E_HOLD']
PHI = _L['PHI']
PHI_COMPACT = _L['PHI_COMPACT']
Q_CELL = _L['Q_CELL']
N_TYPICAL = _L['N_TYPICAL']
BALANCE_AT_FLOOR = _L['BALANCE_AT_FLOOR']
BALANCE_AT_COIN_FLIP = _L['BALANCE_AT_COIN_FLIP']
PUMP_CEILING = _L['PUMP_CEILING']
PERSON_SHARE = _L['PERSON_SHARE']
CEILING_EPS = _L['CEILING_EPS']
DEDW_2M = _L['DEDW_2M']
DE_DC = _L['DE_DC']
DRIVE_COEF = _L['DRIVE_COEF']
L_STAR = _L['L_STAR']
LND_LEVEL = _L['LND_LEVEL']
BAND = {}
for _k in _L:
    BAND[_k] = (law(ATLAS_TERM_LAW=ATLAS_TERM_LAW_BAND[0])[_k], law(ATLAS_TERM_LAW=ATLAS_TERM_LAW_BAND[1])[_k])
EQUATIONS = [('M', 'DG_ATP / (N_A * K_B * T_CELL)'), ('FLOOR', '1 / (1 + exp(M))'), ('W', '2 * M'), ('G_OVER_F', '(W / 2) / (1 - (1 - exp(-W)) / W)'), ('EPS_LAW', '1 / (1 + G_OVER_F)'), ('E_HOLD', 'log(G_OVER_F)'), ('PHI', 'E_HOLD / M'), ('PHI_COMPACT', 'log(M) / M'), ('Q_CELL', '(1 + 1 / G_OVER_F) / 3'), ('N_TYPICAL', '2 * PHI'), ('BALANCE_AT_FLOOR', '(1 + exp(-M)) / 3'), ('BALANCE_AT_COIN_FLIP', '2 / 3'), ('PUMP_CEILING', '1 / 3'), ('PERSON_SHARE', 'PUMP_CEILING / 2'), ('CEILING_EPS', '1 / 2'), ('DEDW_2M', '1 / W - ((1 - exp(-W) - W * exp(-W)) / W ** 2) / (1 - (1 - exp(-W)) / W)'), ('DE_DC', 'M * DEDW_2M'), ('DRIVE_COEF', 'Q_CELL / DE_DC'), ('L_STAR', 'exp(-1)'), ('LND_LEVEL', 'log(G_OVER_F) + 1')]   # read by CANON/physics_audit.py, which re-evaluates them independently

import numpy as _np
# LAW FUNCTIONS: a sample's own quantities (the parameters) through the law's equations; generated, never typed by hand
def A_CONTROL_FREE(RATE, EPS):
    """a steady-state maintenance error read against the law's steady-state maintenance error, on the atlas laboratory's term [DERIVED reading with a MEASURED BY ROLE calibration] (record eq:A_CONTROL_FREE)"""
    return RATE / (ATLAS_TERM_LAW * EPS)
def BALANCE_OF_EPS(EPS):
    """the held-versus-lost balance of a steady-state maintenance error EPS (lost/held = EPS/(1 - EPS)); equals Q_CELL at EPS_LAW. DERIVED (identity; decision F07, 2026-12-11) [DERIVED (identity; decision F07, 2026-12-11)] (record eq:BALANCE_OF_EPS)"""
    return (1 + EPS / (1 - EPS)) / 3
def COINS_OF_PUSH(X):
    """a push of X kicks in ATP equivalents (one ATP = M kicks) [DERIVED (definition of M)] (record eq:COINS_OF_PUSH)"""
    return X / M
def DRIVE_SLOPE(L):
    """ATP equivalents per restore against ln(looseness), the law's slope (link 2) [DERIVED (link 2, long form 1e.9)] (record eq:DRIVE_SLOPE)"""
    return -DRIVE_COEF * (1 - L)
def EPS_DOMAIN(X, LS):
    """a firm site's steady-state maintenance error at its domain's looseness X in a cell of loose share LS, from M alone [DERIVED (the domain law, long form 1e.8; the amount Q_cell (1 - L); l* = 1/e)] (record eq:EPS_DOMAIN)"""
    return 1 / (1 + _np.exp(E_HOLD - Q_CELL * (1 - LS) * _np.log(X / L_STAR)))
def EPS_LAB(EPS):
    """the law's steady-state maintenance error as the atlas laboratory's counter reads it at the reference point (the laboratory's term enters on held molecules, where it is measured) [DERIVED x MEASURED BY ROLE (the law's held error as the atlas laboratory reads it)] (record eq:EPS_LAB)"""
    return ATLAS_TERM_LAW * EPS
def E_DOMAIN(X, LS):
    """the law's held energy (kT) at a firm site whose domain looseness is X, in a cell of loose share LS (EPS_DOMAIN = 1/(1 + e^E_DOMAIN)) [DERIVED (the domain law, long form 1e.8; l* = 1/e)] (record eq:E_DOMAIN)"""
    return E_HOLD - Q_CELL * (1 - LS) * _np.log(X / L_STAR)
def E_OF_EPS(EPS):
    """the energy held per mark, in kT, for a steady-state maintenance error EPS (Boltzmann's two-state odds) [DERIVED (Boltzmann's odds; the same form as E_HOLD at EPS_LAW)] (record eq:E_OF_EPS)"""
    return _np.log((1 - EPS) / EPS)
def GAUGE_HIGH_HELD(T, EPS):
    """a maintenance reading's ceiling mark: a coin flip read through the reading's own formula (the coin flip taken as read, with the laboratory term only in the denominator; with the atlas laboratory's term of 1 the two scales coincide, and another laboratory states its term beside the mark) [DERIVED (the gauge's fixed points through the reading's formula)] (record eq:GAUGE_HIGH_HELD)"""
    return CEILING_EPS / (T * EPS)
def GAUGE_HIGH_ODDS(D):
    """an odds reading's ceiling mark (reading = D_law / D) [DERIVED (the gauge's fixed points through the reading's formula)] (record eq:GAUGE_HIGH_ODDS)"""
    return D * CEILING_EPS / (1 - CEILING_EPS)
def GAUGE_HIGH_RATE(Q):
    """a rate reading's ceiling mark (reading = rate / the law's rate Q) [DERIVED (the gauge's fixed points through the reading's formula)] (record eq:GAUGE_HIGH_RATE)"""
    return CEILING_EPS / Q
def GAUGE_LOW_HELD(T, EPS):
    """a maintenance reading's floor mark: the law's floor read through the reading's own formula (rate over laboratory term x the law's held error; the floor taken as read, as for the ceiling mark) [DERIVED (the gauge's fixed points through the reading's formula)] (record eq:GAUGE_LOW_HELD)"""
    return FLOOR / (T * EPS)
def GAUGE_LOW_ODDS(D):
    """an odds reading's floor mark (reading = D_law / D, D = (1 - q)/q) [DERIVED (the gauge's fixed points through the reading's formula)] (record eq:GAUGE_LOW_ODDS)"""
    return D * FLOOR / (1 - FLOOR)
def GAUGE_LOW_RATE(Q):
    """a rate reading's floor mark (reading = rate / the law's rate Q) [DERIVED (the gauge's fixed points through the reading's formula)] (record eq:GAUGE_LOW_RATE)"""
    return FLOOR / Q
def KAPPA_OF(E, T):
    """the unmethylated side's response from active demethylation (TET) share E and the traffic power T (link 3). When E is read back from a sample's own kappa and T (E = 1 + T - kappa) it is a reading, not a test of this form; the form is tested only against an independent measure of erasure (5hmC per tissue, TET knockouts), which is in the sealed test plan [DERIVED (link 3, long form 1e.12)] (record eq:KAPPA_OF)"""
    return 1 - E + T
def LND_AT_LSTAR(A, NB):
    """the sample's bare line read at l* = 1/e (intercept A, amount NB) [DERIVED (l* = 1/e)] (record eq:LND_AT_LSTAR)"""
    return A - NB * _np.log(L_STAR)
def LND_DOMAIN(X, L, KAPPA):
    """the law's writer's selection step ln D at an unmethylated site whose domain looseness is X, in a cell of loose share L and response kappa [DERIVED (level, long form 1e.10; links 2-3; l* = 1/e)] (record eq:LND_DOMAIN)"""
    return LND_LEVEL + KAPPA * Q_CELL * (1 - L) * (1 - _np.log(X / L_STAR))
def LND_LAW(NB, L, LREF):
    """the law's ln D for one sample read through l* = 1/e, from its own bare amount NB, its loose share L and the cell's layout loose share LREF. NB is the sample's own measured amount, held fixed in the shift term; a change of NB with the loose share is carried by NB itself, not by the shift [DERIVED (level, long form 1e.10; slope coefficient 1, 1e.11)] (record eq:LND_LAW)"""
    return LND_LEVEL + NB + _np.log((1 - LREF) / (1 - L))
def LND_SHIFT(L, LREF):
    """the rise of the writer's selection step ln D with the sample's own loose share L from its cell type's layout loose share LREF; one ATP budget over the held share, coefficient 1 from the law [DERIVED (the one-ATP budget over the held share, coefficient 1; long form 1e.11)] (record eq:LND_SHIFT)"""
    return _np.log((1 - LREF) / (1 - L))
def LSTAR_OF_E0(E0, LS):
    """the looseness at which a sample's own held-energy line E0 - n ln x meets E_HOLD (its own l*, read beside the derived 1/e). Defined for a loose share LS below 1 and a sample line with a nonzero amount; at LS = 1 there is no held surface and no l* to read [DERIVED inverse of E_DOMAIN (a check beside l* = 1/e)] (record eq:LSTAR_OF_E0)"""
    return _np.exp((E0 - E_HOLD) / (Q_CELL * (1 - LS)))
def NB_BARE(KAPPA, L):
    """the unmethylated side's amount, kappa times the methylated side's (link 3) [DERIVED (link 3, kappa = (1 - e) + t)] (record eq:NB_BARE)"""
    return KAPPA * Q_CELL * (1 - L)
def N_HELD(L):
    """the methylated side's amount at loose share L (link 1d) [DERIVED (long form 1e.8)] (record eq:N_HELD)"""
    return Q_CELL * (1 - L)
def ODDS_OF_PUSH(X):
    """the slow-write rule, restore-to-loss odds of a constant paid push of X kicks (the same rule as G_OVER_F at X = W) [DERIVED (slow-write rule; A4's driven passage; book p6_08)] (record eq:ODDS_OF_PUSH)"""
    return X / 2 / (1 - (1 - _np.exp(-X)) / X)
def OPERATING_HALFWIDTH(SE, W):
    """the normal operating range's half-width in ln around the reference point, from the sample's own metering uncertainty SE and the person-to-person width W (k = 2); readings beyond it are exceedances [DERIVED (GUM k = 2 on metering plus person-to-person variation)] (record eq:OPERATING_HALFWIDTH)"""
    return 2 * _np.exp(0.5 * _np.log(SE ** 2 + W ** 2))
def PER_CALL_LOSS(EPS):
    """the per-call loss at a maintained CpG is the law's held error itself, per site. The counter sees an isolated loss only with both neighbors held, so its expected rate is EPS (1 - EPS_left)(1 - EPS_right); the factor (1 - EPS)^2 is counting geometry, not a laboratory property [DERIVED (the law's held error is per-site: the steady-state probability that one site is in the lost state)] (record eq:PER_CALL_LOSS)"""
    return EPS
def PHI_OF_ODDS(ODDS):
    """the share of each ATP held, from observed held-to-lost odds [DERIVED (phi = E/M; PHI at the law's odds)] (record eq:PHI_OF_ODDS)"""
    return _np.log(ODDS) / M
def Q_BARE(NB):
    """the restore balance of the unwritten record at l* = 1/e (kept = unwritten, lost = a stray write, lost/kept = 1/D); with n_b at the sample's own value [DERIVED given the held side's identification] (record eq:Q_BARE)"""
    return (1 + _np.exp(-LND_LEVEL - NB)) / 3
def SHARED_OFFSET_HALFWIDTH(SE, W, K):
    """half-width in ln for the mean of K cells of one sample around 1; beyond it the cells move together by more than the person's sixth allows [DERIVED (GUM k = 2; the person share 1/6)] (record eq:SHARED_OFFSET_HALFWIDTH)"""
    return 2 * _np.exp(0.5 * _np.log(SE ** 2 + PERSON_SHARE * W ** 2 + (1 - PERSON_SHARE) * W ** 2 / K))
def STRAY_DOMAIN(X, L, KAPPA):
    """the law's reference level at an unmethylated site (the stray level) [DERIVED (as LND_DOMAIN)] (record eq:STRAY_DOMAIN)"""
    return 1 / (1 + _np.exp(LND_LEVEL + KAPPA * Q_CELL * (1 - L) * (1 - _np.log(X / L_STAR))))
def WITHIN_PERSON_HALFWIDTH(SE, W, K):
    """half-width in ln for a reading against the same person's own (K other cells of one sample, or K = 1 earlier sample); the person's sixth cancels [DERIVED (GUM k = 2; the person share 1/6)] (record eq:WITHIN_PERSON_HALFWIDTH)"""
    return 2 * _np.exp(0.5 * _np.log(SE ** 2 + (1 - PERSON_SHARE) * W ** 2 * (1 + 1 / K)))
FUNCTIONS = [('A_CONTROL_FREE', ['RATE', 'EPS'], 'RATE / (ATLAS_TERM_LAW * EPS)'), ('BALANCE_OF_EPS', ['EPS'], '(1 + EPS / (1 - EPS)) / 3'), ('COINS_OF_PUSH', ['X'], 'X / M'), ('DRIVE_SLOPE', ['L'], '-DRIVE_COEF * (1 - L)'), ('EPS_DOMAIN', ['X', 'LS'], '1 / (1 + exp(E_HOLD - Q_CELL * (1 - LS) * log(X / L_STAR)))'), ('EPS_LAB', ['EPS'], 'ATLAS_TERM_LAW * EPS'), ('E_DOMAIN', ['X', 'LS'], 'E_HOLD - Q_CELL * (1 - LS) * log(X / L_STAR)'), ('E_OF_EPS', ['EPS'], 'log((1 - EPS) / EPS)'), ('GAUGE_HIGH_HELD', ['T', 'EPS'], 'CEILING_EPS / (T * EPS)'), ('GAUGE_HIGH_ODDS', ['D'], 'D * CEILING_EPS / (1 - CEILING_EPS)'), ('GAUGE_HIGH_RATE', ['Q'], 'CEILING_EPS / Q'), ('GAUGE_LOW_HELD', ['T', 'EPS'], 'FLOOR / (T * EPS)'), ('GAUGE_LOW_ODDS', ['D'], 'D * FLOOR / (1 - FLOOR)'), ('GAUGE_LOW_RATE', ['Q'], 'FLOOR / Q'), ('KAPPA_OF', ['E', 'T'], '(1 - E) + T'), ('LND_AT_LSTAR', ['A', 'NB'], 'A - NB * log(L_STAR)'), ('LND_DOMAIN', ['X', 'L', 'KAPPA'], 'LND_LEVEL + KAPPA * Q_CELL * (1 - L) * (1 - log(X / L_STAR))'), ('LND_LAW', ['NB', 'L', 'LREF'], 'LND_LEVEL + NB + log((1 - LREF) / (1 - L))'), ('LND_SHIFT', ['L', 'LREF'], 'log((1 - LREF) / (1 - L))'), ('LSTAR_OF_E0', ['E0', 'LS'], 'exp((E0 - E_HOLD) / (Q_CELL * (1 - LS)))'), ('NB_BARE', ['KAPPA', 'L'], 'KAPPA * Q_CELL * (1 - L)'), ('N_HELD', ['L'], 'Q_CELL * (1 - L)'), ('ODDS_OF_PUSH', ['X'], '(X / 2) / (1 - (1 - exp(-X)) / X)'), ('OPERATING_HALFWIDTH', ['SE', 'W'], '2 * exp(0.5 * log(SE ** 2 + W ** 2))'), ('PER_CALL_LOSS', ['EPS'], 'EPS'), ('PHI_OF_ODDS', ['ODDS'], 'log(ODDS) / M'), ('Q_BARE', ['NB'], '(1 + exp(-LND_LEVEL - NB)) / 3'), ('SHARED_OFFSET_HALFWIDTH', ['SE', 'W', 'K'], '2 * exp(0.5 * log(SE ** 2 + PERSON_SHARE * W ** 2 + (1 - PERSON_SHARE) * W ** 2 / K))'), ('STRAY_DOMAIN', ['X', 'L', 'KAPPA'], '1 / (1 + exp(LND_LEVEL + KAPPA * Q_CELL * (1 - L) * (1 - log(X / L_STAR))))'), ('WITHIN_PERSON_HALFWIDTH', ['SE', 'W', 'K'], '2 * exp(0.5 * log(SE ** 2 + (1 - PERSON_SHARE) * W ** 2 * (1 + 1 / K)))')]
TAGS = {'M': 'DERIVED', 'FLOOR': 'DERIVED', 'W': 'DERIVED', 'G_OVER_F': 'DERIVED', 'EPS_LAW': 'DERIVED', 'E_HOLD': 'DERIVED', 'PHI': 'DERIVED', 'PHI_COMPACT': 'DERIVED (approximation)', 'Q_CELL': 'DERIVED given the IAM identification', 'N_TYPICAL': 'NUMERICAL AGREEMENT (Q_CELL (1 - L) at the typical cell)', 'BALANCE_AT_FLOOR': 'DERIVED', 'BALANCE_AT_COIN_FLIP': 'DERIVED', 'PUMP_CEILING': 'DERIVED', 'PERSON_SHARE': 'DERIVED', 'CEILING_EPS': 'DERIVED', 'DEDW_2M': 'DERIVED', 'DE_DC': 'DERIVED', 'DRIVE_COEF': 'DERIVED given the IAM identification', 'L_STAR': 'DERIVED', 'LND_LEVEL': 'DERIVED', 'ATLAS_TERM_LAW': "MEASURED BY ROLE (the atlas laboratory's term on held calls; consistent with 1)", 'DG_ATP': 'MEASURED', 'KAPPA_POOLED': 'MEASURED BY ROLE (pooled, for cells without their own)', 'K_B': 'ESTABLISHED', 'N_A': 'ESTABLISHED', 'SD_PERSON_LND_BARE': 'MEASURED BY ROLE (person-to-person width of ln D, bare side)', 'SD_PERSON_LN_HELD': 'MEASURED BY ROLE', 'SD_PERSON_LN_HELD_ONLY': 'MEASURED BY ROLE', 'T_CELL': 'MEASURED'}
SOURCES = {'M': "one ATP's drive in thermal kicks at the cell's temperature (book p1_02 (the M number))", 'FLOOR': 'the least error one ATP can buy against thermal kicks: a record held by the landscape alone (book p6_02)', 'W': 'the work per restore: one methyl transfer, one SAM, two ATP equivalents (adenylate kinase at equilibrium) (book p6_08 sec:middle_candidate)', 'G_OVER_F': 'restore-to-loss odds of a driven passage: undriven over driven first-passage time (the slow-write rule) (book p6_08 eq:middle_passage)', 'EPS_LAW': "the law's steady-state maintenance error per site before active demethylation (TET) (book p6_08 sec:middle_candidate)", 'E_HOLD': 'energy held per mark, the maintained hold (the reference point) (book p6_08 sec:middle_candidate)', 'PHI': 'the share of each ATP delivered as hold (book p6_08 sec:middle_candidate)', 'PHI_COMPACT': 'the strong-push compact form of PHI, within 1 %; printed beside PHI, never instead (book p6_08 (the same rule as a slow write))', 'Q_CELL': 'the restore balance for one restore, (1 + lost/held)/3 (book p4_15a)', 'N_TYPICAL': "the domain law's amount at the typical cell, 0.2928 kT per e-fold of looseness. The amount's rule is Q_CELL (1 - L) (derived, met blind); 2 PHI is its value at the typical loose share L = 0.16, a numerical agreement, not an identity. The 2 is not the CpG pair: each strand is restored by its own transfer (book p6_08 (positions))", 'BALANCE_AT_FLOOR': 'the floor in balance units (Q - 1/3 = e^(-E/kT)/3) (book p4_15a)', 'BALANCE_AT_COIN_FLIP': 'a sudden write: one restore per loss, the coin flip (book p4_15a)', 'PUMP_CEILING': 'a paid pump keeps at most 1/3 of what it pays (book p6_02)', 'PERSON_SHARE': "the share of the person-to-person variance that a person carries across all their cell types (the dyad: half a settled record times the pump's third) (book p6_02)", 'CEILING_EPS': 'the full surface: every identity site at a coin flip (book p6_06_gauge)', 'DEDW_2M': 'how much held energy one more kick of drive buys at the maintained hold (slope of the slow-write rule) (book p6_08 sec:iama_unwritten)', 'DE_DC': 'held energy per ATP of drive at the maintained hold (0.488 kT per ATP) (book p6_08 sec:iama_unwritten)', 'DRIVE_COEF': "link 2, ATP equivalents per restore lost per e-fold of domain looseness, per unit of (1 - L); a sample's slope is -DRIVE_COEF (1 - L). The slope of the slow-write rule is taken at the cell's drive w = 2M, so this is the local slope there; a reading far from 2M needs the slope at its own drive (book p6_08 sec:iama_unwritten)", 'L_STAR': "the domain law's intercept, the stationary point of the looseness term n kT l ln l (E_hold = E_law - n ln(e l_dom)) (book p6_08 sec:iama_positions (intercept) and sec:iama_unwritten)", 'LND_LEVEL': "the bare level at l* = 1/e less the sample's own bare amount, ln D(l*) - n_b; E_law from M plus the looseness term's gradient d(l ln l)/dl = 1 at a fully loose domain (book p6_08 sec:iama_unwritten)", 'ATLAS_TERM_LAW': "Measured on the atlas laboratory's own libraries, one per cell type (73), each read as its own type on Atlas_IAMCell v3 through the counter's exact expectation on held-only molecules (every call at a CpG the cell holds): counted over expected isolated losses, median 0.9916, 95 % 0.9746 to 1.0132 by bootstrap over types. Consistent with 1, so the law's value 1 is used; this measurement is its check. Other laboratories carry their own measured term on held calls.", 'DG_ATP': 'in-cell free energy of ATP hydrolysis: Nelson and Cox, Lehninger Principles of Biochemistry (2017); band measured in tissue (Front Physiol 2021, 10.3389/fphys.2021.658997; Iotti et al. 2005 BBA); CANON dG_ATP', 'KAPPA_POOLED': "kappa by the chain's recipe, pooled over the atlas cell types with their own bare-side reading (0.693-0.943); used only for a cell absent from the Bare_Side reference, and then flagged", 'K_B': 'exact SI constant (2019 redefinition); defines the kelvin', 'N_A': 'exact SI constant (2019 redefinition)', 'SD_PERSON_LND_BARE': "within-type sd of ln D over the atlas's purified libraries (purity >= 0.85, cord blood excluded; healthy_bare_side_v1.json): the bare side's part 2 of the operating range, measured once", 'SD_PERSON_LN_HELD': 'within-type width of ln(law reading) over 49 purity-cleaned libraries in 14 types, one number for every type (per-type 0.013-0.079); person-to-person operating variation, measured once (long form 1e.15)', 'SD_PERSON_LN_HELD_ONLY': "within-type width of ln(held-only maintenance reading) over the atlas laboratory's 173 stored held-only readings (148 libraries in columns of 2 or more, 83 donors); the person's share of it stays the derived 1/6", 'T_CELL': '37 C, mammalian body temperature; CANON T_cell'}

