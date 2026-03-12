import math
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination


# ----------------------------
# 0) 유틸: 상수 고장률(지수) -> 미션시간 t에서 OK 확률
#    P(OK)=exp(-lambda*t), P(Fail)=1-exp(-lambda*t)
# ----------------------------
def p_ok_from_lambda(lmbda_per_hour: float, t_hours: float) -> float:
    return math.exp(-lmbda_per_hour * t_hours)


# ----------------------------
# 1) 입력: 미션 시간 + 부품별 고장률(예시값)
# ----------------------------
t_hours = 24.0

lmbda = {
    "C_hold": 2e-6,       # capacitor
    "R_bias": 1e-7,       # resistor
    "Q_driver": 5e-7,     # transistor/MOSFET
    "D_flyback": 2e-7,    # diode
    "RelayCoil": 8e-7     # relay coil
}

p_ok = {k: p_ok_from_lambda(v, t_hours) for k, v in lmbda.items()}


# ----------------------------
# 2) BN 구조(v2)
# ----------------------------
edges = [
    ("C_hold_ok", "HoldUpOK"),
    ("C_hold_ok", "RippleOK"),

    ("D_flyback_ok", "SurgeOK"),

    ("HoldUpOK", "SupplyOK"),
    ("RippleOK", "SupplyOK"),
    ("SurgeOK", "SupplyOK"),

    ("R_bias_ok", "DriveOK"),
    ("Q_driver_ok", "DriveOK"),

    ("SupplyOK", "Actuate"),
    ("DriveOK", "Actuate"),
    ("RelayCoil_ok", "Actuate"),
    ("Demand", "Actuate"),

    # 관측(증거) 노드
    ("RippleOK", "RippleHigh"),
    ("SurgeOK", "SurgeSpikeObserved"),
    ("Actuate", "PeriodicTest"),
]

model = DiscreteBayesianNetwork(edges)

# 공통 상태 인덱스: 0=No/Bad/Fail, 1=Yes/Good/Pass


# ----------------------------
# 3) 부품 OK 노드 prior (미션시간 반영)
# ----------------------------
cpd_C = TabularCPD("C_hold_ok", 2, [[1 - p_ok["C_hold"]], [p_ok["C_hold"]]])
cpd_R = TabularCPD("R_bias_ok", 2, [[1 - p_ok["R_bias"]], [p_ok["R_bias"]]])
cpd_Q = TabularCPD("Q_driver_ok", 2, [[1 - p_ok["Q_driver"]], [p_ok["Q_driver"]]])
cpd_D = TabularCPD("D_flyback_ok", 2, [[1 - p_ok["D_flyback"]], [p_ok["D_flyback"]]])
cpd_Re = TabularCPD("RelayCoil_ok", 2, [[1 - p_ok["RelayCoil"]], [p_ok["RelayCoil"]]])

# Demand는 "요구 시 고장확률"을 볼 땐 evidence로 1을 고정하는 게 보통.
cpd_Demand = TabularCPD("Demand", 2, [[0.5], [0.5]])


# ----------------------------
# 4) 중간 노드 CPD (예시)
#    - HoldUpOK | C_hold_ok
#    - RippleOK | C_hold_ok
#    - SurgeOK  | D_flyback_ok
#    - SupplyOK | HoldUpOK, RippleOK, SurgeOK
# ----------------------------

# HoldUpOK depends on C_hold_ok
cpd_HoldUp = TabularCPD(
    "HoldUpOK", 2,
    values=[
        # P(HoldUpOK=No | C_hold_ok)
        [0.10, 0.80],
        # P(HoldUpOK=Yes| C_hold_ok)
        [0.90, 0.20],
    ],
    evidence=["C_hold_ok"],
    evidence_card=[2],
)

# RippleOK depends on C_hold_ok
cpd_RippleOK = TabularCPD(
    "RippleOK", 2,
    values=[
        # P(RippleOK=No | C_hold_ok)
        [0.05, 0.70],
        # P(RippleOK=Yes| C_hold_ok)
        [0.95, 0.30],
    ],
    evidence=["C_hold_ok"],
    evidence_card=[2],
)

# SurgeOK depends on D_flyback_ok
cpd_SurgeOK = TabularCPD(
    "SurgeOK", 2,
    values=[
        # P(SurgeOK=No | D_flyback_ok)
        [0.05, 0.85],
        # P(SurgeOK=Yes| D_flyback_ok)
        [0.95, 0.15],
    ],
    evidence=["D_flyback_ok"],
    evidence_card=[2],
)

# SupplyOK depends on HoldUpOK, RippleOK, SurgeOK
# 단순화: 세 가지가 모두 Yes면 SupplyOK=Yes가 매우 높고,
# 하나라도 No면 SupplyOK=No가 커지도록 구성
cpd_Supply = TabularCPD(
    "SupplyOK", 2,
    values=[
        # P(SupplyOK=No | HoldUpOK, RippleOK, SurgeOK)
        [0.02, 0.40, 0.40, 0.80, 0.40, 0.80, 0.80, 0.98],
        # P(SupplyOK=Yes| HoldUpOK, RippleOK, SurgeOK)
        [0.98, 0.60, 0.60, 0.20, 0.60, 0.20, 0.20, 0.02],
    ],
    evidence=["HoldUpOK", "RippleOK", "SurgeOK"],
    evidence_card=[2, 2, 2],
)

# DriveOK depends on R_bias_ok and Q_driver_ok
cpd_Drive = TabularCPD(
    "DriveOK", 2,
    values=[
        # P(DriveOK=No | R_bias_ok, Q_driver_ok)
        [0.01, 0.80, 0.80, 0.98],
        # P(DriveOK=Yes| R_bias_ok, Q_driver_ok)
        [0.99, 0.20, 0.20, 0.02],
    ],
    evidence=["R_bias_ok", "Q_driver_ok"],
    evidence_card=[2, 2],
)


# ----------------------------
# 5) 최종 동작 Actuate CPD (예시)
#    Actuate depends on Demand, SupplyOK, DriveOK, RelayCoil_ok
# ----------------------------
cpd_Actuate = TabularCPD(
    "Actuate", 2,
    values=[
        # P(Actuate=No | Demand, SupplyOK, DriveOK, RelayCoil_ok)
        # Demand=0: 대부분 No (동작 안 함)
        [0.99,0.99,0.99,0.99, 0.99,0.99,0.99,0.99,
         # Demand=1: 상태가 나쁘면 No가 커지고, 모두 OK면 No가 아주 작게
         0.95,0.95,0.95,0.95, 0.95,0.60,0.60,0.02],
        # P(Actuate=Yes | ...)
        [0.01,0.01,0.01,0.01, 0.01,0.01,0.01,0.01,
         0.05,0.05,0.05,0.05, 0.05,0.40,0.40,0.98],
    ],
    evidence=["Demand", "SupplyOK", "DriveOK", "RelayCoil_ok"],
    evidence_card=[2, 2, 2, 2],
)


# ----------------------------
# 6) 관측(증거) 노드 CPD (예시)
# ----------------------------
# RippleHigh depends on RippleOK: RippleOK가 No면 RippleHigh=Yes가 더 잘 관측
cpd_RippleHigh = TabularCPD(
    "RippleHigh", 2,
    values=[
        # P(RippleHigh=No | RippleOK)
        [0.15, 0.90],
        # P(RippleHigh=Yes| RippleOK)
        [0.85, 0.10],
    ],
    evidence=["RippleOK"],
    evidence_card=[2],
)

# SurgeSpikeObserved depends on SurgeOK
cpd_SurgeObs = TabularCPD(
    "SurgeSpikeObserved", 2,
    values=[
        # P(SurgeSpikeObserved=No | SurgeOK)
        [0.10, 0.85],
        # P(SurgeSpikeObserved=Yes| SurgeOK)
        [0.90, 0.15],
    ],
    evidence=["SurgeOK"],
    evidence_card=[2],
)

# PeriodicTest depends on Actuate
cpd_Test = TabularCPD(
    "PeriodicTest", 2,
    values=[
        # P(Test=Fail | Actuate)
        [0.90, 0.05],
        # P(Test=Pass | Actuate)
        [0.10, 0.95],
    ],
    evidence=["Actuate"],
    evidence_card=[2],
)


# ----------------------------
# 7) 모델에 CPD 추가 + 체크
# ----------------------------
model.add_cpds(
    cpd_C, cpd_R, cpd_Q, cpd_D, cpd_Re, cpd_Demand,
    cpd_HoldUp, cpd_RippleOK, cpd_SurgeOK, cpd_Supply, cpd_Drive,
    cpd_Actuate,
    cpd_RippleHigh, cpd_SurgeObs, cpd_Test
)

assert model.check_model()


# ----------------------------
# 8) 추론: 요구 시 고장확률 계산
# ----------------------------
infer = VariableElimination(model)

# "요구가 들어왔다"를 고정(Demand=1)하고, 측정/시험 결과를 evidence로 넣는다.
evidence = {
    "Demand": 1,
    "RippleHigh": 0,            # 리플이 높지 않음(정상 측정)
    "SurgeSpikeObserved": 0,    # 서지 스파이크 관측 안 됨
    "PeriodicTest": 1           # 정기시험 pass
}

q = infer.query(variables=["Actuate"], evidence=evidence)
p_fail_on_demand = float(q.values[0])   # Actuate=No
p_success_on_demand = float(q.values[1])

print("P(Actuate=Yes | evidence) =", p_success_on_demand)
print("P(Actuate=No  | evidence) =", p_fail_on_demand, " <-- 요구 시 고장확률")
