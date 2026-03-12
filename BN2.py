import numpy as np
from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination


# ---------------------------------------------------------
# 1. 수식 구현 (이미지 3f20a3.png 식 4, 10 참조)
# ---------------------------------------------------------
def calculate_reliability(failure_rate_lambda, time_t):
    """
    지수 분포에 따른 신뢰도(고장나지 않을 확률) 계산
    R(t) = exp(-lambda * t)
    """
    return np.exp(-failure_rate_lambda * time_t)


# 설정: 미션 시간 (예: 24시간)
mission_time = 24.0

# 설정: 각 부품의 고장률 (예시 값, 단위: failure/hour)
# 실제로는 수식 (9)번의 베이지안 상한값(lambda_u)을 계산해 넣어야 하지만, 여기서는 임의값 사용
lambdas = {
    "C_hold": 1.0e-6,  # 커패시터 (Short 고장 가정)
    "R_bias": 0.5e-6,  # 저항 (Open 고장 가정)
    "Q_driver": 2.0e-6,  # MOSFET
    "D_flyback": 1.5e-6,  # 다이오드 (Short 시 동작불능 가정)
    "RelayCoil": 5.0e-6  # 릴레이 코일
}

# 각 부품의 신뢰도(P_OK) 계산
p_ok = {k: calculate_reliability(v, mission_time) for k, v in lambdas.items()}

# ---------------------------------------------------------
# 2. 베이지안 네트워크 구조 정의 (회로도 기반)
# ---------------------------------------------------------
# 노드 설명:
# - Root Nodes: 부품들 (상태: 0=Fail, 1=OK), 입력신호(Demand)
# - Intermediate Nodes: 회로의 중간 단계 (Gate단, Current단)
# - Leaf Node: Actuate (최종 릴레이 동작)

model = BayesianNetwork([
    # 1단계: 입력 신호와 R, C가 만나 게이트 전압 형성
    ("Demand", "Gate_Logic"),
    ("C_hold", "Gate_Logic"),
    ("R_bias", "Gate_Logic"),

    # 2단계: 게이트 전압과 MOSFET이 만나 전류 구동
    ("Gate_Logic", "Drive_Logic"),
    ("Q_driver", "Drive_Logic"),

    # 3단계: 구동 전류와 코일, 다이오드가 만나 최종 동작
    ("Drive_Logic", "Actuate"),
    ("RelayCoil", "Actuate"),
    ("D_flyback", "Actuate")
])

# ---------------------------------------------------------
# 3. CPD (조건부 확률표) 정의
# ---------------------------------------------------------

# 3.1 Root Nodes (부품들) - 지수분포 확률 적용
# 상태 0: Fail, 상태 1: OK
cpd_C = TabularCPD(variable="C_hold", variable_card=2, values=[[1 - p_ok["C_hold"]], [p_ok["C_hold"]]])
cpd_R = TabularCPD(variable="R_bias", variable_card=2, values=[[1 - p_ok["R_bias"]], [p_ok["R_bias"]]])
cpd_Q = TabularCPD(variable="Q_driver", variable_card=2, values=[[1 - p_ok["Q_driver"]], [p_ok["Q_driver"]]])
cpd_D = TabularCPD(variable="D_flyback", variable_card=2, values=[[1 - p_ok["D_flyback"]], [p_ok["D_flyback"]]])
cpd_Coil = TabularCPD(variable="RelayCoil", variable_card=2, values=[[1 - p_ok["RelayCoil"]], [p_ok["RelayCoil"]]])

# Demand (입력 신호) - 테스트를 위해 50:50으로 두거나, 추론 시 Evidence로 고정
cpd_Demand = TabularCPD(variable="Demand", variable_card=2, values=[[0.5], [0.5]])  # 0: OFF, 1: ON

# 3.2 Intermediate Nodes (회로 로직) - 결정론적(Deterministic) 로직 적용

# [Gate_Logic]
# 부모: Demand, C_hold, R_bias
# 로직: Demand가 1이고(ON), C가 OK(Short가 아님), R이 OK(Open이 아님)여야 전압 전달
# 부모 순서: C_hold, Demand, R_bias (pgmpy 내부 정렬 순서 주의, 보통 이름 알파벳순 아님. 정의된 순서 따름)
# 여기서는 AND 게이트 로직과 유사
cpd_gate = TabularCPD(
    variable="Gate_Logic", variable_card=2,
    evidence=["Demand", "C_hold", "R_bias"], evidence_card=[2, 2, 2],
    values=[
        # Fail(0)일 확률: 하나라도 Fail이거나 Demand가 0이면 1.0
        # OK(1)일 확률: 모두 1(OK/ON)일 때만 1.0

        # 조합이 2*2*2 = 8개. (Demand, C, R) 순서가 아니라 (C, Demand, R) 등 evidence 순서대로 매핑됨
        # 편의상 "모두 1일 때만 결과가 1"인 로직 구현
        [1, 1, 1, 1, 1, 1, 1, 0],  # Output=0 (Fail)
        [0, 0, 0, 0, 0, 0, 0, 1]  # Output=1 (OK) -> (Demand=1, C=1, R=1) 인 마지막 케이스만 성공
    ]
)

# [Drive_Logic]
# 부모: Gate_Logic, Q_driver
# 로직: Gate에 신호가 오고(1) AND MOSFET이 OK(1)여야 함
cpd_drive = TabularCPD(
    variable="Drive_Logic", variable_card=2,
    evidence=["Gate_Logic", "Q_driver"], evidence_card=[2, 2],
    values=[
        [1, 1, 1, 0],  # Output=0
        [0, 0, 0, 1]  # Output=1 -> (Gate=1, Q=1) 만 성공
    ]
)

# [Actuate]
# 부모: Drive_Logic, RelayCoil, D_flyback
# 로직: 구동 신호가 있고(1) AND 코일이 끊어지지 않았고(1) AND 다이오드가 Short나지 않았으면(1) 동작
cpd_actuate = TabularCPD(
    variable="Actuate", variable_card=2,
    evidence=["Drive_Logic", "RelayCoil", "D_flyback"], evidence_card=[2, 2, 2],
    values=[
        [1, 1, 1, 1, 1, 1, 1, 0],  # Output=0
        [0, 0, 0, 0, 0, 0, 0, 1]  # Output=1 -> 모두 1일 때만 성공
    ]
)

# 모델에 CPD 연결
model.add_cpds(cpd_C, cpd_R, cpd_Q, cpd_D, cpd_Coil, cpd_Demand, cpd_gate, cpd_drive, cpd_actuate)

# 모델 유효성 검사
assert model.check_model()

# ---------------------------------------------------------
# 4. 추론 (Inference) - 요구 시 고장 확률(PFD) 계산
# ---------------------------------------------------------
infer = VariableElimination(model)

print(f"Mission Time: {mission_time} hours")
print("-" * 30)

# 시나리오: "Demand 신호가 들어왔다(Demand=1)"고 가정했을 때,
# 시스템이 Actuate=1 (성공) 할 확률과 Actuate=0 (실패) 할 확률 계산
evidence = {"Demand": 1}

result = infer.query(variables=["Actuate"], evidence=evidence)

prob_success = result.values[1]
prob_failure = result.values[0]

print(f"System Reliability (Success Probability): {prob_success:.8f}")
print(f"PFD (Probability of Failure on Demand):   {prob_failure:.8f}")