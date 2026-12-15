# config.py
# [새로 작성] 실험 설정을 한 곳에 모아 둔 파일.
# 실험을 바꿀 때는 이 파일만 고치고 p2 -> p3 순서로 다시 실행한다.
# (p5 최종 테스트는 최종 모델이 정해진 뒤 마지막에 한 번만 실행)

# 결과 파일 이름 (results/<EXP_NAME>_*.png, checkpoints/<EXP_NAME>.pth)
EXP_NAME = "exp4_yaw_norm"

# 교차 검증을 무엇 단위로 나눌지
#   "holdout": 기본 제공 코드 방식. 클래스마다 영상 1개를 무작위로 검증 (1번만 나눔) -> exp0
#   "session": 촬영 회차 하나씩 검증 (6-fold)  -> exp1에서 사용, 모든 fold 100%라 변별력 없음
#   "place"  : 촬영 장소 하나씩 검증 (2-fold)  -> "처음 보는 장소에서도 되나?"를 시험
FOLD_BY = "place"

# 촬영 회차 -> 장소 번호 (data/video_info.csv 참고)
PLACE_OF_SESSION = {1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2}

# 좌우반전 복사본을 학습 데이터에 추가할지 (교차 검증의 학습 쪽에만 적용)
AUGMENT_FLIP = False

# 몸통 방향을 항상 같은 쪽으로 돌려 맞출지 (모든 데이터에 똑같이 적용)
NORMALIZE_YAW = True

# ---------------------------------------------------------------
# 연속 영상 설정 (continuous.py, rep_counter.py, p4_predict.py)
# 모든 값은 학습 영상으로만 정했다 -> p3_3_check_continuous.py, experiment_log.md 참고
# ---------------------------------------------------------------
PRED_STRIDE = 5          # 5프레임(약 0.17초)마다 창 하나로 예측 (학습 때 15보다 촘촘하게)
MOTION_WINDOW = 60       # 움직임은 2초(60프레임) 구간으로 잰다
MOTION_THRESHOLD = 2.0   # cm. 2초 동안 가장 많이 움직인 관절의 흔들림이 이보다 작으면 "none"
CONF_THRESHOLD = 0.6     # 모델 확률(가장 높은 클래스)이 이보다 낮으면 "none" (0.6/0.7/0.8 비교 후 선택)
MIN_SEGMENT_SEC = 1.0    # 이보다 짧은 구간은 앞 구간 라벨로 합친다

# 횟수 세기: 구간 안에서 신호의 오르내림(5~95% 범위)이 이보다 작으면 0회로 본다
MIN_SIGNAL_RANGE = {"crunch": 10.0, "legraise": 40.0, "bicycle": 40.0}   # cm, 도, cm
