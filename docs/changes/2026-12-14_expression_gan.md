# 2026-12-14 7단계 · 조건부 GAN 효과 비교

## 목적과 변경

판별기를 사용했을 때 눈과 입의 세부 획이 더 정확해지는지 확인했다. `character_expression/model.py`에 조건 6채널과 획 1채널을 평가하는 작은 PatchGAN을 구현했다. `train.py`의 `polish`와 `gan`은 동일한 `mlp_v1.pt`, `ink_v2.pt`, 학습 순서와 스케줄을 사용한다. `gan`은 생성기 손실에 가중치 0.012인 적대적 손실을 추가한다. 판별기는 학습 중에만 사용한다.

## 재현과 검증

[6단계](2026-12-14_expression_ink.md) 이후 실행한다. 이번 비교는 Windows x64, RTX 4070 Ti SUPER, CUDA AMP, 배치 96, 시드 42, 생성기 초기 학습률 0.00035, 각 4에포크다. 양쪽 모두 4에포크 가중치를 골랐다.

```bash
python -m character_expression.train --task polish
python -m character_expression.train --task gan
python -m character_expression.test_model --split valid
python -m character_expression.test_model
```

| 모델 | 검증 눈 IoU | 검증 입 IoU | 테스트 눈 IoU | 테스트 입 IoU |
| --- | ---: | ---: | ---: | ---: |
| `polish_v2.pt` | 83.3349% | 84.8949% | 85.3152% | 86.8025% |
| `gan_v2.pt` | 83.3425% | 84.9016% | 85.3248% | 86.8129% |

합성 검증·테스트에 각각 별도 디자인 20개를 썼다. 각 분할에 움직이는 눈 640개와 입 380개가 있다. 검증 IoU 차이는 양쪽 모두 0.01%포인트 미만이고 불투명도 평균 절대 오차는 양쪽 모두 약 0.4599%다. `polish`를 경량화 교사로 채택했다. `gan`은 `--expression-mode gan`으로 비교할 수 있다. 초기 획 모델에서 출발해 IoU가 0이던 `polish_v1.pt`와 `gan_v1.pt`는 사용하지 않는다.

## 한계와 후속 작업

한 가지 시드와 손실 가중치에서 4에포크만 비교했다. 합성 마스크 겹침으로 GAN 전체의 효과나 사람이 선호하는 획의 모양을 판정할 수 없다. 실제 표정 쌍이 모이면 선 끊김, 흔들림과 블라인드 선호도를 추가로 비교한다. macOS는 미실행이다.
